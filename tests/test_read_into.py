import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    _tensor_out,
    save_state_dict,
)
from tensorizer.archive import CHUNK_BYTES
from tensorizer.format import ENCRYPTED_MAGIC


def test_read_into_preserves_preallocated_storage_and_surrounding_values(
    tmp_path,
):
    path = tmp_path / "weights.tza"
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    save_state_dict(
        {"weight": expected, "empty": torch.empty(0, 2)},
        path,
        compression="zlib",
    )
    arena = torch.full((10,), -1.0)
    output = arena[2:8].reshape(2, 3)
    position = output.data_ptr()
    with ArchiveReader(path, max_tensor_bytes=1) as reader:
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.read("weight")
        assert reader.read_into("weight", output) is output
        assert output.data_ptr() == position
        assert torch.equal(output, expected)
        assert arena[:2].tolist() == arena[8:].tolist() == [-1.0, -1.0]
        unknown = torch.empty(0, 2)
        assert reader.read_into("empty", unknown) is unknown


@pytest.mark.parametrize("invalid", ["shape", "dtype", "stride", "meta"])
def test_read_into_preflights_incompatible_destinations(
    tmp_path, monkeypatch, invalid
):
    path = tmp_path / "weights.tza"
    save_state_dict({"weight": torch.ones(2, 2)}, path)
    choices = {
        "shape": lambda: torch.empty(4),
        "dtype": lambda: torch.empty(2, 2, dtype=torch.float64),
        "stride": lambda: torch.empty(2, 2).T,
        "meta": lambda: torch.empty(2, 2, device="meta"),
    }
    with ArchiveReader(path) as reader:

        def unexpected(*args):
            raise AssertionError("invalid destination started reading payload")

        monkeypatch.setattr(reader, "iter_bytes", unexpected)
        with pytest.raises(ArchiveError, match="destination"):
            reader.read_into("weight", choices[invalid]())


def test_corrupt_late_chunk_leaves_preallocated_tensor_untouched(tmp_path):
    path = tmp_path / "corrupt.tza"
    weight = torch.full((CHUNK_BYTES + 13,), 1, dtype=torch.uint8)
    save_state_dict({"weight": weight}, path)
    with ArchiveReader(path) as reader:
        offset = reader.info("weight").offset + len(weight) - 1
    with path.open("r+b") as file:
        file.seek(offset)
        file.write(b"\x00")
    output = torch.zeros_like(weight)
    with ArchiveReader(path) as reader:
        with pytest.raises(IntegrityError, match="weight"):
            reader.read_into("weight", output)
    assert torch.count_nonzero(output) == 0


def test_read_into_rolls_back_a_partial_destination_write(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights.tza"
    save_state_dict({"weight": torch.arange(6)}, path)
    output = torch.full((6,), -1, dtype=torch.int64)
    original_copy = _tensor_out._copy_into
    failed = False

    def fail_first(tensor, chunks):
        nonlocal failed
        if not failed:
            failed = True
            tensor[:3].fill_(0)
            raise OSError("Injected destination copy failure")
        original_copy(tensor, chunks)

    monkeypatch.setattr(_tensor_out, "_copy_into", fail_first)
    with ArchiveReader(path) as reader:
        with pytest.raises(OSError, match="destination copy"):
            reader.read_into("weight", output)
    assert output.tolist() == [-1] * 6


def test_encrypted_read_into_protects_both_temporary_journals(
    tmp_path, monkeypatch
):
    pytest.importorskip("cryptography")
    path = tmp_path / "weights.tze"
    key = bytes(range(32))
    value = torch.arange(6, dtype=torch.float32)
    save_state_dict({"weight": value}, path, encryption_key=key)
    output = torch.zeros_like(value)
    original = _tensor_out._Journal.seal
    headers = []

    def inspect(journal):
        original(journal)
        journal.file.seek(0)
        headers.append(journal.file.read(len(ENCRYPTED_MAGIC)))

    monkeypatch.setattr(_tensor_out._Journal, "seal", inspect)
    with ArchiveReader(path, encryption_key=key) as reader:
        reader.read_into("weight", output)
    assert torch.equal(output, value)
    assert headers == [ENCRYPTED_MAGIC, ENCRYPTED_MAGIC]
