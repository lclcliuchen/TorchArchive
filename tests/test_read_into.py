import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    _tensor_out,
    save_state_dict,
)
from torcharchive.archive import CHUNK_BYTES
from torcharchive.format import ENCRYPTED_MAGIC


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
    original_copy = _tensor_out._copy_cpu_blocks
    failed = False

    def fail_first(tensor, chunks):
        nonlocal failed
        if not failed:
            failed = True
            tensor[:3].fill_(0)
            raise OSError("Injected destination copy failure")
        original_copy(tensor, chunks)

    monkeypatch.setattr(_tensor_out, "_copy_cpu_blocks", fail_first)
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


@pytest.mark.parametrize("compression", ["raw", "zlib"])
@pytest.mark.parametrize("encrypted", [False, True])
def test_nontransactional_read_into_verifies_without_scratch_files(
    tmp_path, monkeypatch, compression, encrypted
):
    if encrypted:
        pytest.importorskip("cryptography")
    key = b"x" * 32 if encrypted else None
    path = tmp_path / "weights.tza"
    data = torch.arange(CHUNK_BYTES + 5, dtype=torch.uint8)
    save_state_dict(
        {"weight": data, "empty": torch.empty(0)},
        path,
        compression=compression,
        encryption_key=key,
    )
    backing = torch.full((data.numel() + 7,), 9, dtype=data.dtype)
    destination = backing[3:-4]
    pointer = destination.data_ptr()
    empty = torch.empty(0)

    def no_journal(*args, **kwargs):
        pytest.fail("Direct reads must not create a temporary journal")

    monkeypatch.setattr(_tensor_out.tempfile, "TemporaryFile", no_journal)
    with ArchiveReader(path, max_tensor_bytes=1, encryption_key=key) as reader:
        assert (
            reader.read_into("weight", destination, transactional=False)
            is destination
        )
        assert reader.read_into("empty", empty, transactional=False) is empty
    assert destination.data_ptr() == pointer
    assert torch.equal(destination, data)
    assert torch.all(backing[:3] == 9) and torch.all(backing[-4:] == 9)


def test_nontransactional_read_into_detects_late_corruption_with_modified_buffer(
    tmp_path,
):
    path = tmp_path / "damaged.tza"
    data = torch.ones(CHUNK_BYTES + 17, dtype=torch.uint8)
    save_state_dict({"weight": data}, path)
    with ArchiveReader(path) as reader:
        offset = reader.info("weight").offset
    with path.open("r+b") as file:
        file.seek(offset + data.numel() - 1)
        file.write(b"\x02")
    destination = torch.zeros_like(data)
    with ArchiveReader(path) as reader:
        with pytest.raises(IntegrityError, match="SHA-256"):
            reader.read_into("weight", destination, transactional=False)
    assert torch.equal(destination[:-1], data[:-1])
    assert destination[-1].item() == 2


@pytest.mark.parametrize("encrypted", [False, True])
def test_journal_budget_preflight_and_custom_scratch_directory(
    tmp_path, monkeypatch, encrypted
):
    import os

    if encrypted:
        pytest.importorskip("cryptography")
        from torcharchive._aead import _physical_size
    key = b"y" * 32 if encrypted else None
    source, scratch = tmp_path / "source", tmp_path / "scratch"
    scratch.mkdir()
    data = torch.arange(CHUNK_BYTES + 17, dtype=torch.uint8)
    save_state_dict({"weight": data}, source, encryption_key=key)
    old = torch.full_like(data, 5)
    destination = old.clone()
    file_size = _physical_size(data.nbytes) if encrypted else data.nbytes
    created, sealed = [], []
    temporary_file = _tensor_out.tempfile.TemporaryFile
    seal = _tensor_out._Journal.seal

    def track_file(*args, **kwargs):
        created.append(kwargs["dir"])
        return temporary_file(*args, **kwargs)

    def track_bytes(journal):
        seal(journal)
        sealed.append(os.fstat(journal.file.fileno()).st_size)

    monkeypatch.setattr(_tensor_out.tempfile, "TemporaryFile", track_file)
    monkeypatch.setattr(_tensor_out._Journal, "seal", track_bytes)
    with ArchiveReader(source, encryption_key=key) as reader:
        with pytest.raises(
            ArchiveError, match=f"requires {2 * file_size} journal bytes"
        ):
            reader.read_into(
                "weight",
                destination,
                journal_dir=scratch,
                max_journal_bytes=2 * file_size - 1,
            )
        assert not created and torch.equal(destination, old)
        reader.read_into(
            "weight",
            destination,
            journal_dir=scratch,
            max_journal_bytes=2 * file_size,
        )
    assert created == [scratch, scratch]
    assert sealed == [file_size, file_size]
    assert list(scratch.iterdir()) == []
    assert torch.equal(destination, data)


@pytest.mark.parametrize("compression", ["raw", "zlib"])
@pytest.mark.parametrize("transactional", [True, False])
def test_read_into_channels_last_cpu_keeps_original_layout_and_storage(
    tmp_path, compression, transactional
):
    path = tmp_path / "source"
    width = CHUNK_BYTES // 4
    shape = (2, 32, 32, width // (32 * 32) + 1)
    source = torch.arange(
        shape[0] * shape[1] * shape[2] * shape[3], dtype=torch.float32
    ).reshape(shape)
    save_state_dict({"features": source}, path, compression=compression)
    destination = torch.empty_like(source, memory_format=torch.channels_last)
    pointer, stride = destination.data_ptr(), destination.stride()
    with ArchiveReader(path, max_tensor_bytes=1) as reader:
        result = reader.read_into(
            "features",
            destination,
            transactional=transactional,
            max_journal_bytes=2 * destination.nbytes if transactional else 0,
        )
    assert result is destination
    assert destination.data_ptr() == pointer and destination.stride() == stride
    torch.testing.assert_close(destination, source, rtol=0, atol=0)


@pytest.mark.parametrize("transactional", [True, False])
@pytest.mark.parametrize("target_dtype", [torch.float16, torch.bfloat16])
def test_float_downcast_into_existing_storage_uses_target_journal_budget(
    tmp_path, monkeypatch, transactional, target_dtype
):
    from torcharchive import archive as implementation

    path = tmp_path / "weights.tza"
    values = torch.linspace(-3, 4, CHUNK_BYTES // 4 + 17, dtype=torch.float32)
    save_state_dict({"weight": values}, path)
    expected = values.to(target_dtype)
    arena = torch.full((values.numel() + 5,), -11, dtype=target_dtype)
    destination = arena[2:-3]
    pointer = destination.data_ptr()

    def no_raw_copy(*_args, **_kwargs):
        pytest.fail("A dtype conversion must transform the archived values")

    monkeypatch.setattr(implementation, "_read_raw_output", no_raw_copy)
    with ArchiveReader(path, max_tensor_bytes=1) as reader:
        with pytest.raises(ArchiveError, match="dtype differs"):
            reader.read_into("weight", destination)
        if transactional:
            with pytest.raises(ArchiveError, match="journal bytes"):
                reader.read_into(
                    "weight",
                    destination,
                    dtype_policy="floating",
                    max_journal_bytes=2 * destination.nbytes - 1,
                )
            assert torch.all(arena == -11)
        assert (
            reader.read_into(
                "weight",
                destination,
                dtype_policy="floating",
                transactional=transactional,
                max_journal_bytes=(
                    2 * destination.nbytes if transactional else 0
                ),
            )
            is destination
        )
    assert destination.data_ptr() == pointer
    assert torch.equal(destination, expected)
    assert torch.all(arena[:2] == -11) and torch.all(arena[-3:] == -11)


def test_float_policy_rejects_integer_and_complex_conversion_before_reads(
    tmp_path, monkeypatch
):
    path = tmp_path / "unsupported.tza"
    values = {
        "integer": torch.arange(7, dtype=torch.int32),
        "complex": torch.ones(7, dtype=torch.complex64),
    }
    save_state_dict(values, path)
    with ArchiveReader(path) as reader:

        def no_payload(*_args, **_kwargs):
            pytest.fail("Invalid dtype conversion started reading")

        monkeypatch.setattr(reader, "iter_bytes", no_payload)
        for name in values:
            with pytest.raises(ArchiveError, match="dtype differs"):
                reader.read_into(name, torch.zeros(7), dtype_policy="floating")
        with pytest.raises(ValueError, match="dtype policy"):
            reader.read_into(
                "integer",
                torch.zeros(7, dtype=torch.int32),
                dtype_policy="unsafe",
            )
