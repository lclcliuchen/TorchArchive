import os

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


@pytest.mark.parametrize("encrypted", [False, True])
def test_batch_load_reuses_two_bounded_journals_and_disjoint_views(
    tmp_path, monkeypatch, encrypted
):
    if encrypted:
        pytest.importorskip("cryptography")
        from torcharchive._aead import _physical_size

    first = torch.linspace(-1, 1, steps=CHUNK_BYTES // 4 + 2)
    second = torch.arange(7, dtype=torch.float32)
    width = first.numel() + second.numel()
    arena = torch.full((width + 2,), -9.0, dtype=torch.float16)
    destinations = {
        "second": arena[-8:-1],
        "first": arena[1:-8],
        "empty": torch.empty(0, 2),
    }
    pointers = [target.data_ptr() for target in destinations.values()]
    key = b"z" * 32 if encrypted else None
    path = tmp_path / "weights.tza"
    save_state_dict(
        {"first": first, "second": second, "empty": torch.empty(0, 2)},
        path,
        compression="zlib",
        encryption_key=key,
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    payload_size = width * 2
    journal_size = _physical_size(payload_size) if encrypted else payload_size
    seal = _tensor_out._Journal.seal
    sealed = []

    def observe(journal):
        seal(journal)
        position = journal.file.tell()
        journal.file.seek(0)
        header = journal.file.read(len(ENCRYPTED_MAGIC))
        journal.file.seek(position)
        sealed.append((os.fstat(journal.file.fileno()).st_size, header))

    monkeypatch.setattr(_tensor_out._Journal, "seal", observe)
    with ArchiveReader(path, encryption_key=key, max_tensor_bytes=1) as reader:
        with pytest.raises(
            ArchiveError, match=f"requires {2 * journal_size} journal bytes"
        ):
            reader.read_into_many(
                destinations,
                dtype_policy="floating",
                max_journal_bytes=2 * journal_size - 1,
                journal_dir=scratch,
            )
        assert not sealed
        assert torch.all(arena == -9)
        assert (
            reader.read_into_many(
                destinations,
                dtype_policy="floating",
                max_journal_bytes=2 * journal_size,
                journal_dir=scratch,
            )
            is destinations
        )

    assert torch.equal(destinations["first"], first.half())
    assert torch.equal(destinations["second"], second.half())
    assert [target.data_ptr() for target in destinations.values()] == pointers
    assert arena[0].item() == arena[-1].item() == -9
    assert [size for size, _ in sealed] == [journal_size, journal_size]
    assert all((header == ENCRYPTED_MAGIC) == encrypted for _, header in sealed)
    assert list(scratch.iterdir()) == []


def test_batch_checks_late_corruption_before_first_destination_write(tmp_path):
    path = tmp_path / "weights.tza"
    value = torch.ones(CHUNK_BYTES + 7, dtype=torch.uint8)
    save_state_dict({"first": value, "second": value.clone()}, path)
    with ArchiveReader(path) as reader:
        second = reader.info("second")
    with path.open("r+b") as handle:
        handle.seek(second.offset + second.nbytes - 1)
        handle.write(b"\x02")

    destinations = {
        "first": torch.zeros_like(value),
        "second": torch.zeros_like(value),
    }
    with ArchiveReader(path) as reader:
        with pytest.raises(IntegrityError, match="second"):
            reader.read_into_many(destinations)
    assert all(
        torch.count_nonzero(target) == 0 for target in destinations.values()
    )


def test_batch_rolls_back_a_completed_write_and_the_failed_partial_write(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights.tza"
    value = torch.arange(6, dtype=torch.int32)
    save_state_dict({"first": value, "second": value.clone()}, path)
    arena = torch.full((13,), -1, dtype=value.dtype)
    destinations = {"first": arena[:6], "second": arena[7:]}
    copy = _tensor_out._copy_cpu_blocks
    touched = []

    def fail_second(destination, chunks):
        touched.append(destination)
        if len(touched) == 2:
            assert torch.equal(destinations["first"], value)
            destination[:3].fill_(0)
            raise OSError("Injected second destination write interruption")
        return copy(destination, chunks)

    monkeypatch.setattr(_tensor_out, "_copy_cpu_blocks", fail_second)
    with ArchiveReader(path) as reader:
        with pytest.raises(OSError, match="second destination"):
            reader.read_into_many(destinations)
    assert [id(x) for x in touched] == [
        id(destinations[name])
        for name in ("first", "second", "second", "first")
    ]
    assert torch.all(arena == -1)


def test_batch_overlap_checks_addresses_across_external_storage_wrappers(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights.tza"
    expected = torch.ones(6, dtype=torch.uint8)
    save_state_dict({"first": expected, "second": expected.clone()}, path)
    data = bytearray(13)
    views = {
        "first": torch.frombuffer(data, dtype=torch.uint8, count=6),
        "second": torch.frombuffer(data, dtype=torch.uint8, count=6, offset=5),
    }
    assert (
        views["first"].untyped_storage()
        is not views["second"].untyped_storage()
    )
    with ArchiveReader(path) as reader:

        def unexpected(*args, **kwargs):
            pytest.fail("An invalid batch must fail before reading a payload")

        monkeypatch.setattr(reader, "iter_bytes", unexpected)
        with pytest.raises(ArchiveError, match="overlap"):
            reader.read_into_many(views)
        with pytest.raises(ArchiveError, match="shape or dtype"):
            reader.read_into_many(
                {"first": views["first"], "second": torch.empty(7)}
            )
        empty = {}
        assert reader.read_into_many(empty, max_journal_bytes=0) is empty
    assert data == bytearray(13)


def test_batch_detects_target_reassignment_during_staging(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights.tza"
    expected = torch.ones(6)
    save_state_dict({"a": expected, "b": expected.clone()}, path)
    output = {"a": torch.empty_like(expected), "b": torch.empty_like(expected)}
    output["a"].fill_(-4)
    output["b"].fill_(-4)
    with ArchiveReader(path) as reader:
        original_iter = reader.iter_bytes

        def reassign_after_read(name):
            yield from original_iter(name)
            if name == "b":
                output["b"].set_(torch.full_like(expected, -8))

        monkeypatch.setattr(reader, "iter_bytes", reassign_after_read)
        with pytest.raises(ArchiveError, match="destination changed"):
            reader.read_into_many(output)
    assert torch.all(output["a"] == -4)
    assert torch.all(output["b"] == -8)


@pytest.mark.parametrize("encrypted", [False, True])
def test_replay_batch_uses_one_destination_sized_undo_journal(
    tmp_path, monkeypatch, encrypted
):
    if encrypted:
        pytest.importorskip("cryptography")
        from torcharchive._aead import _physical_size

    path = tmp_path / "weights.tza"
    values = {
        "one": torch.linspace(-1, 1, steps=30),
        "two": torch.linspace(-1, 1, steps=12).reshape(3, 4),
    }
    key = b"r" * 32 if encrypted else None
    save_state_dict(values, path, encryption_key=key, compression="zlib")
    targets = {
        name: torch.full_like(value, -5, dtype=torch.float16)
        for name, value in values.items()
    }
    required = sum(value.nbytes for value in targets.values())
    if encrypted:
        required = _physical_size(required)
    created = []
    open_temp = _tensor_out.tempfile.TemporaryFile
    seal = _tensor_out._Journal.seal
    sizes = []

    def track_file(*args, **kwargs):
        file = open_temp(*args, **kwargs)
        created.append(file)
        return file

    def track_size(journal):
        seal(journal)
        sizes.append(os.fstat(journal.file.fileno()).st_size)

    monkeypatch.setattr(_tensor_out.tempfile, "TemporaryFile", track_file)
    monkeypatch.setattr(_tensor_out._Journal, "seal", track_size)
    with ArchiveReader(path, max_tensor_bytes=1, encryption_key=key) as reader:
        with pytest.raises(
            ArchiveError, match=f"requires {required} journal bytes"
        ):
            reader.read_into_many(
                targets,
                stage_payloads=False,
                dtype_policy="floating",
                max_journal_bytes=required - 1,
            )
        assert not created
        assert all(torch.all(value == -5) for value in targets.values())
        reader.read_into_many(
            targets,
            stage_payloads=False,
            dtype_policy="floating",
            max_journal_bytes=required,
        )
    assert len(created) == 1 and created[0].closed
    assert sizes == [required]
    assert all(
        targets[name].equal(value.half()) for name, value in values.items()
    )


def test_direct_batch_uses_raw_cpu_views_and_creates_no_journals(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights.tza"
    values = {
        "first": torch.arange(7, dtype=torch.int32),
        "second": torch.arange(9, dtype=torch.int32),
    }
    save_state_dict(values, path)
    arena = torch.full((18,), -1, dtype=torch.int32)
    destinations = {"first": arena[1:8], "second": arena[8:-1]}
    initial_version = arena._version

    def no_journal(*args, **kwargs):
        pytest.fail("Direct batch read must not open a temporary journal")

    monkeypatch.setattr(_tensor_out.tempfile, "TemporaryFile", no_journal)
    with ArchiveReader(path, max_tensor_bytes=1) as reader:
        observed = []
        raw_reader = reader._local_raw_reader

        def track_raw(info, **options):
            fill = raw_reader(info, **options)
            assert fill is not None and options["native_order"]

            def write(target):
                observed.append((info.name, target.nbytes))
                return fill(target)

            return write

        monkeypatch.setattr(reader, "_local_raw_reader", track_raw)
        assert (
            reader.read_into_many(
                destinations, transactional=False, max_journal_bytes=0
            )
            is destinations
        )
    assert observed == [(name, value.nbytes) for name, value in values.items()]
    assert arena._version == initial_version + len(values)
    assert arena[0].item() == arena[-1].item() == -1
    assert all(
        torch.equal(destinations[name], value) for name, value in values.items()
    )
