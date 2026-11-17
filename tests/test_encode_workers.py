import threading

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
)
from torcharchive import archive as archive_module
from torcharchive import save_state_dict
from torcharchive._archive_encode import _TensorEncoding
from torcharchive._ranges import MAX_RANGE_BYTES
from torcharchive.cli import main


def _mixed_state():
    random = torch.Generator().manual_seed(18)
    with torch.inference_mode():
        inference = torch.arange(17, dtype=torch.int16)
    return {
        "random": torch.randint(
            0,
            256,
            (MAX_RANGE_BYTES + 321,),
            dtype=torch.uint8,
            generator=random,
        ),
        "bf16": torch.arange(13, dtype=torch.bfloat16),
        "strided": torch.arange(16, dtype=torch.float64).reshape(4, 4).t(),
        "scalar": torch.tensor(-4, dtype=torch.int32),
        "empty": torch.empty((0, 5)),
        "inference": inference,
        "conjugate": torch.tensor([1 + 2j, -3 + 4j]).conj(),
        "bool": torch.tensor([True, False]),
    }


@pytest.mark.parametrize("compression", ["raw", "zlib"])
@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_state_dict_keeps_exact_wire_bytes_and_tensor_order(
    tmp_path, compression, workers
):
    plain, parallel, protected = (
        tmp_path / name for name in ("plain", "parallel", "encrypted")
    )
    values = _mixed_state()
    key = bytes(range(32))
    save_state_dict(values, plain, compression=compression)
    save_state_dict(
        values, parallel, compression=compression, encode_workers=workers
    )
    save_state_dict(
        values,
        protected,
        compression=compression,
        encryption_key=key,
        encode_workers=workers,
    )
    assert parallel.read_bytes() == plain.read_bytes()
    with (
        ArchiveReader(plain) as baseline,
        ArchiveReader(protected, encryption_key=key) as encrypted,
    ):
        assert list(encrypted) == list(values)
        encrypted.verify()
        for name, tensor in values.items():
            assert encrypted.info(name) == baseline.info(name)
            assert torch.equal(encrypted[name], tensor)
    with ArchiveReader(parallel) as decoded:
        decoded.verify()


def test_multiple_encoders_run_while_one_writer_preserves_checkpoint_order(
    tmp_path, monkeypatch
):
    path = tmp_path / "model.tza"
    with torch.inference_mode():
        serial = torch.arange(3)
    state = {
        "first": torch.arange(24).reshape(4, 6).t(),
        "second": torch.ones((5, 3)).t(),
        "serial": serial,
        "last": torch.arange(8),
    }
    main_thread = threading.current_thread()
    barrier = threading.Barrier(2, timeout=3)
    threads, writes = {}, []
    lock = threading.Lock()
    original_encode = _TensorEncoding.encode
    original_write = ArchiveWriter._write_encoding

    def encode(record, chunks, **options):
        with lock:
            threads[record.name] = threading.current_thread()
        if record.name in ("first", "second"):
            barrier.wait()
        yield from original_encode(record, chunks, **options)

    def write(writer, record, chunks):
        assert threading.current_thread() is main_thread
        writes.append(record.name)
        return original_write(writer, record, chunks)

    monkeypatch.setattr(_TensorEncoding, "encode", encode)
    monkeypatch.setattr(ArchiveWriter, "_write_encoding", write)
    save_state_dict(state, path, compression="zlib", encode_workers=2)
    assert writes == list(state)
    assert threads["first"] is not threads["second"]
    assert threads["serial"] is main_thread
    assert not any(
        threads[name].is_alive() for name in ("first", "second", "last")
    )


def test_parallel_save_restores_tied_registrations_and_metadata(tmp_path):
    def model(device):
        module = torch.nn.Module()
        module.tokens = torch.nn.Embedding(17, 5, device=device)
        module.head = torch.nn.Linear(5, 17, bias=False, device=device)
        module.head.weight = module.tokens.weight
        return module

    source, target = model("cpu"), model("meta")
    path = tmp_path / "tied.tza"
    save_state_dict(
        source.state_dict(), path, compression="zlib", encode_workers=2
    )
    with ArchiveReader(path) as reader:
        assert reader.state_metadata == source.state_dict()._metadata
        assert (
            reader.info("tokens.weight").sha256
            == reader.info("head.weight").sha256
        )
        reader.hydrate_module(target, decode_workers=2)
    assert target.tokens.weight is target.head.weight
    assert torch.equal(target.tokens.weight, source.tokens.weight)


@pytest.mark.parametrize(
    "failure", ["worker", "interrupt", "mutation", "storage_swap", "fsync"]
)
def test_parallel_writer_keeps_previous_file_and_joins_workers_on_late_failure(
    tmp_path, monkeypatch, failure
):
    path = tmp_path / "existing.tza"
    save_state_dict({"old": torch.tensor([9])}, path)
    previous = path.read_bytes()
    state = {
        name: torch.arange(5000).clone() for name in ("first", "second", "last")
    }
    threads = set()
    lock = threading.Lock()
    original_encode = _TensorEncoding.encode
    key = bytes(32)

    def encode(record, chunks, **options):
        with lock:
            threads.add(threading.current_thread())
        yield from original_encode(record, chunks, **options)
        if record.name == "last":
            if failure == "worker":
                raise ArchiveError("late encoder failure")
            if failure == "interrupt":
                raise KeyboardInterrupt("late encoder interrupt")
            if failure == "mutation":
                state["first"].add_(1)
            if failure == "storage_swap":
                # .data reassignment changes storage without bumping _version.
                state["first"].data = torch.zeros_like(state["first"])

    def fail_fsync(_descriptor):
        raise OSError("late synchronization failure")

    monkeypatch.setattr(_TensorEncoding, "encode", encode)
    if failure == "fsync":
        monkeypatch.setattr(archive_module.os, "fsync", fail_fsync)
    expected, message = {
        "worker": (ArchiveError, "late encoder failure"),
        "interrupt": (KeyboardInterrupt, "late encoder interrupt"),
        "mutation": (IntegrityError, "first.*changed"),
        "storage_swap": (IntegrityError, "first.*changed"),
        "fsync": (OSError, "synchronization failure"),
    }[failure]
    with pytest.raises(expected, match=message):
        save_state_dict(
            state,
            path,
            compression="zlib",
            encryption_key=key,
            encode_workers=2,
        )
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
    assert threads and not any(thread.is_alive() for thread in threads)


@pytest.mark.parametrize("data", [b"x", b"abc"])
def test_incomplete_or_oversized_streamed_tensor_does_not_publish(
    tmp_path, data
):
    path = tmp_path / "existing.tza"
    save_state_dict({"old": torch.tensor([7])}, path)
    previous = path.read_bytes()
    with (
        pytest.raises(ArchiveError, match="declared size"),
        ArchiveWriter(path) as writer,
    ):
        writer._append("invalid", "uint8", (2,), 2, iter([data]))
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_parallel_pack_cli_and_worker_bounds(tmp_path):
    source, path = tmp_path / "source.pt", tmp_path / "packed.tza"
    values = {"first": torch.arange(31), "second": torch.zeros((7, 5))}
    torch.save(values, source)
    main(
        [
            "pack",
            str(source),
            str(path),
            "--encode-workers",
            "2",
            "--compression",
            "zlib",
        ]
    )
    with ArchiveReader(path) as reader:
        assert all(
            torch.equal(reader[name], tensor) for name, tensor in values.items()
        )
    for invalid in (False, 0, 5, 2.0, "2", None):
        with pytest.raises(ValueError, match="encode_workers"):
            save_state_dict(
                values, tmp_path / "unused.tza", encode_workers=invalid
            )
    assert not (tmp_path / "unused.tza").exists()
