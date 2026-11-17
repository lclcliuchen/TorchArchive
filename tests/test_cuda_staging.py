import hashlib
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    DeltaArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    _module,
    _module_select,
    create_delta,
    save_state_dict,
    split_archive,
)
from torcharchive._cuda_staging import _CudaStaging, _TorchCudaCopies
from torcharchive._ranges import MAX_RANGE_BYTES

_KEY = bytes(range(32))
_PAYLOAD_SIZE = 2 * MAX_RANGE_BYTES + 127


class _Weights(torch.nn.Module):
    def __init__(self, device="cpu", *, tail_device=None):
        super().__init__()
        self.register_buffer(
            "values",
            torch.empty(_PAYLOAD_SIZE, dtype=torch.uint8, device=device),
        )
        self.register_buffer("tied_values", self.values)
        self.register_buffer("empty", torch.empty(0, device=device))
        self.register_parameter(
            "tail",
            torch.nn.Parameter(torch.zeros(3, device=tail_device or device)),
        )


def _fixture(path, *, encrypted=False):
    source = _Weights()
    for offset, value in enumerate((29, 53, 173)):
        start = offset * MAX_RANGE_BYTES
        source.values[start : start + MAX_RANGE_BYTES].fill_(value)
    source.tail.detach().fill_(7.5)
    key = _KEY if encrypted else None
    save_state_dict(
        source.state_dict(),
        path,
        compression="zlib" if encrypted else "raw",
        encryption_key=key,
    )
    return source, key


def _assert_registrations_unchanged(target, original):
    assert all(
        tensor is original[name]
        for name, tensor in target.state_dict(keep_vars=True).items()
    )


class _CopyStream:
    def __init__(self, backend, device):
        self.backend = backend
        self.device = device
        self.operations = []
        self.completed = 0

    def wait_stream(self, stream):
        assert stream == self.backend.current_stream(self.device)
        self.backend.stream_waits += 1

    def complete(self, end):
        while self.completed < end:
            target, source, expected = self.operations[self.completed]
            assert (
                hashlib.sha256(memoryview(source.numpy())).digest() == expected
            )
            self.backend.original_copy(target, source)
            self.operations[self.completed] = None
            self.completed += 1
            self.backend.pending -= 1

    def synchronize(self):
        self.backend.finishes.append(self.device)
        if self.backend.on_finish is not None:
            self.backend.on_finish()
        self.complete(len(self.operations))
        if self.device in self.backend.fail_devices:
            raise RuntimeError("CUDA transfer completion failed")


class _CopyEvent:
    def __init__(self, backend):
        self.backend = backend

    def record(self, stream):
        if self.backend.fail_record:
            raise RuntimeError("CUDA event recording failed")
        self.stream = stream
        self.end = len(stream.operations)

    def synchronize(self):
        self.backend.event_waits += 1
        self.stream.complete(self.end)


class _CopyBackend:
    def __init__(self):
        self.original_empty = torch.empty
        self.original_copy = torch.Tensor.copy_
        self.streams = []
        self.active = None
        self.pinned = set()
        self.finishes = []
        self.on_finish = None
        self.fail_devices = set()
        self.fail_record = False
        self.pending = 0
        self.peak_pending = 0
        self.submissions = 0
        self.event_waits = 0
        self.stream_waits = 0
        self.storage_records = 0

    def empty(self, *args, **kwargs):
        if kwargs.get("pin_memory"):
            assert args == (MAX_RANGE_BYTES,)
            assert kwargs.pop("pin_memory")
            result = self.original_empty(*args, **kwargs)
            self.pinned.add(result.data_ptr())
            return result
        device = kwargs.get("device")
        if device is not None and torch.device(device).type == "cuda":
            kwargs["device"] = "cpu"
        return self.original_empty(*args, **kwargs)

    def copy(self, destination, source, non_blocking=False):
        if not non_blocking:
            return self.original_copy(destination, source)
        assert self.active is not None and source.data_ptr() in self.pinned
        assert destination.numel() == source.numel() <= MAX_RANGE_BYTES
        checksum = hashlib.sha256(memoryview(source.numpy())).digest()
        self.active.operations.append((destination, source, checksum))
        self.pending += 1
        self.submissions += 1
        self.peak_pending = max(self.pending, self.peak_pending)
        return destination

    def stream(self, *, device):
        result = _CopyStream(self, device)
        self.streams.append(result)
        return result

    @staticmethod
    def current_stream(device):
        return ("caller", device)

    def record_stream(self, destination, stream):
        assert destination.dtype == torch.uint8 and stream in self.streams
        self.storage_records += 1

    @contextmanager
    def use(self, stream):
        previous = self.active
        self.active = stream
        try:
            yield
        finally:
            self.active = previous


@pytest.fixture
def transfers(monkeypatch):
    backend = _CopyBackend()
    choose = _module._destination

    def placement(device):
        if torch.device(device).type == "cuda":
            return torch.device("cuda:0")
        return choose(device)

    monkeypatch.setattr(_module, "_destination", placement)
    monkeypatch.setattr(_module_select, "_destination", placement)
    monkeypatch.setattr(torch, "empty", backend.empty)
    monkeypatch.setattr(
        torch.Tensor, "copy_", lambda *a, **kw: backend.copy(*a, **kw)
    )
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda *a: backend.record_stream(*a)
    )
    monkeypatch.setattr(torch.cuda, "Stream", backend.stream)
    monkeypatch.setattr(torch.cuda, "current_stream", backend.current_stream)
    monkeypatch.setattr(torch.cuda, "stream", backend.use)
    monkeypatch.setattr(torch.cuda, "Event", lambda: _CopyEvent(backend))
    return backend


@pytest.mark.parametrize("method", ["hydrate_module", "load_into_module"])
@pytest.mark.parametrize("buffers", [1, 2])
def test_archive_bytes_overlap_transfers_and_publish_only_after_drain(
    tmp_path, monkeypatch, transfers, method, buffers
):
    path = tmp_path / "source.tza"
    source, key = _fixture(path, encrypted=True)
    target = _Weights("meta")
    original = target.state_dict(keep_vars=True)
    read_with_pending_copy = []
    native_iter = ArchiveReader.iter_bytes

    def observe(reader, name, **options):
        for chunk in native_iter(reader, name, **options):
            _assert_registrations_unchanged(target, original)
            if name == "values":
                read_with_pending_copy.append(transfers.pending)
            yield chunk

    monkeypatch.setattr(ArchiveReader, "iter_bytes", observe)
    transfers.on_finish = lambda: _assert_registrations_unchanged(
        target, original
    )
    with ArchiveReader(path, encryption_key=key) as reader:
        assert (
            getattr(reader, method)(
                target, device="cuda:0", cuda_staging_buffers=buffers
            )
            is target
        )

    assert read_with_pending_copy == [1, buffers, buffers]
    assert len(transfers.pinned) == buffers
    assert transfers.peak_pending == buffers
    assert transfers.submissions == 4
    assert transfers.event_waits == 4 - buffers
    assert transfers.storage_records == transfers.stream_waits == 2
    assert len(transfers.finishes) == 1 and transfers.pending == 0
    assert transfers.active is None
    assert target.values is target.tied_values and target.tail.requires_grad
    for name, tensor in target.state_dict().items():
        assert torch.equal(tensor, source.state_dict()[name])


@pytest.mark.parametrize(
    "failure",
    ["integrity", "interrupt", "record", "completion", "interrupt_completion"],
)
def test_async_errors_and_cancel_drain_without_publishing(
    tmp_path, monkeypatch, transfers, failure
):
    path = tmp_path / "failure.tza"
    _fixture(path)
    target = _Weights("meta", tail_device="cpu")
    original = target.state_dict(keep_vars=True)
    before_tail = target.tail.detach().clone()

    if failure == "integrity":
        with ArchiveReader(path) as archive:
            offset = archive.info("values").offset
        with path.open("r+b") as file:
            file.seek(offset + _PAYLOAD_SIZE - 1)
            file.write(b"\xff")
        transfers.fail_devices.add(torch.device("cpu"))
        expected = IntegrityError
    elif failure == "interrupt":
        original_iter = ArchiveReader.iter_bytes

        def cancel(reader, name, **options):
            for chunk in original_iter(reader, name, **options):
                if transfers.submissions:
                    raise KeyboardInterrupt
                yield chunk

        monkeypatch.setattr(ArchiveReader, "iter_bytes", cancel)
        expected = KeyboardInterrupt
    elif failure == "record":
        transfers.fail_record = True
        expected = RuntimeError
    elif failure == "interrupt_completion":

        def interrupt_once():
            transfers.on_finish = None
            raise KeyboardInterrupt

        transfers.on_finish = interrupt_once
        expected = KeyboardInterrupt
    else:
        transfers.fail_devices.add(torch.device("cpu"))
        expected = RuntimeError

    with ArchiveReader(path) as reader, pytest.raises(expected):
        reader.load_into_module(
            target,
            device_map={"values": "cuda:0"},
            cuda_staging_buffers=2,
        )
    assert transfers.submissions > 0 and transfers.pending == 0
    assert len(transfers.finishes) == (
        2 if failure == "interrupt_completion" else 1
    )
    assert transfers.active is None
    _assert_registrations_unchanged(target, original)
    assert torch.equal(target.tail, before_tail)


def test_cpu_and_same_device_paths_need_no_cuda_buffers(tmp_path, transfers):
    path = tmp_path / "source.tza"
    source, _ = _fixture(path)
    fresh = _Weights("meta")
    existing = _Weights()
    original = existing.state_dict(keep_vars=True)
    with ArchiveReader(path) as reader:
        reader.hydrate_module(fresh, cuda_staging_buffers=8)
        reader.load_into_module(existing, cuda_staging_buffers=8)
        for invalid in (-1, 9, True, 2.5, "2", None):
            with pytest.raises(ValueError, match="cuda_staging_buffers"):
                reader.load_into_module(existing, cuda_staging_buffers=invalid)
    assert not transfers.pinned and not transfers.streams
    _assert_registrations_unchanged(existing, original)
    for module in (fresh, existing):
        assert torch.equal(module.values, source.values)
        assert torch.equal(module.tail, source.tail)


@pytest.mark.parametrize("chunks", [[b"ab"], [b"a" * (MAX_RANGE_BYTES + 1)]])
def test_staging_rejects_invalid_chunk_bounds(transfers, chunks):
    with (
        pytest.raises(ArchiveError, match="staging"),
        _CudaStaging(2) as staging,
    ):
        staging.copy(torch.zeros(3, dtype=torch.uint8), chunks)
    assert transfers.pending == 0


@pytest.mark.parametrize("reader_type", ["sharded", "overlay"])
@pytest.mark.parametrize("decode_workers", [1, 2])
def test_wrapped_readers_stage_selected_replacements_and_cast_dtype(
    tmp_path, transfers, reader_type, decode_workers
):
    path = tmp_path / "model.tza"
    source, _ = _fixture(path)
    if reader_type == "sharded":
        manifest = tmp_path / "model.tzm"
        split_archive(path, manifest, max_shard_bytes=3 * MAX_RANGE_BYTES)
        reader = ShardedArchiveReader(manifest)
    else:
        base, delta = tmp_path / "base.tza", tmp_path / "delta.tza"
        before = _Weights()
        before.values.copy_(source.values)
        save_state_dict(before.state_dict(), base)
        create_delta(base, path, delta)
        reader = DeltaArchiveReader(base, delta)

    model = _Weights("meta")
    model.tail = torch.nn.Parameter(
        torch.empty(3, device="meta", dtype=torch.bfloat16)
    )
    with reader:
        reader.load_into_module(
            model,
            names=("tied_values", "tail"),
            dtype_policy="floating",
            device="cuda:0",
            cuda_staging_buffers=2,
            decode_workers=decode_workers,
        )
    assert model.empty.is_meta
    assert model.tied_values is model.values
    assert torch.equal(model.values, source.values)
    assert model.tail.dtype == torch.bfloat16
    assert torch.equal(model.tail, source.tail.bfloat16())
    assert len(transfers.pinned) == transfers.peak_pending == 2
    assert transfers.submissions == 4 and transfers.pending == 0


@pytest.mark.parametrize("failure", [None, "late_hash", "copy"])
def test_parallel_decode_and_cuda_staging_complete_or_rollback_together(
    tmp_path, monkeypatch, transfers, failure
):
    path = tmp_path / "source.tza"
    source, key = _fixture(path, encrypted=failure is None)
    target = _Weights("meta", tail_device="cpu")
    original = target.state_dict(keep_vars=True)
    before_tail = target.tail.detach().clone()
    workers = set()
    worker_lock = threading.Lock()
    iter_payload = ArchiveReader._iter_payload

    def observe(reader, name, *args):
        with worker_lock:
            workers.add(threading.current_thread())
        yield from iter_payload(reader, name, *args)

    if failure == "late_hash":
        with ArchiveReader(path) as reader:
            offset = reader.info("tied_values").offset
        with path.open("r+b") as file:
            file.seek(offset + _PAYLOAD_SIZE - 1)
            file.write(b"\xff")
    elif failure == "copy":
        transfers.fail_record = True
    monkeypatch.setattr(ArchiveReader, "_iter_payload", observe)

    def load(reader):
        reader.load_into_module(
            target,
            device_map={"values": "cuda:0"},
            cuda_staging_buffers=2,
            decode_workers=2,
        )

    with ArchiveReader(path, encryption_key=key) as reader:
        if failure == "late_hash":
            with pytest.raises(IntegrityError, match="tied_values.*SHA-256"):
                load(reader)
        elif failure == "copy":
            with pytest.raises(
                RuntimeError, match="CUDA event recording failed"
            ):
                load(reader)
        else:
            load(reader)

    assert workers and not any(worker.is_alive() for worker in workers)
    assert transfers.submissions and transfers.pending == 0
    assert len(transfers.finishes) == 1
    if failure is None:
        assert target.tied_values is target.values
        for name, value in target.state_dict().items():
            assert torch.equal(value, source.state_dict()[name])
    else:
        _assert_registrations_unchanged(target, original)
        assert torch.equal(target.tail, before_tail)


def test_cleanup_attempts_every_device_stream(transfers):
    copies = _TorchCudaCopies()
    first, second = torch.device("cuda:0"), torch.device("cuda:1")
    for device in (first, first, second):
        copies.prepare(
            SimpleNamespace(device=device, record_stream=lambda _: None)
        )
    transfers.fail_devices.add(first)
    with pytest.raises(RuntimeError, match="completion failed"):
        copies.finish()
    assert transfers.finishes == [first, second]
    assert len(transfers.streams) == 2 and transfers.stream_waits == 3


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)
@pytest.mark.parametrize("method", ["hydrate_module", "load_into_module"])
@pytest.mark.parametrize("decode_workers", [1, 2])
def test_cuda_staging_matches_synchronous_device_bytes(
    tmp_path, method, decode_workers
):
    path = tmp_path / "source.tza"
    source, key = _fixture(path, encrypted=True)
    synchronous, pipelined = _Weights("meta"), _Weights("meta")
    with ArchiveReader(path, encryption_key=key) as reader:
        getattr(reader, method)(synchronous, device="cuda:0")
        getattr(reader, method)(
            pipelined,
            device="cuda:0",
            cuda_staging_buffers=2,
            decode_workers=decode_workers,
        )
    assert pipelined.tied_values is pipelined.values
    for name, tensor in pipelined.state_dict().items():
        assert torch.equal(tensor, synchronous.state_dict()[name])
        assert torch.equal(tensor.cpu(), source.state_dict()[name])
