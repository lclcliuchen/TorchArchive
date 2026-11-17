import io
import threading

import pytest
import torch

from torcharchive import ArchiveError, ArchiveReader, save_state_dict
from torcharchive._decode_prefetch import visit_decoded_payloads
from torcharchive._ranges import MAX_RANGE_BYTES

_WIDTH = MAX_RANGE_BYTES + 39
_KEY = bytes(range(32))


def _model(device):
    model = torch.nn.Module()
    model.register_buffer(
        "first", torch.arange(_WIDTH, dtype=torch.uint8, device=device)
    )
    model.register_buffer(
        "second", torch.full((_WIDTH,), 19, dtype=torch.uint8, device=device)
    )
    model.register_buffer("tied", model.first)
    model.register_buffer("empty", torch.empty((0, 2), device=device))
    return model


@pytest.mark.parametrize("method", ["hydrate_module", "load_into_module"])
@pytest.mark.parametrize(
    ("compression", "key", "memory_stream"),
    [("raw", None, False), ("zlib", _KEY, False), ("zlib", _KEY, True)],
)
def test_module_parallel_decoding_uses_independent_streams_and_preserves_bits(
    tmp_path, monkeypatch, method, compression, key, memory_stream
):
    path = tmp_path / "model.tza"
    source = _model("cpu")
    save_state_dict(
        source.state_dict(), path, compression=compression, encryption_key=key
    )
    baseline, target = _model("meta"), _model("meta")
    payload = ArchiveReader._iter_payload
    first_pair = threading.Barrier(2, timeout=3)
    observed = {}
    lock = threading.Lock()
    owner = threading.get_ident()

    def observe(reader, name, *args):
        if threading.get_ident() != owner and name in ("first", "second"):
            with lock:
                observed[name] = threading.current_thread()
            first_pair.wait()
        yield from payload(reader, name, *args)

    monkeypatch.setattr(ArchiveReader, "_iter_payload", observe)
    if memory_stream:
        read = ArchiveReader._from_stream(io.BytesIO(path.read_bytes()), key)
    else:
        read = ArchiveReader(path, encryption_key=key)
    with read:
        getattr(read, method)(baseline)
        assert getattr(read, method)(target, decode_workers=2) is target

    assert len(set(observed.values())) == 2
    assert not any(worker.is_alive() for worker in observed.values())
    assert target.first is target.tied
    for name, reference in baseline.state_dict().items():
        assert torch.equal(target.state_dict()[name], reference)
        assert torch.equal(target.state_dict()[name], source.state_dict()[name])


def test_ordered_worker_window_limits_pending_tensor_chunks():
    counts = {}
    started = {name: threading.Event() for name in "abcd"}
    closed = []
    actual = {}

    def chunks(name):
        try:
            for number in range(3):
                counts[name] = number + 1
                started[name].set()
                yield (name * (number + 1)).encode()
        finally:
            closed.append(name)

    def visit(name, chunks):
        if name == "a":
            assert started["a"].wait(3) and started["b"].wait(3)
            assert counts == {"a": 1, "b": 1}
            assert not started["c"].is_set()
        actual[name] = b"".join(chunks)

    visit_decoded_payloads(iter("abcd"), chunks, visit, 2)
    assert list(actual) == list("abcd")
    assert actual == {name: (name * 6).encode() for name in "abcd"}
    assert set(closed) == set(actual)


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_consumer_failure_unblocks_saturated_producers_and_closes_sources(
    error,
):
    entered = threading.Barrier(3, timeout=3)
    started, stopped, workers = set(), set(), set()
    lock = threading.Lock()

    def chunks(name):
        with lock:
            started.add(name)
            workers.add(threading.current_thread())
        try:
            entered.wait()
            yield b"first"
            yield b"second"
        finally:
            with lock:
                stopped.add(name)

    def visit(name, chunks):
        entered.wait()
        raise error("cancel the consumer")

    with pytest.raises(error, match="cancel the consumer"):
        visit_decoded_payloads(iter("abcd"), chunks, visit, 2)
    assert started == stopped == {"a", "b"}
    assert not any(worker.is_alive() for worker in workers)


def test_worker_failure_propagates_if_consumer_skips_payload():
    def chunks(_):
        yield b"x"
        raise ArchiveError("worker verification failure")

    with pytest.raises(ArchiveError, match="worker verification failure"):
        visit_decoded_payloads(["tensor"], chunks, lambda *_: None, 2)


def test_decode_worker_bounds_are_checked_before_model_reads(tmp_path):
    path = tmp_path / "model.tza"
    save_state_dict({}, path)
    with ArchiveReader(path) as reader:
        for invalid in (False, True, -1, 0, 5, 2.0, "2", None):
            with pytest.raises(ValueError, match="decode_workers"):
                reader.hydrate_module(None, decode_workers=invalid)
            with pytest.raises(ValueError, match="decode_workers"):
                reader.load_into_module(None, decode_workers=invalid)
