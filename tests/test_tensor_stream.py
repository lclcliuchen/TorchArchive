import os
import threading
from contextlib import closing

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from test_http import endpoint as _http_endpoint
from test_s3_shards import _loopback

endpoint = _http_endpoint
_POSIX = pytest.mark.skipif(
    not hasattr(os, "pread"),
    reason="local prefetch requires POSIX positional reads",
)


@_POSIX
@pytest.mark.parametrize(
    "key", [None, bytes(range(32))], ids=["plaintext", "encrypted"]
)
def test_partial_tensor_streams_can_be_interleaved_with_same_reader(
    tmp_path, key
):
    if key is not None:
        pytest.importorskip("cryptography")
    path = tmp_path / "stream.tza"
    state = {
        "x": torch.arange(123),
        "zero": torch.empty(0, 2),
        "z": torch.arange(31),
    }
    save_state_dict(state, path, compression="zlib", encryption_key=key)
    with ArchiveReader(path, encryption_key=key, prefetch_workers=2) as reader:
        with (
            closing(reader.iter_tensors(iter(["z", "zero"]))) as first,
            closing(
                reader.iter_tensors(["x", "z"], prefetch_workers=2)
            ) as second,
        ):
            assert next(first)[0] == "z"
            name, x = next(second)
            assert name == "x" and torch.equal(x, state["x"])
            assert torch.equal(reader.read("z"), state["z"])
            name, zero = next(first)
            assert name == "zero" and zero.shape == (0, 2)
            name, z = next(second)
            assert name == "z" and torch.equal(z, state["z"])
            assert not list(first) and not list(second)
        assert not reader._tensor_streams
        assert list(dict(reader.iter_tensors(prefetch_workers=1))) == list(
            state
        )
        with pytest.raises(ArchiveError, match="selected more than once"):
            next(reader.iter_tensors(["x", "x"]))
        assert list(reader.iter_tensors([])) == []


def _remote_fixture(tmp_path, endpoint):
    path = tmp_path / "stream.tza"
    state = {
        name: torch.full((32,), fill, dtype=torch.uint8)
        for fill, name in enumerate(
            ("first", "unused", "middle", "other", "last"), 1
        )
    }
    save_state_dict(state, path)
    endpoint.archive = path.read_bytes()
    return state


def test_http_stream_prefetch_overlaps_two_ranges_and_stops_early(
    tmp_path, endpoint
):
    expected = _remote_fixture(tmp_path, endpoint)
    with ArchiveReader(endpoint.url, http=True) as reader:
        selected = ["last", "first", "middle"]
        endpoint.requests.clear()
        barrier = threading.Barrier(2, timeout=3)

        def overlap(status, headers, payload):
            barrier.wait()
            return status, headers, payload

        endpoint.reply = overlap
        with closing(
            reader.iter_tensors(selected, prefetch_workers=2)
        ) as stream:
            name, tensor = next(stream)
            assert name == "last" and torch.equal(tensor, expected[name])
        assert not reader._tensor_streams
        assert {entry[0] for entry in endpoint.requests} == {
            reader.info("last").offset,
            reader.info("first").offset,
        }
        assert all(row[2] == endpoint.etag for row in endpoint.requests)
        assert len(endpoint.requests) == 2
        endpoint.reply = lambda status, headers, payload: (
            status,
            headers,
            payload,
        )
        result = dict(reader.iter_tensors(selected, prefetch_workers=1))
        assert list(result) == selected
        assert all(
            torch.equal(value, expected[name]) for name, value in result.items()
        )


def test_http_stream_checks_each_tensor_before_yield_and_remains_reusable(
    tmp_path, endpoint
):
    expected = _remote_fixture(tmp_path, endpoint)
    with ArchiveReader(endpoint.url, http=True) as reader:
        offset = reader.info("middle").offset
        data = bytearray(endpoint.archive)
        data[offset] ^= 1
        endpoint.archive = bytes(data)
        stream = reader.iter_tensors(
            ["first", "middle", "last"], prefetch_workers=2
        )
        assert next(stream)[0] == "first"
        with pytest.raises(IntegrityError, match="middle"):
            next(stream)
        assert not reader._tensor_streams
        assert torch.equal(reader.read("last"), expected["last"])

        stream = reader.iter_tensors(["last", "first"], prefetch_workers=2)
        assert next(stream)[0] == "last"
        reader.close()
        before = len(endpoint.requests)
        with pytest.raises(ValueError, match="closed"):
            next(stream)
        assert not reader._tensor_streams
        assert len(endpoint.requests) == before


def test_s3_stream_keeps_the_indexed_version_after_current_object_changes(
    tmp_path,
):
    path = tmp_path / "archive.tza"
    state = {"first": torch.arange(13), "second": torch.arange(7)}
    save_state_dict(state, path)
    with _loopback() as (server, client):
        obj = server.object("/synthetic-models/archive.tza")
        version, _ = obj.store(path.read_bytes())
        with ArchiveReader(
            "s3://synthetic-models/archive.tza", s3=True, s3_client=client
        ) as reader:
            obj.store(b"later current object")
            server.events.clear()
            actual = dict(
                reader.iter_tensors(["second", "first"], prefetch_workers=2)
            )
            assert list(actual) == ["second", "first"]
            assert all(
                torch.equal(value, state[name])
                for name, value in actual.items()
            )
            assert len(server.events) == 2
            assert all(
                event[1:3] == ("GET", version) for event in server.events
            )


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_single_remote_stream_batches_adjacent_selected_payloads(
    tmp_path, endpoint, compression
):
    state = {
        name: torch.full((57,), value, dtype=torch.uint8)
        for value, name in enumerate(("first", "second", "unused", "last"))
    }
    path = tmp_path / "batched.tza"
    save_state_dict(state, path, compression=compression)
    endpoint.archive = path.read_bytes()
    names = ["first", "second", "last"]
    with ArchiveReader(endpoint.url, http=True) as reader:
        endpoint.requests.clear()
        actual = dict(reader.iter_tensors(names))
        assert list(actual) == names
        assert all(actual[name].equal(state[name]) for name in names)
        first, second, last = (reader.info(name) for name in names)
        requests = [
            (start, end, etag) for start, end, etag, *_ in endpoint.requests
        ]
        assert requests == [
            (
                first.offset,
                second.offset + second.stored_nbytes - 1,
                endpoint.etag,
            ),
            (last.offset, last.offset + last.stored_nbytes - 1, endpoint.etag),
        ]
        endpoint.requests.clear()
        with closing(reader.iter_tensors(names)) as stream:
            assert next(stream)[0] == "first"
        assert [item[0] for item in endpoint.requests] == [first.offset]
        assert not reader._tensor_streams


def test_single_remote_stream_bounds_requests_across_large_tensor(
    tmp_path, endpoint
):
    from torcharchive.archive import CHUNK_BYTES

    state = {
        "first": torch.zeros(32, dtype=torch.uint8),
        "large": torch.zeros(2 * CHUNK_BYTES + 5, dtype=torch.uint8),
        "tail": torch.arange(11, dtype=torch.uint8),
    }
    path = tmp_path / "batched-large.tza"
    save_state_dict(state, path)
    endpoint.archive = path.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as reader:
        endpoint.requests.clear()
        actual = dict(reader.iter_tensors())
        assert all(actual[name].equal(tensor) for name, tensor in state.items())
        assert [end - start + 1 for start, end, *_ in endpoint.requests] == [
            32,
            CHUNK_BYTES,
            CHUNK_BYTES,
            5 + 11,
        ]
