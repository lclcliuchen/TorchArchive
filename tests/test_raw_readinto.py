import io
import os
from contextlib import closing

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive.archive import CHUNK_BYTES


class _TrackedFile(io.BufferedReader):
    def __init__(self, source):
        super().__init__(io.FileIO(source, mode="rb"))
        self.readinto_sizes = []
        self.end_early = False

    def readinto(self, buffer):
        self.readinto_sizes.append(len(buffer))
        if self.end_early and len(self.readinto_sizes) > 1:
            return 0
        # A valid partial read forces the caller to fill the remainder.
        return super().readinto(buffer[: 1 + len(buffer) // 2])


def test_local_raw_read_fills_its_final_cpu_storage_in_bounded_buffer_reads(
    tmp_path, monkeypatch
):
    path = tmp_path / "source.tza"
    expected = torch.arange(CHUNK_BYTES + 129, dtype=torch.uint8)
    save_state_dict({"raw": expected, "empty": torch.empty(0, 2)}, path)
    with ArchiveReader._from_stream(_TrackedFile(path), None) as reader:
        stream = reader._file

        def no_bytes_copy(*args, **kwargs):
            pytest.fail("A local raw tensor should use readinto")

        monkeypatch.setattr(reader, "iter_bytes", no_bytes_copy)
        assert reader["raw"].equal(expected)
        assert reader["empty"].shape == (0, 2)
        assert max(stream.readinto_sizes) == CHUNK_BYTES
        assert len(stream.readinto_sizes) > 2


def test_local_raw_partial_failure_leaves_reader_reusable(tmp_path):
    path = tmp_path / "source.tza"
    expected = torch.arange(30)
    save_state_dict({"raw": expected}, path)
    with ArchiveReader._from_stream(_TrackedFile(path), None) as reader:
        stream = reader._file
        stream.end_early = True
        with pytest.raises(ArchiveError, match="Unexpected end"):
            reader.read("raw")
        stream.end_early = False
        assert reader.read("raw").equal(expected)


def test_local_raw_direct_read_checks_digest_and_honors_unverified_option(
    tmp_path,
):
    path = tmp_path / "source.tza"
    save_state_dict({"raw": torch.ones(17, dtype=torch.uint8)}, path)
    with ArchiveReader(path) as reader:
        offset = reader.info("raw").offset
    with path.open("r+b") as file:
        file.seek(offset + 16)
        file.write(b"\x02")
    with ArchiveReader(path) as reader:
        with pytest.raises(IntegrityError, match="raw.*SHA-256"):
            reader.read("raw")
        assert reader.read("raw", verify=False).tolist() == [1] * 16 + [2]


@pytest.mark.skipif(
    not hasattr(os, "pread"), reason="local positional reads unavailable"
)
def test_raw_read_during_prefetch_consumes_the_active_range_plan(
    tmp_path, monkeypatch
):
    from torcharchive import archive

    path = tmp_path / "source.tza"
    state = {"first": torch.arange(31), "last": torch.ones(32)}
    save_state_dict(state, path)

    def fail_direct(*args, **kwargs):
        pytest.fail("A prefetched batch must consume its active range plan")

    monkeypatch.setattr(archive, "_read_raw_output", fail_direct)
    with closing(ArchiveReader(path, prefetch_workers=2)) as reader:
        result = reader.load_state_dict()
    assert all(result[name].equal(tensor) for name, tensor in state.items())


@pytest.mark.skipif(
    not hasattr(os, "preadv"), reason="positional vector reads unavailable"
)
def test_sequential_streams_use_positional_reads_into_independent_cpu_outputs(
    tmp_path, monkeypatch
):
    import numpy as np

    path = tmp_path / "source.tza"
    data = torch.arange(CHUNK_BYTES + 31, dtype=torch.uint8)
    state = {"first": data, "second": torch.arange(23, dtype=torch.int64)}
    save_state_dict(state, path)
    calls, preadv = [], os.preadv

    def trace(descriptor, buffers, offset):
        calls.append((offset, len(buffers[0])))
        return preadv(descriptor, buffers, offset)

    def no_bytes_copy(*args, **kwargs):
        pytest.fail("Sequential raw streams should use preadv on this platform")

    monkeypatch.setattr(os, "preadv", trace)
    monkeypatch.setattr(os, "pread", no_bytes_copy)
    with (
        ArchiveReader(path) as reader,
        closing(reader.iter_tensors()) as tensors,
        closing(reader.iter_numpy_arrays(["second", "first"])) as arrays,
    ):
        assert next(tensors)[1].equal(state["first"])
        assert np.array_equal(next(arrays)[1], state["second"].numpy())
        assert next(tensors)[1].equal(state["second"])
        assert np.array_equal(next(arrays)[1], state["first"].numpy())
        assert reader["second"].equal(state["second"])
        assert not list(tensors) and not list(arrays)
        first, second = reader.info("first"), reader.info("second")
        assert calls == [
            (first.offset, CHUNK_BYTES),
            (first.offset + CHUNK_BYTES, 31),
            (second.offset, second.nbytes),
            (second.offset, second.nbytes),
            (first.offset, CHUNK_BYTES),
            (first.offset + CHUNK_BYTES, 31),
        ]
        assert not reader._tensor_streams


@pytest.mark.skipif(
    not hasattr(os, "pread"), reason="local positional reads unavailable"
)
def test_sequential_raw_stream_rejects_revision_changes_and_supports_pread_fallback(
    tmp_path, monkeypatch
):
    path = tmp_path / "source.tza"
    state = {"first": torch.arange(13), "second": torch.ones(25)}
    save_state_dict(state, path)
    monkeypatch.delattr(os, "preadv", raising=False)
    with (
        ArchiveReader(path) as reader,
        closing(reader.iter_tensors()) as stream,
    ):
        assert next(stream)[1].equal(state["first"])
        offset = reader.info("second").offset
        with path.open("r+b") as file:
            file.seek(offset)
            file.write(b"\x01")
        with pytest.raises(IntegrityError, match="changed since"):
            next(stream)
        assert not reader._tensor_streams


@pytest.mark.parametrize("has_public_increment", [True, False])
def test_direct_local_cpu_destination_updates_aliases_and_autograd_version(
    tmp_path, monkeypatch, has_public_increment
):
    path = tmp_path / "source.tza"
    expected = torch.arange(13, dtype=torch.float32)
    save_state_dict({"weight": expected}, path)
    if not has_public_increment:
        monkeypatch.delattr(
            torch.autograd.graph, "increment_version", raising=False
        )
    backing = torch.full((17,), -1.0, requires_grad=True)
    target = backing[2:15]
    loss = (target * target).sum()
    version = backing._version

    def reject_allocated_payload(*args, **kwargs):
        pytest.fail(
            "A local raw destination should use the file's readinto path"
        )

    with ArchiveReader._from_stream(_TrackedFile(path), None) as reader:
        monkeypatch.setattr(reader, "iter_bytes", reject_allocated_payload)
        assert reader.read_into("weight", target, transactional=False) is target
        assert reader._file.readinto_sizes
    assert torch.equal(target, expected)
    assert backing[:2].tolist() == backing[-2:].tolist() == [-1.0, -1.0]
    assert backing._version > version
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
