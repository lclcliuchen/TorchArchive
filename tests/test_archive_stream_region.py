import gzip
import io
import os
import threading

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive.archive import CHUNK_BYTES


class _ShortInput(io.BytesIO):
    def __init__(self, data, begin, end):
        super().__init__(data)
        self._begin = begin
        self._end = end
        self.requested = []
        self.direct = []

    def read(self, size=-1):
        start = self.tell()
        assert self._begin <= start < start + size <= self._end
        self.requested.append((start, size))
        return super().read(min(7891, size))

    def readinto(self, buffer):
        start, size = self.tell(), len(buffer)
        assert self._begin <= start < start + size <= self._end
        self.direct.append((start, size))
        with buffer[:7891] as output:
            return super().readinto(output)


class _ReadOnlyInput(_ShortInput):
    def readinto(self, buffer):
        raise io.UnsupportedOperation("input implements read only")


def test_archive_reads_a_bounded_region_from_a_borrowed_short_read_stream(
    tmp_path,
):
    path = tmp_path / "archive.tza"
    value = torch.arange(CHUNK_BYTES + 11, dtype=torch.uint8)
    save_state_dict({"weight": value, "unused": torch.zeros(17)}, path)
    payload = path.read_bytes()
    prefix, suffix = b"container prefix", b"independent trailer"
    source = _ShortInput(
        prefix + payload + suffix, len(prefix), len(prefix) + len(payload)
    )
    source.seek(4)
    with ArchiveReader(path) as local:
        anchor = local.index_sha256
        untouched = local.info("unused")
    with ArchiveReader.from_file(
        source,
        offset=len(prefix),
        length=len(payload),
        max_tensor_bytes=1,
        expected_index_sha256=anchor,
    ) as embedded:
        assert list(embedded) == ["weight", "unused"]
        assert embedded.index_sha256 == anchor
        assert all(size <= CHUNK_BYTES for _, size in source.requested)
        with pytest.raises(ArchiveError, match="materialization limit"):
            embedded.read("weight")
        source.requested.clear()
        output = np.empty(value.shape, dtype=np.uint8)
        assert embedded.read_numpy_into("weight", output) is output
        assert not source.requested
        assert max(size for _, size in source.direct) == CHUNK_BYTES
        untouched_offset = len(prefix) + untouched.offset
        assert all(
            start + size <= untouched_offset for start, size in source.direct
        )
    assert not source.closed and source.tell() == 4
    np.testing.assert_array_equal(output, value.numpy())


def test_archive_stream_ownership_is_respected_on_success_and_bad_index(
    tmp_path,
):
    path = tmp_path / "archive.tza"
    save_state_dict({"tensor": torch.tensor(2)}, path)
    content = path.read_bytes()
    borrowed = io.BytesIO(content)
    borrowed.seek(11)
    with pytest.raises(IntegrityError, match="trusted SHA-256"):
        ArchiveReader.from_file(borrowed, expected_index_sha256="0" * 64)
    assert not borrowed.closed and borrowed.tell() == 11

    owned = io.BytesIO(content)
    with ArchiveReader.from_file(owned, close_file=True) as reader:
        assert reader["tensor"].item() == 2
        assert not owned.closed
    reader.close()
    assert owned.closed

    rejected = io.BytesIO(content)
    with pytest.raises(IntegrityError, match="trusted SHA-256"):
        ArchiveReader.from_file(
            rejected, close_file=True, expected_index_sha256="1" * 64
        )
    assert rejected.closed


def test_archive_stream_rejects_bad_regions_and_text_before_payload_reads(
    tmp_path,
):
    path = tmp_path / "archive.tza"
    save_state_dict({"weight": torch.arange(3)}, path)
    payload = path.read_bytes()
    source = io.BytesIO(b"prefix" + payload + b"trailer")
    source.seek(3)
    with pytest.raises(ArchiveError, match="exceeds the input file"):
        ArchiveReader.from_file(source, offset=6, length=len(payload) + 100)
    assert source.tell() == 3
    with pytest.raises(ArchiveError, match="Invalid TorchArchive v2 footer"):
        ArchiveReader.from_file(source, offset=6, length=len(payload) - 3)
    assert source.tell() == 3
    with pytest.raises(TypeError, match="binary stream"):
        ArchiveReader.from_file(io.StringIO("text"))


def test_encrypted_archive_can_be_read_inside_a_larger_file(tmp_path):
    pytest.importorskip("cryptography")
    path = tmp_path / "weights.tze"
    key = bytes(range(32))
    expected = torch.tensor([0.25, -3.125], dtype=torch.bfloat16)
    save_state_dict({"weight": expected}, path, encryption_key=key)
    ciphertext = path.read_bytes()
    source = io.BytesIO(bytes(17) + ciphertext + bytes(7))
    source.seek(11)
    with ArchiveReader.from_file(
        source, offset=17, length=len(ciphertext), encryption_key=key
    ) as reader:
        assert reader.read("weight").equal(expected)
    assert source.tell() == 11 and not source.closed


def test_numpy_export_cannot_replace_a_borrowed_archive_file(tmp_path):
    path = tmp_path / "container.data"
    save_state_dict({"weight": torch.arange(3)}, path)
    original = path.read_bytes()
    with path.open("rb") as source, ArchiveReader.from_file(source) as reader:
        with pytest.raises(ValueError, match="separate files"):
            reader.export_numpy_array("weight", path)
    assert path.read_bytes() == original


def test_batch_stream_region_reuses_coalesced_window_with_readinto(tmp_path):
    path = tmp_path / "weights.tza"
    values = {"left": torch.arange(19), "right": torch.arange(21)}
    save_state_dict(values, path)
    payload = path.read_bytes()
    source = _ShortInput(payload, 0, len(payload))
    targets = {
        name: np.empty(value.shape, dtype=np.int64)
        for name, value in values.items()
    }
    with ArchiveReader.from_file(source) as reader:
        source.requested.clear()
        assert reader.read_numpy_into_many(targets) is targets
        assert len(source.requested) == 1 and not source.direct
        assert source.requested[0][1] == sum(
            value.nbytes for value in values.values()
        )
    for name, destination in targets.items():
        np.testing.assert_array_equal(destination, values[name].numpy())


def test_borrowed_archive_falls_back_when_the_source_has_no_readinto(tmp_path):
    path = tmp_path / "weights.tza"
    expected = torch.arange(35, dtype=torch.int32)
    save_state_dict({"weight": expected}, path)
    payload = path.read_bytes()
    source = _ReadOnlyInput(payload, 0, len(payload))
    source.seek(3)
    with ArchiveReader.from_file(source) as reader:
        info = reader.info("weight")
        source.requested.clear()
        assert reader.read("weight").equal(expected)
        assert source.requested == [(info.offset, info.nbytes)]
    assert not source.closed and source.tell() == 3


@pytest.mark.skipif(
    not hasattr(os, "pread"), reason="positional reads unavailable"
)
def test_file_region_prefetches_from_two_independent_bounded_cursors(
    tmp_path, monkeypatch
):
    path, container = tmp_path / "archive.tza", tmp_path / "embedded.data"
    tensors = {
        "left": torch.arange(CHUNK_BYTES + 31, dtype=torch.uint8),
        "right": torch.arange(CHUNK_BYTES + 15, dtype=torch.uint8) + 7,
    }
    save_state_dict(tensors, path)
    prefix, suffix = b"other data before", b"other data after"
    content = path.read_bytes()
    container.write_bytes(prefix + content + suffix)
    arrivals = threading.Barrier(2)
    lock = threading.Lock()
    calls = []
    pread = os.pread

    def traced(descriptor, count, offset):
        assert (
            len(prefix) <= offset < offset + count <= len(prefix) + len(content)
        )
        with lock:
            wait = len(calls) < 2
            calls.append((count, offset, threading.current_thread().name))
        if wait:
            arrivals.wait(timeout=5)
        return pread(descriptor, count, offset)

    monkeypatch.setattr(os, "pread", traced)
    with container.open("rb") as file:
        file.seek(3)
        with ArchiveReader.from_file(
            file, offset=len(prefix), length=len(content), prefetch_workers=2
        ) as reader:
            actual = reader.load_state_dict()
        assert file.tell() == 3 and not file.closed
    assert len({thread for _, _, thread in calls}) == 2
    assert max(count for count, _, _ in calls) == CHUNK_BYTES
    assert sum(count for count, _, _ in calls) == sum(
        value.nbytes for value in tensors.values()
    )
    assert all(actual[name].equal(value) for name, value in tensors.items())


@pytest.mark.skipif(
    not hasattr(os, "pread"), reason="positional reads unavailable"
)
def test_encrypted_file_region_prefetch_and_unsupported_memory_buffer(tmp_path):
    pytest.importorskip("cryptography")
    path, container = tmp_path / "archive.tze", tmp_path / "embedded.data"
    key = bytes(range(32))
    expected = torch.arange(300_000, dtype=torch.uint8)
    save_state_dict({"weight": expected}, path, encryption_key=key)
    content = path.read_bytes()
    prefix = b"prefix"
    container.write_bytes(prefix + content + b"suffix")
    with container.open("rb") as file:
        with ArchiveReader.from_file(
            file,
            offset=len(prefix),
            length=len(content),
            encryption_key=key,
            prefetch_workers=2,
        ) as reader:
            assert reader.load_state_dict()["weight"].equal(expected)
    memory = io.BytesIO(content)
    memory.seek(2)
    with pytest.raises(
        ArchiveError, match="requires a regular file descriptor"
    ):
        ArchiveReader.from_file(memory, prefetch_workers=2, encryption_key=key)
    assert not memory.closed and memory.tell() == 2


def test_transformed_seekable_file_uses_its_binary_stream_view(tmp_path):
    archive, compressed = tmp_path / "archive.tza", tmp_path / "archive.gz"
    weights = torch.arange(27)
    save_state_dict({"weight": weights}, archive)
    with gzip.open(compressed, "wb") as target:
        target.write(archive.read_bytes())
    with gzip.open(compressed, "rb") as source:
        source.seek(4)
        with ArchiveReader.from_file(source) as reader:
            assert dict(reader.iter_tensors())["weight"].equal(weights)
        assert source.tell() == 4
