import hashlib
import io
import os
import threading

import numpy as np
import pytest
import torch

from torcharchive import ArchiveError, ArchiveReader, IntegrityError
from torcharchive import archive as native
from torcharchive import save_state_dict
from torcharchive.archive import CHUNK_BYTES


class _BlockingInput:
    def __init__(self, body):
        self.body = body
        self.position = 0
        self.requested = []
        self.closed = False

    def read(self, size):
        self.requested.append(size)
        block = self.body[self.position : self.position + min(size, 31)]
        self.position += len(block)
        return block

    def close(self):
        self.closed = True


def test_nonseekable_os_pipe_recovers_verified_mapped_output(tmp_path):
    path = tmp_path / "weights.tza"
    value = torch.arange(CHUNK_BYTES + 127, dtype=torch.uint8)
    save_state_dict({"weight": value}, path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    read_end, write_end = os.pipe()
    source = os.fdopen(read_end, "rb", buffering=0)
    failures = []

    def send():
        try:
            with os.fdopen(write_end, "wb") as file:
                for start in range(0, len(raw), 3777):
                    file.write(raw[start : start + 3777])
        except OSError as error:
            failures.append(error)

    producer = threading.Thread(target=send)
    producer.start()
    try:
        assert not source.seekable()
        with ArchiveReader.from_stream(
            source,
            max_archive_bytes=len(raw),
            expected_archive_sha256=digest,
            max_tensor_bytes=1,
            spool_dir=tmp_path,
        ) as reader:
            scratch = reader._raw_file
            assert not scratch.closed
            mapped = np.lib.format.open_memmap(
                tmp_path / "mapped.npy",
                mode="w+",
                shape=value.shape,
                dtype=np.uint8,
            )
            assert reader.read_numpy_into("weight", mapped) is mapped
            np.testing.assert_array_equal(mapped, value.numpy())
        assert scratch.closed and not source.closed
    finally:
        source.close()
        producer.join(timeout=5)
    assert not producer.is_alive() and not failures


def test_stream_limit_never_consumes_more_than_one_extra_byte_and_closes_scratch(
    tmp_path, monkeypatch
):
    body = b"outside the region" * 300
    limit = len(body) - 19
    source = _BlockingInput(body)
    temporary = native.tempfile.TemporaryFile
    opened = []

    def observe(*args, **kwargs):
        file = temporary(*args, **kwargs)
        opened.append(file)
        return file

    monkeypatch.setattr(native.tempfile, "TemporaryFile", observe)
    with pytest.raises(ArchiveError, match=rf"{limit}-byte limit"):
        ArchiveReader.from_stream(
            source, max_archive_bytes=limit, spool_dir=tmp_path
        )
    assert source.position == limit + 1 and not source.closed
    assert max(source.requested) <= CHUNK_BYTES
    assert len(opened) == 1 and opened[0].closed


def test_nonseekable_encryption_checks_physical_and_logical_digests(tmp_path):
    pytest.importorskip("cryptography")
    plain, encrypted = tmp_path / "weights.tza", tmp_path / "weights.tze"
    expected = torch.tensor([2, -7], dtype=torch.int32)
    key = bytes(range(32))
    save_state_dict({"weight": expected}, plain)
    save_state_dict({"weight": expected}, encrypted, encryption_key=key)
    with ArchiveReader(plain) as reader:
        index_digest = reader.index_sha256
    value = encrypted.read_bytes()
    physical = hashlib.sha256(value).hexdigest()
    source = _BlockingInput(value)
    with ArchiveReader.from_stream(
        source,
        max_archive_bytes=len(value),
        close_stream=True,
        encryption_key=key,
        expected_archive_sha256=physical,
        expected_index_sha256=index_digest,
    ) as reader:
        assert source.closed and reader["weight"].equal(expected)
    wrong = _BlockingInput(value)
    with pytest.raises(
        IntegrityError, match="archive stream SHA-256|Archive stream SHA-256"
    ):
        ArchiveReader.from_stream(
            wrong,
            max_archive_bytes=len(value),
            close_stream=True,
            encryption_key=key,
            expected_archive_sha256="0" * 64,
        )
    assert wrong.closed


def test_nonseekable_stream_truncation_and_bad_configuration_are_safe(tmp_path):
    path = tmp_path / "values.tza"
    save_state_dict({"weight": torch.arange(6)}, path)
    raw = path.read_bytes()
    invalid = _BlockingInput(raw)
    with pytest.raises(ValueError, match="SHA-256"):
        ArchiveReader.from_stream(
            invalid, max_archive_bytes=len(raw), expected_index_sha256="invalid"
        )
    assert not invalid.requested
    with pytest.raises(TypeError, match="blocking binary stream"):
        ArchiveReader.from_stream(io.StringIO("text"), max_archive_bytes=50)
    truncated = _BlockingInput(raw[:-5])
    with pytest.raises(ArchiveError, match="footer"):
        ArchiveReader.from_stream(
            truncated, max_archive_bytes=len(raw), close_stream=True
        )
    assert truncated.closed


def test_nonseekable_exact_frames_leave_the_following_archive_unread(tmp_path):
    first, second = tmp_path / "first.tza", tmp_path / "second.tza"
    save_state_dict({"first": torch.arange(7)}, first)
    save_state_dict({"second": torch.arange(5) + 21}, second)
    left, right = first.read_bytes(), second.read_bytes()
    source = _BlockingInput(left + right + b"trailer")
    with ArchiveReader.from_stream(
        source,
        length=len(left),
        expected_archive_sha256=hashlib.sha256(left).hexdigest(),
    ) as archive:
        assert archive["first"].equal(torch.arange(7))
    assert source.position == len(left) and not source.closed
    with ArchiveReader.from_stream(
        source,
        length=len(right),
        max_archive_bytes=2 * len(right),
        expected_archive_sha256=hashlib.sha256(right).hexdigest(),
    ) as archive:
        assert archive["second"].equal(torch.arange(5) + 21)
    assert source.position == len(left) + len(right)
    assert source.read(7) == b"trailer"


def test_nonseekable_exact_frame_is_checked_before_read_and_on_early_eof(
    tmp_path,
):
    archive = tmp_path / "example.tza"
    save_state_dict({"weights": torch.arange(15)}, archive)
    wire = archive.read_bytes()
    source = _BlockingInput(wire)
    with pytest.raises(ArchiveError, match="length exceeds its byte limit"):
        ArchiveReader.from_stream(
            source, length=len(wire), max_archive_bytes=len(wire) - 1
        )
    assert not source.requested
    with pytest.raises(
        ValueError,
        match="Supply an archive stream byte limit or an exact length",
    ):
        ArchiveReader.from_stream(source)
    assert not source.requested
    with pytest.raises(
        ArchiveError, match="Truncated archive stream with 3 bytes"
    ):
        ArchiveReader.from_stream(
            source, length=len(wire) + 3, close_stream=True
        )
    assert source.closed and source.position == len(wire)


def test_nonseekable_readinto_reuses_buffer_and_preserves_following_frame(
    tmp_path,
):
    path = tmp_path / "weights.tza"
    original = torch.arange(CHUNK_BYTES + 113, dtype=torch.uint8)
    save_state_dict({"weights": original}, path)
    frame = path.read_bytes()
    wire = io.BytesIO(frame + b"next frame")

    class ReadInto:
        def __init__(self):
            self.blocks = []

        def readinto(self, destination):
            self.blocks.append((id(destination.obj), len(destination)))
            return wire.readinto(destination[:65536])

    source = ReadInto()
    with ArchiveReader.from_stream(
        source,
        length=len(frame),
        expected_archive_sha256=hashlib.sha256(frame).hexdigest(),
    ) as reader:
        assert reader["weights"].equal(original)
    assert len(source.blocks) > 16
    assert len({address for address, _ in source.blocks}) == 1
    assert max(size for _, size in source.blocks) == CHUNK_BYTES
    assert wire.read() == b"next frame"


def test_nonseekable_readinto_handles_unsupported_and_invalid_count(tmp_path):
    path = tmp_path / "weights.tza"
    original = torch.arange(21)
    save_state_dict({"weights": original}, path)
    frame = path.read_bytes()

    class ReadFallback(io.BytesIO):
        def readinto(self, destination):
            raise io.UnsupportedOperation("reads supported via read(size)")

    with ArchiveReader.from_stream(
        ReadFallback(frame), max_archive_bytes=len(frame)
    ) as reader:
        assert reader["weights"].equal(original)

    class BadCount:
        def readinto(self, destination):
            return len(destination) + 1

    with pytest.raises(ArchiveError, match="invalid read count"):
        ArchiveReader.from_stream(BadCount(), length=len(frame))
