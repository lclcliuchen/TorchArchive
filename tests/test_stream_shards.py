import hashlib
import io
import json
import os
from threading import Event, Thread

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
    ShardedArchiveReader,
    ShardPublicationCancelled,
    export_archive_index,
    split_archive,
    split_archive_stream,
)
from torcharchive.archive import CHUNK_BYTES


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "source.tza"
    snapshot = tmp_path / "source.index"
    left = torch.arange(7, dtype=torch.float32)
    right = torch.zeros((103,), dtype=torch.int16)
    with ArchiveWriter(path, state_metadata={"": {"version": 4}}) as writer:
        writer.add("unused", torch.ones(2 * CHUNK_BYTES + 7, dtype=torch.uint8))
        writer.add("left", left)
        writer.add("right", right, compression="zlib")
    anchor = export_archive_index(path, snapshot)
    return path, snapshot, anchor, left, right


@pytest.mark.parametrize("compression", ["preserve", "zlib"])
def test_split_native_pipe_matches_seekable_shards_and_retains_next_record(
    tmp_path, checkpoint, monkeypatch, compression
):
    source, snapshot, anchor, left, right = checkpoint
    wanted, actual = tmp_path / "known.tzm", tmp_path / "streamed.tzm"
    complete = source.read_bytes()
    marker = b"next record"
    read_fd, write_fd = os.pipe()
    errors = []
    names = ("left", "right")

    def send():
        try:
            with os.fdopen(write_fd, "wb") as pipe:
                pipe.write(complete)
                pipe.write(marker)
        except OSError as error:
            errors.append(error)

    def no_spool(*args, **kwargs):
        pytest.fail(
            "Forward split should write shards directly from the source"
        )

    split_archive(
        source,
        wanted,
        max_shard_bytes=right.nbytes,
        names=names,
        compression=compression,
    )
    thread = Thread(target=send)
    thread.start()
    try:
        with os.fdopen(read_fd, "rb") as stream:
            with monkeypatch.context() as patch:
                patch.setattr(
                    "torcharchive.archive.tempfile.TemporaryFile", no_spool
                )
                assert (
                    split_archive_stream(
                        stream,
                        snapshot,
                        actual,
                        max_shard_bytes=right.nbytes,
                        names=reversed(names),
                        expected_index_sha256=anchor,
                        expected_archive_sha256=hashlib.sha256(
                            complete
                        ).hexdigest(),
                        length=len(complete),
                        compression=compression,
                    )
                    == actual
                )
            assert stream.read(len(marker)) == marker
    finally:
        thread.join(timeout=5)
    assert not errors and not thread.is_alive()
    expected, written = [
        json.loads(path.read_bytes()) for path in (wanted, actual)
    ]
    assert expected.pop("directory") != written.pop("directory")
    assert expected == written
    with ShardedArchiveReader(actual) as reader:
        assert list(reader) == list(names)
        assert reader.state_metadata == {"": {"version": 4}}
        left_shard, right_shard = reader.shard_files
        assert reader["left"].equal(left)
        assert reader["right"].equal(right)
    with ArchiveReader(left_shard) as reader:
        assert reader.info("left").codec == (
            "raw" if compression == "preserve" else "zlib"
        )
    with ArchiveReader(right_shard) as reader:
        assert reader.info("right").codec == "zlib"


def test_forward_split_checks_metadata_before_payload_and_discards_failed_generation(
    tmp_path, checkpoint, monkeypatch
):
    source, snapshot, anchor, _, right = checkpoint
    manifest = tmp_path / "staged.tzm"
    normalized = source.read_bytes()
    options = {
        "expected_index_sha256": anchor,
        "names": ["left", "right"],
        "max_shard_bytes": right.nbytes,
        "compression": "preserve",
    }
    incoming = io.BytesIO(normalized)
    manifest.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        split_archive_stream(incoming, snapshot, manifest, **options)
    assert incoming.tell() == 0 and manifest.read_bytes() == b"existing"
    manifest.unlink()
    with pytest.raises(ArchiveError, match="exceeds the shard byte budget"):
        split_archive_stream(
            incoming, snapshot, manifest, **{**options, "max_shard_bytes": 12}
        )
    assert incoming.tell() == 0

    linked = os.link

    def must_not_link(*args, **kwargs):
        pytest.fail("A failed source frame must not be published")

    changed = normalized[:-1] + bytes((normalized[-1] ^ 1,))
    with monkeypatch.context() as patch:
        patch.setattr(os, "link", must_not_link)
        with pytest.raises(IntegrityError, match="footer differs"):
            split_archive_stream(
                io.BytesIO(changed), snapshot, manifest, **options
            )
    assert os.link is linked
    assert not manifest.exists() and not list(
        tmp_path.glob(".torcharchive-shards-*")
    )

    with ArchiveReader(source) as reader:
        fault_at = reader.info("right").offset
    damaged = bytearray(normalized)
    damaged[fault_at] ^= 1
    with pytest.raises(ArchiveError, match="Invalid compressed data"):
        split_archive_stream(io.BytesIO(damaged), snapshot, manifest, **options)
    assert not manifest.exists() and not list(
        tmp_path.glob(".torcharchive-shards-*")
    )


def test_forward_split_checks_cancellation_while_skipping_an_input_tensor(
    tmp_path, checkpoint
):
    source, snapshot, anchor, _, right = checkpoint
    complete = source.read_bytes()
    cancel = Event()

    class CancelWhileSkipping(io.BytesIO):
        def readinto(self, target):
            count = super().readinto(target)
            if self.tell() >= CHUNK_BYTES:
                cancel.set()
            return count

    incoming = CancelWhileSkipping(complete)
    manifest = tmp_path / "cancelled.tzm"
    with pytest.raises(ShardPublicationCancelled):
        split_archive_stream(
            incoming,
            snapshot,
            manifest,
            max_shard_bytes=right.nbytes,
            names=["right"],
            expected_index_sha256=anchor,
            cancel=cancel,
        )
    assert CHUNK_BYTES <= incoming.tell() < len(complete)
    assert not manifest.exists() and not list(
        tmp_path.glob(".torcharchive-shards-*")
    )


def test_forward_split_rekeys_encrypted_shards_after_late_authentication(
    tmp_path,
):
    pytest.importorskip("torcharchive._aead")
    source_key, target_key = bytes(range(32)), b"\x32" * 32
    source, snapshot, manifest = (
        tmp_path / name
        for name in ("source.tze", "source.index.tze", "model.tzm")
    )
    with ArchiveWriter(source, encryption_key=source_key) as writer:
        writer.add("weight", torch.arange(29, dtype=torch.int32))
        writer.add("optimizer", torch.zeros(31), compression="zlib")
    anchor = export_archive_index(
        source, snapshot, source_encryption_key=source_key
    )
    physical = source.read_bytes()
    options = {
        "expected_index_sha256": anchor,
        "source_encryption_key": source_key,
        "destination_encryption_key": target_key,
        "max_shard_bytes": 128,
        "compression": "preserve",
    }
    corrupted = physical[:-1] + bytes((physical[-1] ^ 1,))
    with pytest.raises(IntegrityError, match="footer authentication failed"):
        split_archive_stream(
            io.BytesIO(corrupted), snapshot, manifest, **options
        )
    assert not manifest.exists() and not list(
        tmp_path.glob(".torcharchive-shards-*")
    )
    split_archive_stream(io.BytesIO(physical), snapshot, manifest, **options)
    with pytest.raises(IntegrityError, match="authentication failed"):
        ShardedArchiveReader(manifest, encryption_key=source_key)
    with ShardedArchiveReader(manifest, encryption_key=target_key) as reader:
        assert len(reader.shard_files) == 2
        assert all(shard.suffix == ".tze" for shard in reader.shard_files)
        assert reader["weight"].equal(torch.arange(29, dtype=torch.int32))
        assert reader["optimizer"].equal(torch.zeros(31))
        reader.verify()
