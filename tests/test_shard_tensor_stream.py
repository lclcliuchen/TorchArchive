import hashlib
from threading import Thread

import pytest
import torch

from torcharchive import (
    IntegrityError,
    RemoteShardedArchiveReader,
    ShardedArchiveReader,
    save_state_dict,
    split_archive,
)
from test_remote_shards import _endpoint


def _fixture(folder):
    path, manifest = folder / "source.tza", folder / "model.tzm"
    values = {
        name: torch.full((4,), value)
        for value, name in enumerate(("a", "b", "skipped"), 1)
    }
    save_state_dict(values, path)
    split_archive(path, manifest, max_shard_bytes=32)
    with ShardedArchiveReader(manifest) as reader:
        files = reader.shard_files
    return manifest, files, values


def test_ordered_shard_stream_stops_on_a_late_bad_file(tmp_path):
    manifest, files, expected = _fixture(tmp_path)
    bad = files[0].read_bytes()
    files[0].write_bytes(bad[:-1] + bytes([bad[-1] ^ 1]))
    with ShardedArchiveReader(manifest) as reader:
        stream = reader.iter_tensors(["b", "a"])
        name, first = next(stream)
        assert name == "b" and torch.equal(first, expected["b"])
        with pytest.raises(IntegrityError, match="size or SHA-256"):
            next(stream)
        assert not reader._open_archives


@pytest.mark.parametrize(
    "reader_kind", ["local", "remote-spool", "remote-range"]
)
def test_parent_can_close_a_suspended_sharded_iterator_from_another_thread(
    tmp_path, reader_kind
):
    manifest, files, expected = _fixture(tmp_path)
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        reader = (
            ShardedArchiveReader(manifest)
            if reader_kind == "local"
            else RemoteShardedArchiveReader(
                origin + paths[0],
                http=True,
                range_only=reader_kind == "remote-range",
                expected_manifest_sha256=anchor,
            )
        )
        with reader:
            stream = reader.iter_tensors(["b", "a"])
            name, output = next(stream)
            assert name == "b" and torch.equal(output, expected["b"])
            if reader_kind != "local":
                assert {entry[1] for entry in requests} == {paths[0], paths[2]}
            thread = Thread(target=reader.close)
            thread.start()
            thread.join(2)
            if thread.is_alive():
                stream.close()
                thread.join()
                pytest.fail("the suspended iterator blocked closing the reader")
            with pytest.raises(ValueError, match="closed"):
                next(stream)
            assert torch.equal(output, expected["b"])


def test_remote_range_iterator_reuses_each_shard_for_contiguous_selection(
    tmp_path,
):
    path = tmp_path / "source.tza"
    manifest = tmp_path / "model.tzm"
    values = {
        name: torch.arange(4, dtype=torch.float32) + index
        for index, name in enumerate(("a", "ignored", "b", "skip_other_shard"))
    }
    save_state_dict(values, path)
    split_archive(path, manifest, max_shard_bytes=48)
    with ShardedArchiveReader(manifest) as reader:
        files = reader.shard_files
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=anchor,
        ) as reader:
            streamed = dict(reader.iter_tensors(["b", "a"], prefetch_workers=2))
            assert list(streamed) == ["b", "a"]
            assert all(
                torch.equal(tensor, values[name])
                for name, tensor in streamed.items()
            )
            assert not reader._range_archives
        shard_reads = [entry for entry in requests if entry[1] == paths[1]]
        assert sum(entry[2] == "bytes=0-0" for entry in shard_reads) == 1
        assert {entry[1] for entry in requests} == {paths[0], paths[1]}
