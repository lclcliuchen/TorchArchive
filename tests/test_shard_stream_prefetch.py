from contextlib import closing
from threading import Barrier, Lock, current_thread

import numpy as np
import pytest
import torch

from torcharchive import (
    IntegrityError,
    RemoteShardedArchiveReader,
    ShardedArchiveReader,
    save_state_dict,
    shards,
    split_archive,
)
from test_remote_shards import _endpoint


def _small_checkpoint(tmp_path):
    source, manifest = tmp_path / "archive.tza", tmp_path / "manifest.tzm"
    state = {
        name: torch.arange(11, dtype=torch.int32) + value
        for value, name in enumerate(("first", "second", "unused", "last"))
    }
    save_state_dict(state, source)
    split_archive(source, manifest, max_shard_bytes=44)
    return manifest, state


@pytest.mark.parametrize("arrays", [False, True])
def test_local_shard_stream_prefetch_checks_independent_files_in_output_order(
    tmp_path, monkeypatch, arrays
):
    manifest, state = _small_checkpoint(tmp_path)
    selected = ["second", "first", "last"]
    gate, lock = Barrier(2, timeout=3), Lock()
    hashed, opened = [], []
    consuming = current_thread()
    digest = shards._file_digest
    open_shard = shards._ShardDirectory.open

    def hash_in_worker(file, info, cancel=None):
        assert current_thread() is not consuming
        with lock:
            hashed.append(info.st_ino)
            ordinal = len(hashed)
        if ordinal <= 2:
            gate.wait()
        return digest(file, info, cancel)

    def record_open(directory, name):
        file, info = open_shard(directory, name)
        with lock:
            opened.append(file)
            assert sum(not handle.closed for handle in opened) <= 2
        return file, info

    with ShardedArchiveReader(manifest) as reader:
        first, second, unused, last = reader.shard_files
        unused.write_bytes(b"unused invalid data")
        monkeypatch.setattr(shards, "_file_digest", hash_in_worker)
        monkeypatch.setattr(shards._ShardDirectory, "open", record_open)
        iterate = reader.iter_numpy_arrays if arrays else reader.iter_tensors
        with closing(iterate(selected, shard_prefetch_workers=2)) as stream:
            output = dict(stream)
        assert not reader._prefetched_streams
    assert list(output) == selected
    assert sorted(hashed) == sorted(
        file.stat().st_ino for file in (first, second, last)
    )
    assert all(handle.closed for handle in opened)
    for name, value in output.items():
        if arrays:
            assert np.array_equal(value, state[name].numpy())
        else:
            assert value.equal(state[name])


def test_shard_stream_prefetch_reports_failure_after_verified_earlier_value(
    tmp_path,
):
    manifest, state = _small_checkpoint(tmp_path)
    with ShardedArchiveReader(manifest) as reader:
        reader.shard_files[1].write_bytes(b"bad")
        with closing(
            reader.iter_tensors(["first", "second"], shard_prefetch_workers=2)
        ) as stream:
            name, first = next(stream)
            assert name == "first" and first.equal(state["first"])
            with pytest.raises(IntegrityError, match="SHA-256"):
                next(stream)
        assert not reader._prefetched_streams
        assert reader["last"].equal(state["last"])


def test_reader_close_cancels_a_paused_shard_stream(tmp_path, monkeypatch):
    manifest, _ = _small_checkpoint(tmp_path)
    open_shard = shards._ShardDirectory.open
    opened = []

    def record_open(directory, name):
        file, info = open_shard(directory, name)
        opened.append(file)
        return file, info

    monkeypatch.setattr(shards._ShardDirectory, "open", record_open)
    with ShardedArchiveReader(manifest) as reader:
        with closing(reader.iter_tensors(shard_prefetch_workers=2)) as stream:
            assert next(stream)[0] == "first"
            reader.close()
            assert opened and all(file.closed for file in opened)
            assert not reader._prefetched_streams
            with pytest.raises(ValueError, match="closed"):
                next(stream)


def test_remote_shards_keep_range_prefetch_and_reject_local_admission_workers(
    tmp_path,
):
    manifest, _ = _small_checkpoint(tmp_path)
    with ShardedArchiveReader(manifest) as reader:
        paths = reader.shard_files
    with _endpoint(manifest, paths) as (origin, routes, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + routes[0], http=True
        ) as reader:
            requests.clear()
            with pytest.raises(ValueError, match="requires local shards"):
                next(reader.iter_tensors(["first"], shard_prefetch_workers=2))
        assert not requests
