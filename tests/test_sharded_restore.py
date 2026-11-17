import hashlib
from collections import Counter

import pytest
import torch

from torcharchive import (
    ArchiveError,
    IntegrityError,
    RemoteShardedArchiveReader,
    ShardedArchiveReader,
    save_state_dict,
    shards,
    split_archive,
)
from torcharchive.archive import CHUNK_BYTES
from test_remote_shards import _endpoint


def _model(*, populated=False):
    module = torch.nn.Module()
    module.register_buffer(
        "scale", torch.tensor(7 if populated else -1, dtype=torch.int64)
    )
    shape = (3, 32, 64, 64)
    value = torch.empty(shape, memory_format=torch.channels_last)
    value.fill_(4.5 if populated else -1.0)
    module.register_buffer("features", value)
    module.register_buffer("tied", value)
    return module


def _fixture(tmp_path):
    source, manifest = tmp_path / "source.tza", tmp_path / "source.tzm"
    model = _model(populated=True)
    save_state_dict(model.state_dict(), source, compression="zlib")
    split_archive(source, manifest, max_shard_bytes=model.features.nbytes)
    return manifest, model


def test_sharded_streaming_restore_verifies_then_reuses_one_admitted_shard_per_group(
    tmp_path, monkeypatch
):
    manifest, expected = _fixture(tmp_path)
    model = _model()
    original = model.features
    file_open = shards._ShardDirectory.open
    opened = []
    sizes = []
    empty = torch.empty

    def record_open(directory, name):
        opened.append(name)
        return file_open(directory, name)

    def bounded_alloc(*args, **kwargs):
        result = empty(*args, **kwargs)
        sizes.append(result.nbytes)
        return result

    with ShardedArchiveReader(manifest, max_tensor_bytes=1) as reader:
        expected_files = [file.name for file in reader.shard_files]
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.restore_module(model)
        assert model.scale.item() == -1
        monkeypatch.setattr(shards._ShardDirectory, "open", record_open)
        monkeypatch.setattr(torch, "empty", bounded_alloc)
        reader.restore_module(model, streaming=True)

    assert opened == expected_files * 2
    assert Counter(opened) == dict.fromkeys(expected_files, 2)
    assert sizes and max(sizes) <= CHUNK_BYTES < original.nbytes
    assert model.features is model.tied is original
    assert model.features.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(
        model.features, expected.features, rtol=0, atol=0
    )
    assert model.scale.item() == 7


def test_late_shard_integrity_failure_leaves_existing_module_intact(tmp_path):
    manifest, _ = _fixture(tmp_path)
    model = _model()
    with ShardedArchiveReader(manifest) as reader:
        reader.shard_files[-1].write_bytes(b"damaged shard")
        with pytest.raises(IntegrityError, match="SHA-256"):
            reader.restore_module(model, streaming=True)
    assert model.scale.item() == -1
    assert torch.all(model.features == -1)


def test_remote_sharded_streaming_restore_accepts_pinned_selected_payloads(
    tmp_path,
):
    manifest, expected = _fixture(tmp_path)
    model = _model()
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with ShardedArchiveReader(manifest) as reader:
        files = reader.shard_files
    with _endpoint(manifest, files) as (origin, routes, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + routes[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=digest,
            max_tensor_bytes=1,
        ) as reader:
            reader.restore_module(model, streaming=True)
        assert {item[1] for item in requests} == set(routes)
    assert model.features is model.tied
    torch.testing.assert_close(
        model.features, expected.features, rtol=0, atol=0
    )
    assert model.scale.item() == 7
