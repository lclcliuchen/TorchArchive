import hashlib
import mmap
from collections import OrderedDict

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)


def test_mapped_state_dict_runs_a_meta_model_and_keeps_mutations_private(
    tmp_path, monkeypatch
):
    torch.manual_seed(10)
    model = torch.nn.Sequential(
        torch.nn.Linear(7, 3, dtype=torch.float64),
        torch.nn.LayerNorm(3, dtype=torch.float64),
    )
    model.eval()
    weights = model.state_dict()
    names = tuple(weights)
    values = OrderedDict(
        [("leading", torch.tensor([7], dtype=torch.uint8)), *weights.items()]
    )
    values._metadata = weights._metadata
    checkpoint = tmp_path / "model.tza"
    save_state_dict(values, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    features = torch.arange(35, dtype=torch.float64).reshape(5, 7)
    predictions = model(features).detach()
    mappings = []
    implementation = mmap.mmap

    def observe(descriptor, length, *, access, offset):
        mappings.append((length, access, offset))
        return implementation(descriptor, length, access=access, offset=offset)

    monkeypatch.setattr(mmap, "mmap", observe)
    with ArchiveReader(checkpoint, max_tensor_bytes=1) as archive:
        assert archive.info(names[0]).offset % 8 != 0
        state = archive.map_state_dict(names, max_mapping_bytes=65536)
        assert state._metadata == weights._metadata
        assert list(state) == list(names)
    assert len(mappings) == 1 and mappings[0][1] == mmap.ACCESS_COPY
    copied = torch.nn.Sequential(
        torch.nn.Linear(7, 3, dtype=torch.float64, device="meta"),
        torch.nn.LayerNorm(3, dtype=torch.float64, device="meta"),
    )
    copied.load_state_dict(state, assign=True)
    copied.eval()
    assert copied[0].weight.data_ptr() == state["0.weight"].data_ptr()
    assert copied(features).detach().equal(predictions)
    assert copied[0].weight.device.type == "cpu"

    with torch.no_grad():
        copied[0].weight[0].fill_(117)
    assert state["0.weight"][0].eq(117).all()
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    with ArchiveReader(checkpoint) as reopened:
        assert reopened["0.weight"].equal(weights["0.weight"])


def test_mapped_tensors_validate_byte_limit_and_unmaterialized_payloads(
    tmp_path,
):
    path = tmp_path / "types.tza"
    values = {
        "scalar": torch.tensor(300, dtype=torch.int64),
        "empty": torch.empty((0, 3), dtype=torch.bool),
        "bfloat": torch.arange(40, dtype=torch.bfloat16),
    }
    save_state_dict(values, path)
    with ArchiveReader(path, max_tensor_bytes=1) as archive:
        assert archive.map_tensor("scalar").item() == 300
        empty = archive.map_tensor("empty", max_mapping_bytes=0)
        assert empty.shape == (0, 3) and empty.dtype == torch.bool
        bfloat = archive.map_tensor("bfloat")
        assert bfloat.dtype == torch.bfloat16 and bfloat.equal(values["bfloat"])
        with pytest.raises(ArchiveError, match="exceeding the limit"):
            archive.map_tensor("bfloat", max_mapping_bytes=1)
        with pytest.raises(ArchiveError, match="more than once"):
            archive.map_state_dict(("scalar", "scalar"))

    packed = tmp_path / "encoded.tza"
    save_state_dict(values, packed, compression="zlib")
    with ArchiveReader(packed) as reader:
        with pytest.raises(ArchiveError, match="unencrypted raw"):
            reader.map_state_dict()


def test_copy_on_write_mapping_fails_when_last_selected_payload_is_damaged(
    tmp_path,
):
    source = tmp_path / "model.tza"
    state = {"first": torch.arange(30), "last": torch.arange(45)}
    save_state_dict(state, source)
    with ArchiveReader(source) as archive:
        last = archive.info("last")
        with source.open("r+b") as writer:
            writer.seek(last.offset + last.nbytes - 1)
            actual = writer.read(1)
            writer.seek(last.offset + last.nbytes - 1)
            writer.write(bytes([actual[0] ^ 1]))
        with pytest.raises(IntegrityError, match="last.*SHA-256"):
            archive.map_state_dict(("first", "last"))
        assert archive.map_tensor("first").equal(state["first"])


def test_mapped_sharded_state_dict_keeps_model_metadata_and_private_tensor_updates(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    from torcharchive import ShardedArchiveReader, split_archive

    torch.manual_seed(7)
    source, manifest = tmp_path / "model.tza", tmp_path / "model.tzm"
    model = torch.nn.Sequential(torch.nn.Linear(16, 4), torch.nn.BatchNorm1d(4))
    model.eval()
    state = model.state_dict()
    save_state_dict(state, source)
    split_archive(source, manifest, max_shard_bytes=256)
    samples = torch.arange(48, dtype=torch.float32).reshape(3, 16)
    expected = model(samples).detach()
    with ShardedArchiveReader(manifest, max_tensor_bytes=1) as checkpoint:
        assert len(checkpoint.shard_files) == 2
        prior = {
            file: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in checkpoint.shard_files
        }
        opened = []
        original = checkpoint._open

        @contextmanager
        def counting(filename):
            opened.append(filename)
            with original(filename) as verified:
                yield verified

        monkeypatch.setattr(checkpoint, "_open", counting)
        keys = tuple(reversed(state))
        mapped = checkpoint.map_state_dict(keys, max_shard_mapping_bytes=65536)
        assert list(mapped) == list(keys)
        assert mapped._metadata == state._metadata
        assert len(set(opened)) == len(opened) == 2
        assert not checkpoint._open_archives
        with pytest.raises(ArchiveError, match="exceeding the limit"):
            checkpoint.map_tensor("0.weight", max_mapping_bytes=1)

    restored = torch.nn.Sequential(
        torch.nn.Linear(16, 4, device="meta"),
        torch.nn.BatchNorm1d(4, device="meta"),
    )
    restored.load_state_dict(mapped, assign=True)
    restored.eval()
    assert restored(samples).detach().equal(expected)
    assert restored[0].weight.data_ptr() == mapped["0.weight"].data_ptr()
    with torch.no_grad():
        restored[1].running_mean.add_(71)
        restored[0].weight.add_(8)
    assert all(
        hashlib.sha256(file.read_bytes()).hexdigest() == digest
        for file, digest in prior.items()
    )
    with ShardedArchiveReader(manifest) as checkpoint:
        checkpoint.verify()
        assert checkpoint["0.weight"].equal(state["0.weight"])
        assert checkpoint["1.running_mean"].equal(state["1.running_mean"])


class _TiedEmbedding(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.embedding = torch.nn.Embedding(41, 11, device=device)
        self.projection = torch.nn.Linear(11, 41, bias=False, device=device)
        self.projection.weight = self.embedding.weight
        self.register_buffer(
            "offset", torch.arange(41, device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "scratch", torch.empty(5, device=device), persistent=False
        )

    def forward(self, inputs):
        return self.projection(self.embedding(inputs)) + self.offset


def test_mapped_meta_model_hydration_preserves_parameter_ties_and_private_buffer_writes(
    tmp_path, monkeypatch
):
    torch.manual_seed(240)
    normal = _TiedEmbedding("cpu")
    normal.embedding.weight.requires_grad_(False)
    checkpoint = tmp_path / "original.tza"
    save_state_dict(normal.state_dict(), checkpoint)
    sample = torch.tensor([0, 7, 2, 40])
    expected = normal(sample)
    initialized = _TiedEmbedding("meta")
    initialized.embedding.weight.requires_grad_(False)
    scratch = initialized.scratch
    with ArchiveReader(checkpoint, max_tensor_bytes=1) as archive:

        def unexpected_read(*args, **kwargs):
            pytest.fail(
                "mapped hydration attempted to allocate decoded tensors"
            )

        monkeypatch.setattr(archive, "read", unexpected_read)
        assert (
            archive.hydrate_mapped_module(
                initialized, max_mapping_bytes=1 << 16
            )
            is initialized
        )
    assert initialized.embedding.weight is initialized.projection.weight
    assert not initialized.embedding.weight.requires_grad
    assert initialized.scratch is scratch and scratch.is_meta
    assert initialized(sample).equal(expected)
    initialized.offset.add_(1)
    torch.testing.assert_close(initialized(sample), expected + 1)
    with ArchiveReader(checkpoint) as archive:
        assert archive["offset"].equal(normal.offset)


def test_mapped_meta_model_stays_untouched_if_a_tied_payload_fails_its_digest(
    tmp_path,
):
    checkpoint = tmp_path / "original.tza"
    original = _TiedEmbedding("cpu")
    save_state_dict(original.state_dict(), checkpoint)
    target = _TiedEmbedding("meta")
    state = target.state_dict(keep_vars=True)
    with ArchiveReader(checkpoint) as archive:
        damaged = archive.info("projection.weight")
        with checkpoint.open("r+b") as source:
            source.seek(damaged.offset + damaged.nbytes - 1)
            value = source.read(1)
            source.seek(damaged.offset + damaged.nbytes - 1)
            source.write(bytes([value[0] ^ 1]))
        with pytest.raises(IntegrityError, match="projection.weight.*SHA-256"):
            archive.hydrate_mapped_module(target)
    actual = target.state_dict(keep_vars=True)
    assert all(
        actual[name] is value and value.is_meta for name, value in state.items()
    )
    assert target.embedding.weight is target.projection.weight


def test_mapped_hydration_preserves_ties_across_separately_verified_local_shards(
    tmp_path,
):
    from torcharchive import ShardedArchiveReader, split_archive

    torch.manual_seed(37)
    normal = _TiedEmbedding("cpu")
    native, manifest = tmp_path / "complete.tza", tmp_path / "model.tzm"
    save_state_dict(normal.state_dict(), native)
    split_archive(
        native, manifest, max_shard_bytes=normal.embedding.weight.nbytes
    )
    target = _TiedEmbedding("meta")
    input_ids = torch.tensor([2, 32, 8, 4])
    with ShardedArchiveReader(manifest, max_tensor_bytes=1) as checkpoint:
        entry = checkpoint.info("projection.weight")
        assert entry.shard != checkpoint.info("embedding.weight").shard
        final_shard = next(
            path for path in checkpoint.shard_files if path.name == entry.shard
        )
        with pytest.raises(ArchiveError, match="exceeding the limit"):
            checkpoint.hydrate_mapped_module(target, max_shard_mapping_bytes=1)
        assert all(value.is_meta for value in target.state_dict().values())
        assert (
            checkpoint.hydrate_mapped_module(
                target, max_shard_mapping_bytes=1 << 16
            )
            is target
        )
        assert not checkpoint._open_archives
    assert target.projection.weight is target.embedding.weight
    assert target(input_ids).detach().equal(normal(input_ids).detach())
    del target

    prior = final_shard.read_bytes()
    final_shard.write_bytes(prior[:-1] + bytes([prior[-1] ^ 1]))
    untouched = _TiedEmbedding("meta")
    before = untouched.state_dict(keep_vars=True)
    with ShardedArchiveReader(manifest) as checkpoint:
        with pytest.raises(IntegrityError, match="size or SHA-256"):
            checkpoint.hydrate_mapped_module(untouched)
    after = untouched.state_dict(keep_vars=True)
    assert all(
        after[name] is expected and expected.is_meta
        for name, expected in before.items()
    )


@pytest.mark.parametrize("api", ["map_numpy_many", "map_state_dict"])
def test_local_shard_mappings_honor_one_total_budget_before_mapping_the_next_shard(
    tmp_path, monkeypatch, api
):
    from torcharchive import ShardedArchiveReader, split_archive

    source, manifest = tmp_path / "native.tza", tmp_path / "archive.tzm"
    state = {
        "one": torch.ones(256),
        "two": torch.arange(256, dtype=torch.float32),
    }
    save_state_dict(state, source)
    split_archive(source, manifest, max_shard_bytes=1024)
    observed = []
    implementation = mmap.mmap

    def count(descriptor, length, *, access, offset):
        observed.append(length)
        return implementation(descriptor, length, access=access, offset=offset)

    monkeypatch.setattr(mmap, "mmap", count)
    with ShardedArchiveReader(manifest) as reader:
        mapper = getattr(reader, api)
        successful = mapper(
            max_shard_mapping_bytes=2048, max_total_mapping_bytes=4096
        )
        assert list(successful) == list(state) and len(observed) == 2
        total = sum(observed)
        observed.clear()
        with pytest.raises(ArchiveError, match="total mapping limit"):
            mapper(
                max_shard_mapping_bytes=2048, max_total_mapping_bytes=total - 1
            )
        assert len(observed) == 1
        assert not reader._open_archives
        observed.clear()
        assert list(mapper(max_total_mapping_bytes=total)) == list(state)
        assert sum(observed) == total
