import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    save_state_dict,
    split_archive,
)


class _MetaArena(torch.nn.Module):
    def __init__(self, *, overlap=False):
        super().__init__()
        backing = torch.empty(16, device="meta")
        self.weight = torch.nn.Parameter(backing[2:6].reshape(2, 2))
        start = 5 if overlap else 9
        self.register_buffer("offset", backing[start : start + 3])

    def forward(self, x):
        return x @ self.weight.T + self.offset[:2]


def _checkpoint(tmp_path):
    path = tmp_path / "weights.tza"
    values = {
        "weight": torch.arange(4).reshape(2, 2).float(),
        "offset": torch.arange(3).float() + 7,
    }
    save_state_dict(values, path)
    return path, values


def test_complete_meta_views_use_one_initialized_cpu_backing(tmp_path):
    path, values = _checkpoint(tmp_path)
    model = _MetaArena()
    original = model.weight
    with ArchiveReader(path, max_tensor_bytes=64) as reader:
        reader.load_into_module(model)
    assert (
        model.weight is not original
        and model.weight.is_leaf
        and model.weight.requires_grad
    )
    assert (model.weight.storage_offset(), model.offset.storage_offset()) == (
        2,
        9,
    )
    assert model.weight.untyped_storage() == model.offset.untyped_storage()
    assert model.weight.untyped_storage().nbytes() == 64
    assert torch.equal(model.weight, values["weight"])
    assert torch.equal(model.offset, values["offset"])
    whole = torch.empty(0).set_(model.weight.untyped_storage(), 0, (16,), (1,))
    unrepresented = whole[
        list(range(2)) + list(range(6, 9)) + list(range(12, 16))
    ]
    assert torch.count_nonzero(unrepresented) == 0
    x = torch.tensor([[1.0, 2.0]])
    expected = x @ values["weight"].T + values["offset"][:2]
    assert torch.equal(model(x), expected)


@pytest.mark.parametrize(
    ("options", "overlap", "limit", "message"),
    [
        ({"names": "weight"}, False, 64, "shares storage"),
        ({}, True, 64, "overlapping allocations"),
        ({}, False, 63, "Shared meta storage exceeds"),
    ],
)
def test_invalid_or_over_budget_meta_views_fail_before_registration(
    tmp_path,
    options,
    overlap,
    limit,
    message,
):
    path, _ = _checkpoint(tmp_path)
    model = _MetaArena(overlap=overlap)
    weight, offset = model.weight, model.offset
    with ArchiveReader(path, max_tensor_bytes=limit) as reader:
        with pytest.raises(ArchiveError, match=message):
            reader.load_into_module(model, **options)
    assert weight.is_meta and offset.is_meta
    assert model.weight is weight and model.offset is offset


def test_cross_shard_meta_family_is_published_only_after_its_last_verified_slice(
    tmp_path,
):
    path, values = _checkpoint(tmp_path)
    manifest = tmp_path / "weights.tzm"
    split_archive(path, manifest, max_shard_bytes=16)
    model = _MetaArena()
    with ShardedArchiveReader(manifest) as reader:
        assert reader.info("weight").shard != reader.info("offset").shard
        second = reader.shard_files[-1]
        reader.load_into_module(model)
    assert model.weight.untyped_storage() == model.offset.untyped_storage()
    assert torch.equal(model.offset, values["offset"])

    data = second.read_bytes()
    second.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    model = _MetaArena()
    original_weight, original_offset = model.weight, model.offset
    with ShardedArchiveReader(manifest) as reader:
        with pytest.raises(IntegrityError, match="size or SHA-256"):
            reader.load_into_module(model)
    assert model.weight is original_weight and model.offset is original_offset
