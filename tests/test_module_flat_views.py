import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    _module_select,
    save_state_dict,
    split_archive,
)


class _FlatModel(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        backing = torch.full((12,), -1.0, device=device)
        self.first = torch.nn.Parameter(backing[:4].reshape(2, 2))
        self.register_buffer("second", backing[4:8])
        self.register_buffer("other", backing[8:], persistent=False)


def _values():
    return {
        "first": torch.arange(4).reshape(2, 2).float(),
        "second": torch.arange(4).float() + 7,
    }


def test_selective_flat_storage_restore_preserves_parameters_views_and_unselected_bytes(
    tmp_path,
):
    state = _values()
    path = tmp_path / "weights.tza"
    save_state_dict(state, path)
    target = _FlatModel()
    first, second, other = target.first, target.second, target.other
    allocation = first.untyped_storage()
    with ArchiveReader(path) as reader:
        reader.load_into_module(target, names="second")
        assert target.first is first and torch.equal(
            first, torch.full((2, 2), -1.0)
        )
        assert target.second is second and torch.equal(second, state["second"])
        assert target.other is other and torch.equal(
            other, torch.full((4,), -1.0)
        )
        reader.load_into_module(target, names="first")
    assert (
        first.untyped_storage()
        == second.untyped_storage()
        == other.untyped_storage()
        == allocation
    )
    assert (
        first.requires_grad
        and first.storage_offset() == 0
        and second.storage_offset() == 4
    )
    assert torch.equal(first, state["first"])


def test_disjoint_module_views_load_across_shards_and_reject_a_late_bad_shard(
    tmp_path,
):
    state = _values()
    path, manifest = tmp_path / "weights.tza", tmp_path / "weights.tzm"
    save_state_dict(state, path)
    split_archive(path, manifest, max_shard_bytes=16)
    target = _FlatModel()
    with ShardedArchiveReader(manifest, prefetch_workers=1) as reader:
        assert reader.info("first").shard != reader.info("second").shard
        last = reader.shard_files[1]
        reader.load_into_module(target)
    for name, value in state.items():
        assert torch.equal(target.state_dict()[name], value)
    assert target.first.untyped_storage() == target.second.untyped_storage()

    data = last.read_bytes()
    last.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    target = _FlatModel()
    with ShardedArchiveReader(manifest) as reader:
        with pytest.raises(IntegrityError, match="size or SHA-256"):
            reader.load_into_module(target)
        assert all(
            torch.all(value == -1) for value in target.state_dict().values()
        )
        reader.load_into_module(target, names="first")
    assert torch.equal(target.first, state["first"])
    assert target.second.tolist() == [-1.0] * 4


def test_distinct_strided_peer_cannot_overlap_selected_contiguous_slice(
    tmp_path,
):
    target = torch.nn.Module()
    pool = torch.zeros(12)
    target.register_buffer("selected", pool[7:10])
    target.register_buffer("peer", pool[::3], persistent=False)
    path = tmp_path / "weights.tza"
    save_state_dict({"selected": torch.full((3,), 11.0)}, path)
    with ArchiveReader(path) as reader:
        with pytest.raises(ArchiveError, match="overlapping allocations"):
            reader.load_into_module(target, names="selected")
    assert torch.count_nonzero(pool) == 0


def test_meta_storage_peers_cannot_be_split_by_partial_materialization(
    tmp_path,
):
    path = tmp_path / "weights.tza"
    save_state_dict(_values(), path)
    target = _FlatModel("meta")
    first, other = target.first, target.other
    with ArchiveReader(path) as reader:
        with pytest.raises(ArchiveError, match="shares storage"):
            reader.load_into_module(target, names="first")
    assert target.first is first and target.other is other and first.is_meta


def test_partial_copy_failure_rolls_back_disjoint_views_in_shared_storage(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights.tza"
    save_state_dict(_values(), path)
    target = _FlatModel()
    original_copy = _module_select._copy_into
    failed = False

    def fail_second(tensor, chunks):
        nonlocal failed
        if tensor is target.second and not failed:
            failed = True
            tensor[0] = 123.0
            raise OSError("Injected failure writing second view")
        original_copy(tensor, chunks)

    monkeypatch.setattr(_module_select, "_copy_into", fail_second)
    with ArchiveReader(path) as reader:
        with pytest.raises(OSError, match="second view"):
            reader.load_into_module(target)
    for value in (*target.state_dict().values(), target.other):
        assert torch.all(value == -1)
    assert target.first.untyped_storage() == target.second.untyped_storage()
