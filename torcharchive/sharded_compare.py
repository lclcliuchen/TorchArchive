"""Compare sharded checkpoint manifests without reading tensor payloads."""

from contextlib import ExitStack

from .shards import ShardedArchiveReader

def _record(info):
    return {
        "dtype": info.dtype,
        "shape": list(info.shape),
        "nbytes": info.nbytes,
        "sha256": info.sha256,
        "shard": info.shard,
    }


def compare_sharded_archives(baseline, candidate, *, encryption_key=None):
    """Compare two shard manifests by tensor records and shard placement.

    ``baseline`` and ``candidate`` are manifest paths or open
    :class:`ShardedArchiveReader` objects. Payload bytes are not read.
    Tensor content changes are grouped by name; content-identical tensors that
    moved to another shard are reported separately in ``moved``.
    """
    with ExitStack() as resources:
        before = (
            baseline
            if isinstance(baseline, ShardedArchiveReader)
            else resources.enter_context(
                ShardedArchiveReader(baseline, encryption_key=encryption_key)
            )
        )
        after = (
            candidate
            if isinstance(candidate, ShardedArchiveReader)
            else resources.enter_context(
                ShardedArchiveReader(candidate, encryption_key=encryption_key)
            )
        )
        before_entries = before._entries
        after_entries = after._entries
        before_shards = len(before._shards)
        after_shards = len(after._shards)
        before_shard_bytes = sum(
            shard.size for shard in before._shards.values()
        )
        after_shard_bytes = sum(
            shard.size for shard in after._shards.values()
        )
        metadata_changed = before._metadata != after._metadata

    before_tensors = 0
    before_nbytes = 0
    removed = []
    changed = []
    moved = []
    unchanged = 0
    for name, left in before_entries.items():
        before_tensors += 1
        before_nbytes += left.nbytes
        right = after_entries.get(name)
        if right is None:
            removed.append({"name": name, **_record(left)})
            continue
        changes = []
        if left.dtype != right.dtype:
            changes.append("dtype")
        if left.shape != right.shape:
            changes.append("shape")
        if left.nbytes != right.nbytes:
            changes.append("nbytes")
        if left.sha256 != right.sha256:
            changes.append("sha256")
        shard_changed = left.shard != right.shard
        if not changes and not shard_changed:
            unchanged += 1
            continue
        if not changes:
            moved.append(
                {
                    "name": name,
                    "baseline_shard": left.shard,
                    "candidate_shard": right.shard,
                }
            )
            continue
        if shard_changed:
            changes.append("shard")
        changed.append(
            {
                "name": name,
                "changes": changes,
                "baseline": _record(left),
                "candidate": _record(right),
            }
        )
    after_tensors = 0
    after_nbytes = 0
    added = []
    for name, right in after_entries.items():
        after_tensors += 1
        after_nbytes += right.nbytes
        if name not in before_entries:
            added.append({"name": name, **_record(right)})
    return {
        "baseline": {
            "tensors": before_tensors,
            "nbytes": before_nbytes,
            "shards": before_shards,
            "shard_file_bytes": before_shard_bytes,
        },
        "candidate": {
            "tensors": after_tensors,
            "nbytes": after_nbytes,
            "shards": after_shards,
            "shard_file_bytes": after_shard_bytes,
        },
        "metadata_changed": metadata_changed,
        "identical": not (
            added or removed or changed or moved or metadata_changed
        ),
        "added": added,
        "removed": removed,
        "changed": changed,
        "moved": moved,
        "unchanged": unchanged,
    }
