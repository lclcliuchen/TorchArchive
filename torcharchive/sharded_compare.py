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


def _summary(reader):
    tensors = 0
    nbytes = 0
    for info in reader._entries.values():
        tensors += 1
        nbytes += info.nbytes
    return {
        "tensors": tensors,
        "nbytes": nbytes,
        "shards": len(reader._shards),
        "shard_file_bytes": sum(
            shard.size for shard in reader._shards.values()
        ),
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
        baseline_summary = _summary(before)
        candidate_summary = _summary(after)
        before_entries = before._entries
        after_entries = after._entries
        before_names = list(before_entries)
        after_names = list(after_entries)
        metadata_changed = before._metadata != after._metadata

    added = [
        {"name": name, **_record(after_entries[name])}
        for name in after_names
        if name not in before_entries
    ]
    removed = [
        {"name": name, **_record(before_entries[name])}
        for name in before_names
        if name not in after_entries
    ]
    changed = []
    moved = []
    unchanged = 0
    for name in before_names:
        right = after_entries.get(name)
        if right is None:
            continue
        left = before_entries[name]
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
    return {
        "baseline": baseline_summary,
        "candidate": candidate_summary,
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
