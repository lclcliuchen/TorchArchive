"""Compare sharded checkpoint manifests without reading tensor payloads."""

from contextlib import ExitStack

from .shards import ShardedArchiveReader

_CONTENT_FIELDS = ("dtype", "shape", "nbytes", "sha256")


def _record(info):
    return {
        "dtype": info.dtype,
        "shape": list(info.shape),
        "nbytes": info.nbytes,
        "sha256": info.sha256,
        "shard": info.shard,
    }


def _summary(reader):
    summary = reader.index_summary(largest=0)
    return {
        "tensors": summary["tensors"],
        "nbytes": summary["nbytes"],
        "shards": summary["shards"],
        "shard_file_bytes": summary["shard_file_bytes"],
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
        before_names = list(before)
        after_names = list(after)
        before_entries = {name: before.info(name) for name in before_names}
        after_entries = {name: after.info(name) for name in after_names}
        metadata_changed = before.state_metadata != after.state_metadata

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
        if name not in after_entries:
            continue
        left, right = before_entries[name], after_entries[name]
        changes = [
            field
            for field in _CONTENT_FIELDS
            if getattr(left, field) != getattr(right, field)
        ]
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
