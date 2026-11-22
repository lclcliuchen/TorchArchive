"""Compare native archive indexes without reading tensor payloads."""

from contextlib import ExitStack

from .archive import ArchiveReader

_INDEX_FIELDS = ("dtype", "shape", "nbytes", "stored_nbytes", "codec", "sha256")


def _record(info):
    return {
        "dtype": info.dtype,
        "shape": list(info.shape),
        "nbytes": info.nbytes,
        "stored_nbytes": info.stored_nbytes,
        "codec": info.codec,
        "sha256": info.sha256,
    }


def _summary(reader):
    summary = reader.index_summary(largest=0)
    return {
        "index_sha256": summary["index_sha256"],
        "tensors": summary["tensors"],
        "nbytes": summary["nbytes"],
        "stored_nbytes": summary["stored_nbytes"],
    }


def compare_archives(baseline, candidate, *, encryption_key=None):
    """Compare two native archive indexes without reading payload bytes.

    ``baseline`` and ``candidate`` are archive paths or open
    :class:`ArchiveReader` objects. Both paths use the optional shared
    ``encryption_key`` when opening encrypted archives.

    The report contains index totals for both archives, added and removed
    tensor records, and changed tensors grouped by name. A tensor changes when
    its dtype, shape, decoded size, stored size, codec or logical SHA-256
    differs. State metadata is compared as a whole and reported through
    ``metadata_changed``.
    """
    with ExitStack() as resources:
        before = (
            baseline
            if isinstance(baseline, ArchiveReader)
            else resources.enter_context(
                ArchiveReader(baseline, encryption_key=encryption_key)
            )
        )
        after = (
            candidate
            if isinstance(candidate, ArchiveReader)
            else resources.enter_context(
                ArchiveReader(candidate, encryption_key=encryption_key)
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
    unchanged = 0
    for name in before_names:
        if name not in after_entries:
            continue
        left, right = before_entries[name], after_entries[name]
        changes = [
            field
            for field in _INDEX_FIELDS
            if getattr(left, field) != getattr(right, field)
        ]
        if not changes:
            unchanged += 1
            continue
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
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged": unchanged,
    }
