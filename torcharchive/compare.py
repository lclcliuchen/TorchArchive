"""Compare native archive indexes without reading tensor payloads."""

from contextlib import ExitStack

from .archive import ArchiveReader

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
    tensors = 0
    nbytes = 0
    stored_nbytes = 0
    for info in reader._entries.values():
        tensors += 1
        nbytes += info.nbytes
        stored_nbytes += info.stored_nbytes
    return {
        "index_sha256": reader.index_sha256,
        "tensors": tensors,
        "nbytes": nbytes,
        "stored_nbytes": stored_nbytes,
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
        if left.stored_nbytes != right.stored_nbytes:
            changes.append("stored_nbytes")
        if left.codec != right.codec:
            changes.append("codec")
        if left.sha256 != right.sha256:
            changes.append("sha256")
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
