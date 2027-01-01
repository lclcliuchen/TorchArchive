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
        before_entries = before._entries
        after_entries = after._entries
        baseline_index = before.index_sha256
        candidate_index = after.index_sha256
        metadata_changed = before._metadata != after._metadata
    before_tensors = 0
    before_nbytes = 0
    before_stored = 0
    removed = []
    changed = []
    unchanged = 0
    for name, left in before_entries.items():
        before_tensors += 1
        before_nbytes += left.nbytes
        before_stored += left.stored_nbytes
        right = after_entries.get(name)
        if right is None:
            removed.append({"name": name, **_record(left)})
            continue
        if (
            left.dtype == right.dtype
            and left.shape == right.shape
            and left.nbytes == right.nbytes
            and left.stored_nbytes == right.stored_nbytes
            and left.codec == right.codec
            and left.sha256 == right.sha256
        ):
            unchanged += 1
            continue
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
    after_tensors = 0
    after_nbytes = 0
    after_stored = 0
    added = []
    for name, right in after_entries.items():
        after_tensors += 1
        after_nbytes += right.nbytes
        after_stored += right.stored_nbytes
        if name not in before_entries:
            added.append({"name": name, **_record(right)})
    return {
        "baseline": {
            "index_sha256": baseline_index,
            "tensors": before_tensors,
            "nbytes": before_nbytes,
            "stored_nbytes": before_stored,
        },
        "candidate": {
            "index_sha256": candidate_index,
            "tensors": after_tensors,
            "nbytes": after_nbytes,
            "stored_nbytes": after_stored,
        },
        "metadata_changed": metadata_changed,
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged": unchanged,
    }
