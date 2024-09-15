"""Copy an exact native archive index and footer for a forward reader."""

import os
from pathlib import Path

from .archive import (
    _archive_read_limits,
    _AtomicFile,
    _index_digest,
    _separate_paths,
    _write,
)
from .format import (
    MAX_INDEX_BYTES,
    IntegrityError,
    _read_index_trailer,
    decode_index,
)
from .shards import _regular_file, _revision


def _check_index_source(file, path, initial):
    expected = _revision(initial)
    try:
        current = _revision(path.stat())
    except FileNotFoundError:
        raise IntegrityError("Archive index input was removed") from None
    if expected != current or expected != _revision(os.fstat(file.fileno())):
        raise IntegrityError("Archive index input changed during verification")


def export_archive_index(
    source,
    destination,
    *,
    max_index_bytes=MAX_INDEX_BYTES,
    expected_index_sha256=None,
):
    """Copy the checked trailer of a local plaintext archive and return its index SHA-256."""
    _, limit = _archive_read_limits(1, max_index_bytes)
    trusted = _index_digest(expected_index_sha256)
    source, destination = Path(source), Path(destination)
    _separate_paths(source, destination)
    file, initial = _regular_file(
        source.resolve(strict=True), label="Archive indexes"
    )
    with file:
        index, footer, offset, digest = _read_index_trailer(
            file, max_index_bytes=limit, expected_digest=trusted
        )
        decode_index(index, offset)
        _check_index_source(file, source, initial)
        with _AtomicFile(destination) as output:
            _write(output.file, index)
            _write(output.file, footer)
            _check_index_source(file, source, initial)
            _separate_paths(source, destination)
            output.commit()
    return digest.hex()
