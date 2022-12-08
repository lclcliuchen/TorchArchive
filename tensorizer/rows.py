"""Authenticate selected first-axis rows without downloading a whole tensor."""

import hashlib
import json
import operator
import os
import re
import stat
import struct
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

from ._http import HTTPRangeFile
from ._ranges import MAX_RANGE_BYTES
from ._s3 import S3RangeFile
from .archive import (
    ArchiveReader,
    _AtomicFile,
    _positive_integer,
    _separate_paths,
    _write,
)
from .format import (
    DTYPES,
    ENCRYPTED_MAGIC,
    MAX_INDEX_BYTES,
    ArchiveError,
    IntegrityError,
    _no_duplicate_fields,
    check_name,
    encode_index,
)

_HEADER = struct.Struct("<8sI")
_MAGIC = b"TZROW1\r\n"
_VERSION = 1
_MIN_PAGE_BYTES = 4 << 10
_DIGEST_BYTES = hashlib.sha256().digest_size
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def _revision(metadata):
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _local_revision(file):
    metadata = os.fstat(file.fileno())
    if not stat.S_ISREG(metadata.st_mode):
        raise ArchiveError("Tensor row access requires a regular local file")
    return _revision(metadata)


@contextmanager
def _open_regular(path):
    initial = path.stat()
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError(
            "Tensor row indexes and local sources require regular files"
        )
    flags = (
        os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    )
    descriptor = os.open(path, flags)
    try:
        file = os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise
    with file:
        revision = _local_revision(file)
        if revision != _revision(initial):
            raise IntegrityError(
                f"Tensor row input {path} changed while opening"
            )
        yield file, revision


def _check_revision(file, revision):
    if _local_revision(file) != revision:
        raise IntegrityError("Tensor row source changed after it was opened")


@contextmanager
def _row_source(path):
    with _open_regular(path) as (file, revision):
        if file.read(len(ENCRYPTED_MAGIC)) == ENCRYPTED_MAGIC:
            raise ArchiveError(
                "Tensor row indexes require an unencrypted archive"
            )
        file.seek(0)
        with ArchiveReader._from_stream(file, None) as archive:
            _check_revision(file, revision)
            yield archive, file, revision


def _archive_identity(archive):
    # Native index records cover every byte offset and the whole-tensor digests.
    index = encode_index(archive._entries.values(), archive._metadata)
    return hashlib.sha256(index).hexdigest()


def _page_bytes(value):
    size = _positive_integer(value, "Row index page size")
    if not _MIN_PAGE_BYTES <= size <= MAX_RANGE_BYTES:
        raise ValueError(
            f"Row index page size must be between {_MIN_PAGE_BYTES} and {MAX_RANGE_BYTES} bytes"
        )
    return size


def _page_count(info, page_bytes):
    return (info.nbytes + page_bytes - 1) // page_bytes


def _eligible(info):
    return info.codec == "raw" and bool(info.shape)


def _check_eligible(info):
    if not _eligible(info):
        raise ArchiveError(
            f"Tensor {info.name!r} needs raw storage and at least one dimension for row access"
        )


def _selected(archive, names):
    if names is None:
        names = (name for name in archive if _eligible(archive.info(name)))
    elif isinstance(names, str):
        names = (names,)
    selected = {}
    for name in names:
        check_name(name)
        if name in selected:
            raise ArchiveError(
                f"Duplicate tensor {name!r} in row index selection"
            )
        info = archive.info(name)
        _check_eligible(info)
        selected[name] = info
    if not selected:
        raise ArchiveError(
            "Row index requires at least one raw tensor with a row axis"
        )
    return selected


def build_row_index(
    source, destination, *, names=None, page_bytes=MAX_RANGE_BYTES
):
    """Write a raw-page verification sidecar and return its SHA-256 trust anchor."""
    size = _page_bytes(page_bytes)
    source, destination = Path(source), Path(destination)
    _separate_paths(source, destination)
    with _row_source(source) as (archive, file, revision):
        selected = _selected(archive, names)
        records = [
            (name, _page_count(info, size)) for name, info in selected.items()
        ]
        document = json.dumps(
            {
                "version": _VERSION,
                "page_bytes": size,
                "archive_index_sha256": _archive_identity(archive),
                "tensors": records,
            },
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")
        digest_bytes = sum(count for _, count in records) * _DIGEST_BYTES
        if _HEADER.size + len(document) + digest_bytes > MAX_INDEX_BYTES:
            raise ArchiveError("Tensor row index exceeds the 32 MiB size limit")

        prefix = _HEADER.pack(_MAGIC, len(document)) + document
        fingerprint = hashlib.sha256(prefix)
        with _AtomicFile(destination) as output:
            _write(output.file, prefix)
            for name, expected_pages in records:
                pages = 0
                for data in archive.iter_bytes(name, chunk_bytes=size):
                    digest = hashlib.sha256(data).digest()
                    _write(output.file, digest)
                    fingerprint.update(digest)
                    pages += 1
                if pages != expected_pages:
                    raise IntegrityError(
                        f"Incorrect page count while indexing tensor {name!r}"
                    )
            _check_revision(file, revision)
            output.commit()
    return fingerprint.hexdigest()


def _decode_index(path, expected_sha256):
    if (
        not isinstance(expected_sha256, str)
        or _SHA256.fullmatch(expected_sha256) is None
    ):
        raise ValueError("A trusted hexadecimal row index SHA-256 is required")
    with _open_regular(Path(path)) as (file, revision):
        if not _HEADER.size <= revision[2] <= MAX_INDEX_BYTES:
            raise ArchiveError(
                "Tensor row index is outside the supported size limit"
            )
        data = file.read(revision[2])
        _check_revision(file, revision)
        if len(data) != revision[2]:
            raise ArchiveError("Truncated tensor row index")
    if hashlib.sha256(data).hexdigest() != expected_sha256.lower():
        raise IntegrityError(
            "Tensor row index SHA-256 does not match the trusted anchor"
        )
    magic, length = _HEADER.unpack_from(data)
    start = _HEADER.size + length
    if magic != _MAGIC or not length or start > len(data):
        raise ArchiveError("Invalid tensor row index framing")
    try:
        manifest = json.loads(
            data[_HEADER.size : start], object_pairs_hook=_no_duplicate_fields
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ArchiveError("Invalid tensor row index manifest") from error
    if not isinstance(manifest, dict) or manifest.keys() != {
        "version",
        "page_bytes",
        "archive_index_sha256",
        "tensors",
    }:
        raise ArchiveError("Invalid tensor row index manifest fields")
    if type(manifest["version"]) is not int or manifest["version"] != _VERSION:
        raise ArchiveError("Unsupported tensor row index version")
    try:
        size = _page_bytes(manifest["page_bytes"])
    except (ValueError, TypeError) as error:
        raise ArchiveError("Invalid tensor row index page size") from error
    return data, start, manifest, size


def _bind_index(archive, data, start, manifest, page_bytes):
    if manifest["archive_index_sha256"] != _archive_identity(archive):
        raise IntegrityError(
            "Tensor row index does not match the archive index identity"
        )
    records = manifest["tensors"]
    if not isinstance(records, list) or not records:
        raise ArchiveError("Tensor row index has no tensor records")
    locations = {}
    for record in records:
        if not isinstance(record, list) or len(record) != 2:
            raise ArchiveError("Invalid tensor row index record")
        name, count = record
        check_name(name)
        if name in locations or name not in archive:
            raise ArchiveError(f"Invalid or duplicate indexed tensor {name!r}")
        info = archive.info(name)
        _check_eligible(info)
        if type(count) is not int or count != _page_count(info, page_bytes):
            raise ArchiveError(
                f"Invalid page count for indexed tensor {name!r}"
            )
        locations[name] = start
        start += count * _DIGEST_BYTES
        if start > len(data):
            raise ArchiveError(
                "Tensor row index page digest table is truncated"
            )
    if start != len(data):
        raise ArchiveError("Unexpected trailing bytes in tensor row index")
    return locations


def _row_index(value):
    if isinstance(value, bool):
        raise TypeError("Tensor row bounds must be integers")
    return operator.index(value)


class TensorRowReader:
    """Read verified first-axis ranges using a trusted index and borrowed archive."""

    def __init__(self, archive, index_path, *, expected_sha256):
        if not isinstance(archive, ArchiveReader):
            raise TypeError("Tensor row access requires an ArchiveReader")
        if archive._encrypted:
            raise ArchiveError(
                "Tensor row access requires an unencrypted archive"
            )
        data, start, manifest, size = _decode_index(index_path, expected_sha256)
        with archive._lock:
            file = archive._file
            if file.closed:
                raise ValueError("Archive reader is closed")
            if isinstance(file, (HTTPRangeFile, S3RangeFile)):
                self._revision = None
            else:
                try:
                    self._revision = _local_revision(file)
                except (AttributeError, OSError) as error:
                    raise ArchiveError(
                        "Tensor row access supports regular local files, HTTP(S), and S3"
                    ) from error
            self._locations = _bind_index(archive, data, start, manifest, size)
            if self._revision is not None:
                _check_revision(file, self._revision)
        self._archive = archive
        self._data = data
        self._page_bytes = size

    def _copy_rows(self, info, first, stop, destination):
        page_bytes = self._page_bytes
        table = self._locations[info.name]
        for page in range(first // page_bytes, (stop - 1) // page_bytes + 1):
            offset = page * page_bytes
            width = min(page_bytes, info.nbytes - offset)
            data = self._archive._read_at(info.offset + offset, width)
            index = table + page * _DIGEST_BYTES
            if (
                hashlib.sha256(data).digest()
                != self._data[index : index + _DIGEST_BYTES]
            ):
                raise IntegrityError(
                    f"Tensor {info.name!r} row page {page} SHA-256 verification failed"
                )
            left, right = max(first, offset), min(stop, offset + width)
            destination[left - first : right - first] = memoryview(data)[
                left - offset : right - offset
            ]

    def read_rows(self, name, start, stop):
        """Return a contiguous CPU tensor for the half-open range [start, stop)."""
        if name not in self._locations:
            raise KeyError(f"Tensor {name!r} is absent from the row index")
        archive = self._archive
        info = archive.info(name)
        first, last = _row_index(start), _row_index(stop)
        if not 0 <= first <= last <= info.shape[0]:
            raise ValueError(
                f"Tensor row bounds must be between 0 and {info.shape[0]} in order"
            )
        row_bytes = info.nbytes // info.shape[0] if info.shape[0] else 0
        byte_count = (last - first) * row_bytes
        if byte_count > archive._max_tensor_bytes:
            raise ArchiveError(
                f"Tensor {name!r} row selection exceeds the materialization limit"
            )
        shape = (last - first, *info.shape[1:])
        dtype = getattr(torch, info.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ArchiveError(
                f"This PyTorch build does not support dtype {info.dtype!r}"
            )
        with archive._lock:
            file = archive._file
            if file.closed:
                raise ValueError("Archive reader is closed")
            if archive._active_prefetch is not None:
                raise ArchiveError(
                    "Tensor row access cannot run inside an active full-tensor prefetch"
                )
            if self._revision is not None:
                _check_revision(file, self._revision)
            try:
                tensor = torch.empty(shape, dtype=dtype, device="cpu")
            except (RuntimeError, OverflowError) as error:
                raise ArchiveError(
                    f"Cannot allocate tensor rows {name!r} with shape {shape}"
                ) from error
            if byte_count:
                raw = tensor.reshape(-1).view(torch.uint8).numpy()
                with memoryview(raw) as target:
                    self._copy_rows(
                        info, first * row_bytes, last * row_bytes, target
                    )
                lane = DTYPES[info.dtype][1]
                if sys.byteorder != "little" and lane > 1:
                    raw.view(f"u{lane}").byteswap(inplace=True)
            if self._revision is not None:
                _check_revision(file, self._revision)
        return tensor
