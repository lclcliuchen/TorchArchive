"""Authenticate selected first-axis rows without downloading a whole tensor."""

import hashlib
import json
import operator
import os
import re
import stat
import struct
import sys
from contextlib import ExitStack, closing, contextmanager, nullcontext
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from ._http import HTTPRangeFile
from ._mapped_numpy import _array_view, _mapping_budget, _open_mapping
from ._prefetch import coalesce_ranges, sequential_ranges
from ._ranges import MAX_RANGE_BYTES, RangeFile
from ._s3 import S3RangeFile
from .archive import (
    ArchiveReader,
    _AtomicFile,
    _encrypted_archive,
    _numpy_destination,
    _numpy_format,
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
_ENCRYPTED_VERSION = 2
_MIN_PAGE_BYTES = 4 << 10
_DIGEST_BYTES = hashlib.sha256().digest_size
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


class _DigestWriter:
    def __init__(self, file):
        self._file = file
        self.digest = hashlib.sha256()

    @property
    def closed(self):
        return self._file.closed

    def write(self, data):
        count = self._file.write(data)
        self.digest.update(memoryview(data)[:count])
        return count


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
def _row_source(path, encryption_key):
    with _open_regular(path) as (file, revision):
        encrypted = file.read(len(ENCRYPTED_MAGIC)) == ENCRYPTED_MAGIC
        if encrypted != (encryption_key is not None):
            raise ArchiveError(
                "Tensor row source encryption requires the matching key option"
            )
        file.seek(0)
        with ArchiveReader._from_stream(file, encryption_key) as archive:
            _check_revision(file, revision)
            yield archive, file, revision


def _archive_identity(archive):
    cached = archive.__dict__.get("_canonical_index_sha256")
    if cached is not None:
        return cached
    # Native index records cover every byte offset and the whole-tensor digests.
    index = encode_index(archive._entries.values(), archive._metadata)
    identity = hashlib.sha256(index).hexdigest()
    archive.__dict__["_canonical_index_sha256"] = identity
    return identity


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
    source,
    destination,
    *,
    names=None,
    page_bytes=MAX_RANGE_BYTES,
    encryption_key=None,
):
    """Write a raw-page verification sidecar and return its SHA-256 trust anchor."""
    size = _page_bytes(page_bytes)
    source, destination = Path(source), Path(destination)
    _separate_paths(source, destination)
    with _row_source(source, encryption_key) as (archive, file, revision):
        selected = _selected(archive, names)
        records = [
            (name, _page_count(info, size)) for name, info in selected.items()
        ]
        manifest = {
            "version": _VERSION,
            "page_bytes": size,
            "archive_index_sha256": _archive_identity(archive),
            "tensors": records,
        }
        if encryption_key is not None:
            manifest["version"] = _ENCRYPTED_VERSION
            manifest["archive_framing_sha256"] = archive._file._framing_sha256
        document = json.dumps(
            manifest,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")
        digest_bytes = sum(count for _, count in records) * _DIGEST_BYTES
        if _HEADER.size + len(document) + digest_bytes > MAX_INDEX_BYTES:
            raise ArchiveError("Tensor row index exceeds the 32 MiB size limit")

        prefix = _HEADER.pack(_MAGIC, len(document)) + document
        with _AtomicFile(destination) as output:
            sink = _DigestWriter(output.file)
            writer = sink
            if encryption_key is not None:
                writer = _encrypted_archive().EncryptedWriter(
                    sink, encryption_key
                )
            _write(writer, prefix)
            for name, expected_pages in records:
                pages = 0
                for data in archive.iter_bytes(name, chunk_bytes=size):
                    digest = hashlib.sha256(data).digest()
                    _write(writer, digest)
                    pages += 1
                if pages != expected_pages:
                    raise IntegrityError(
                        f"Incorrect page count while indexing tensor {name!r}"
                    )
            if encryption_key is not None:
                writer.finish()
            _check_revision(file, revision)
            output.commit()
    return sink.digest.hexdigest()


def _read_index_bytes(file, revision, expected_sha256, encryption_key):
    physical_size = revision[2]
    encrypted = file.read(len(ENCRYPTED_MAGIC)) == ENCRYPTED_MAGIC
    if encrypted != (encryption_key is not None):
        raise ArchiveError(
            "Tensor row index encryption does not match the archive"
        )
    file.seek(0)
    if not encrypted:
        if not _HEADER.size <= physical_size <= MAX_INDEX_BYTES:
            raise ArchiveError(
                "Tensor row index is outside the supported size limit"
            )
        data = file.read(physical_size)
        _check_revision(file, revision)
        if len(data) != physical_size:
            raise ArchiveError("Truncated tensor row index")
        fingerprint = hashlib.sha256(data)
    else:
        encrypted_archive = _encrypted_archive()
        if not (
            encrypted_archive._physical_size(_HEADER.size)
            <= physical_size
            <= encrypted_archive._physical_size(MAX_INDEX_BYTES)
        ):
            raise ArchiveError(
                "Encrypted tensor row index is outside the supported size limit"
            )
        fingerprint = hashlib.sha256()
        for offset in range(0, physical_size, MAX_RANGE_BYTES):
            width = min(MAX_RANGE_BYTES, physical_size - offset)
            chunk = file.read(width)
            if len(chunk) != width:
                raise ArchiveError("Truncated encrypted tensor row index")
            fingerprint.update(chunk)
    if fingerprint.hexdigest() != expected_sha256.lower():
        raise IntegrityError(
            "Tensor row index SHA-256 does not match the trusted anchor"
        )
    if not encrypted:
        return data

    _check_revision(file, revision)
    with closing(
        encrypted_archive.EncryptedReader(file, encryption_key)
    ) as reader:
        size = reader.seek(0, os.SEEK_END)
        if not _HEADER.size <= size <= MAX_INDEX_BYTES:
            raise ArchiveError(
                "Decrypted tensor row index is outside the supported size limit"
            )
        reader.seek(0)
        data = bytearray()
        while chunk := reader.read(MAX_RANGE_BYTES):
            data.extend(chunk)
        _check_revision(file, revision)
        if len(data) != size:
            raise IntegrityError("Truncated decrypted tensor row index")
        return data


def _decode_index(path, expected_sha256, encryption_key):
    if (
        not isinstance(expected_sha256, str)
        or _SHA256.fullmatch(expected_sha256) is None
    ):
        raise ValueError("A trusted hexadecimal row index SHA-256 is required")
    with _open_regular(Path(path)) as (file, revision):
        data = _read_index_bytes(
            file, revision, expected_sha256, encryption_key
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
    fields = {
        "version",
        "page_bytes",
        "archive_index_sha256",
        "tensors",
    }
    version = _VERSION
    if encryption_key is not None:
        fields.add("archive_framing_sha256")
        version = _ENCRYPTED_VERSION
    if not isinstance(manifest, dict) or manifest.keys() != fields:
        raise ArchiveError("Invalid tensor row index manifest fields")
    if type(manifest["version"]) is not int or manifest["version"] != version:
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
    if (
        archive._encrypted
        and manifest["archive_framing_sha256"] != archive._file._framing_sha256
    ):
        raise IntegrityError(
            "Tensor row index does not match the encrypted archive framing identity"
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


def _gather_indices(indices, count, limit, *, materialize):
    def checked():
        for raw in indices:
            if isinstance(raw, np.bool_) or (
                isinstance(raw, torch.Tensor) and raw.dtype == torch.bool
            ):
                raise TypeError("Tensor row indices must be integers")
            index = _row_index(raw)
            if not 0 <= index < limit:
                raise ValueError(
                    f"Tensor row index {index} is outside the {limit} available rows"
                )
            yield index

    values = checked()
    if not materialize:
        if (
            sum(1 for _ in islice(values, count)) != count
            or next(values, None) is not None
        ):
            raise ValueError("Tensor row selection length changed")
        return None
    result = np.fromiter(values, dtype=np.int64, count=count)
    if next(values, None) is not None:
        raise ValueError("Tensor row selection length changed")
    return result


def _page_byte_ranges(pages, page_bytes, offset, nbytes):
    for page in pages:
        start = page * page_bytes
        yield offset + start, offset + min(start + page_bytes, nbytes)


def _sparse_byte_ranges(indices, order, row_bytes, page_bytes, offset, nbytes):
    next_page = 0
    for position in order:
        row = int(indices[position])
        start, stop = row * row_bytes, (row + 1) * row_bytes
        stop_page = (stop - 1) // page_bytes + 1
        for page in range(max(next_page, start // page_bytes), stop_page):
            first = page * page_bytes
            yield offset + first, offset + min(first + page_bytes, nbytes)
        next_page = stop_page


def _copy_sparse_rows(
    row_bytes, indices, page_bytes, read_page, destination, *, order=None
):
    if order is None:
        order = indices.argsort()
    first = 0
    loaded_page = -1
    while first < len(order):
        index = int(indices[order[first]])
        last = first + 1
        while last < len(order) and indices[order[last]] == index:
            last += 1
        start, stop = index * row_bytes, (index + 1) * row_bytes
        for page in range(start // page_bytes, (stop - 1) // page_bytes + 1):
            offset = page * page_bytes
            if page != loaded_page:
                data = read_page(page)
                loaded_page = page
            left, right = max(start, offset), min(stop, offset + len(data))
            part = data[left - offset : right - offset]
            for output_row in order[first:last]:
                begin = int(output_row) * row_bytes + left - start
                destination[begin : begin + len(part)] = part
        first = last


class TensorRowReader:
    """Read verified first-axis ranges using a trusted index and borrowed archive."""

    def __init__(
        self, archive, index_path, *, expected_sha256, encryption_key=None
    ):
        if not isinstance(archive, ArchiveReader):
            raise TypeError("Tensor row access requires an ArchiveReader")
        with archive._lock:
            file = archive._file
            if file.closed:
                raise ValueError("Archive reader is closed")
            if archive._encrypted != (encryption_key is not None):
                raise ArchiveError(
                    "Tensor row access requires the archive's matching key option"
                )
            if archive._encrypted:
                if not file._matches_key(encryption_key):
                    raise IntegrityError(
                        "Tensor row index key does not match the opened archive key"
                    )
                file = file._file
            if isinstance(file, (HTTPRangeFile, S3RangeFile)):
                self._revision = None
            else:
                try:
                    self._revision = _local_revision(file)
                except (AttributeError, OSError) as error:
                    raise ArchiveError(
                        "Tensor row access supports regular local files, HTTP(S), and S3"
                    ) from error
            cache_key = None
            cached = None
            if (
                encryption_key is None
                and isinstance(expected_sha256, str)
                and _SHA256.fullmatch(expected_sha256) is not None
            ):
                path = Path(index_path)
                try:
                    index_revision = _revision(path.stat())
                except OSError:
                    index_revision = None
                if index_revision is not None:
                    cache_key = (
                        str(path),
                        index_revision,
                        expected_sha256.lower(),
                    )
                    cache = archive.__dict__.setdefault("_row_index_cache", {})
                    cached = cache.get(cache_key)
            if cached is None:
                data, start, manifest, size = _decode_index(
                    index_path, expected_sha256, encryption_key
                )
                locations = _bind_index(archive, data, start, manifest, size)
                if cache_key is not None:
                    try:
                        current = _revision(Path(index_path).stat())
                    except OSError:
                        current = None
                    if current == index_revision:
                        cache = archive.__dict__.setdefault("_row_index_cache", {})
                        if len(cache) >= 4:
                            del cache[next(iter(cache))]
                        cache[cache_key] = (data, start, manifest, size, locations)
            else:
                data, start, manifest, size, locations = cached
            self._locations = locations
            if self._revision is not None:
                _check_revision(file, self._revision)
        self._archive = archive
        self._source = file
        self._data = data
        self._page_bytes = size

    def _read_page(self, info, page, *, read_at=None):
        offset = page * self._page_bytes
        width = min(self._page_bytes, info.nbytes - offset)
        if read_at is None:
            read_at = self._archive._read_at
        data = read_at(info.offset + offset, width)
        self._verify_page(info, page, data)
        return memoryview(data)

    def _verify_page(self, info, page, data):
        index = self._locations[info.name] + page * _DIGEST_BYTES
        if (
            hashlib.sha256(data).digest()
            != self._data[index : index + _DIGEST_BYTES]
        ):
            raise IntegrityError(
                f"Tensor {info.name!r} row page {page} SHA-256 verification failed"
            )

    def _page_window(self, ranges):
        if not isinstance(self._source, RangeFile):
            return nullcontext(None)
        if self._archive._encrypted:
            return self._archive._file._read_range_windows(ranges)
        return sequential_ranges(coalesce_ranges(ranges), self._source)

    def _copy_rows(self, info, first, stop, destination):
        page_bytes = self._page_bytes
        pages = range(first // page_bytes, (stop - 1) // page_bytes + 1)
        ranges = _page_byte_ranges(pages, page_bytes, info.offset, info.nbytes)
        with self._page_window(ranges) as read_at:
            for page in pages:
                offset = page * page_bytes
                data = self._read_page(info, page, read_at=read_at)
                left, right = max(first, offset), min(stop, offset + len(data))
                destination[left - first : right - first] = data[
                    left - offset : right - offset
                ]

    def _row_info(self, name):
        if name not in self._locations:
            raise KeyError(f"Tensor {name!r} is absent from the row index")
        return self._archive.info(name)

    def _check_row_bytes(self, info, byte_count):
        if byte_count > self._archive._max_tensor_bytes:
            raise ArchiveError(
                f"Tensor {info.name!r} row selection exceeds the materialization limit"
            )

    @staticmethod
    def _row_range(info, start, stop):
        first, last = _row_index(start), _row_index(stop)
        if not 0 <= first <= last <= info.shape[0]:
            raise ValueError(
                f"Tensor row bounds must be between 0 and {info.shape[0]} in order"
            )
        width = info.nbytes // info.shape[0] if info.shape[0] else 0
        return first, last, width

    def read_rows(self, name, start, stop):
        """Return a contiguous CPU tensor for the half-open range [start, stop)."""
        info = self._row_info(name)
        first, last, row_bytes = self._row_range(info, start, stop)
        byte_count = (last - first) * row_bytes
        self._check_row_bytes(info, byte_count)
        return self._materialize_rows(
            info,
            last - first,
            byte_count,
            partial(self._copy_rows, info, first * row_bytes, last * row_bytes),
        )

    def read_numpy_rows_into(
        self, name, start, stop, destination, *, allow_opaque=False
    ):
        """Verify contiguous rows into a caller-owned writable NumPy array.

        The destination must be C-contiguous and independent of the archive.
        Discard or refill it if reading fails after verification has started.
        """
        info = self._row_info(name)
        first, last, row_bytes = self._row_range(info, start, stop)
        raw, swap_lane = _numpy_destination(
            info,
            destination,
            allow_opaque=allow_opaque,
            shape=(last - first, *info.shape[1:]),
        )
        self._fill_numpy_rows(
            raw,
            swap_lane,
            partial(self._copy_rows, info, first * row_bytes, last * row_bytes),
        )
        return destination

    def _fill_numpy_rows(self, raw, swap_lane, copy_rows):
        with self._payload_access():
            if raw.nbytes:
                with memoryview(raw) as output:
                    copy_rows(output)
                if swap_lane > 1:
                    raw.view(f"u{swap_lane}").byteswap(inplace=True)

    def map_numpy_rows(
        self, name, start, stop, *, allow_opaque=False, max_mapping_bytes=None
    ):
        """Map local raw rows after checking each intersecting trusted page.

        Keep the backing archive unchanged while mapping or using the
        returned read-only view. The view retains its mapping independently
        of the borrowed reader.
        """
        if not isinstance(allow_opaque, bool):
            raise TypeError("allow_opaque must be a boolean")
        budget = _mapping_budget(max_mapping_bytes)
        archive = self._archive
        with archive._lock, ExitStack() as resources:
            if archive._file.closed:
                raise ValueError("Archive reader is closed")
            if archive._encrypted or self._revision is None:
                raise ArchiveError(
                    "NumPy row mapping requires a local unencrypted archive"
                )
            info = self._row_info(name)
            dtype, _ = _numpy_format(info, allow_opaque=allow_opaque)
            dtype = dtype.newbyteorder("<")
            first, last, row_bytes = self._row_range(info, start, stop)
            shape = (last - first, *info.shape[1:])
            _check_revision(self._source, self._revision)
            if first == last or not row_bytes:
                return _array_view(None, dtype, shape)
            first_page = first * row_bytes // self._page_bytes
            last_page = (last * row_bytes - 1) // self._page_bytes
            aligned_start = info.offset + first_page * self._page_bytes
            aligned_end = info.offset + min(
                info.nbytes, (last_page + 1) * self._page_bytes
            )
            mapping, base = _open_mapping(
                self._source.fileno(), aligned_start, aligned_end, budget
            )
            resources.callback(mapping.close)
            with memoryview(mapping) as view:
                for page in range(first_page, last_page + 1):
                    position = info.offset + page * self._page_bytes
                    end = min(position + self._page_bytes, aligned_end)
                    with view[position - base : end - base] as data:
                        self._verify_page(info, page, data)
            _check_revision(self._source, self._revision)
            result = _array_view(
                mapping, dtype, shape, info.offset + first * row_bytes - base
            )
            resources.pop_all()
            return result

    def gather_rows(self, name, indices):
        """Return rows in input order, verifying each contributing page once."""
        info = self._row_info(name)
        count = len(indices)
        row_bytes = info.nbytes // info.shape[0] if info.shape[0] else 0
        byte_count = count * row_bytes
        self._check_row_bytes(info, byte_count)
        selected = _gather_indices(
            indices, count, info.shape[0], materialize=bool(byte_count)
        )
        return self._materialize_rows(
            info,
            count,
            byte_count,
            partial(self._copy_gather, info, row_bytes, selected),
        )

    def gather_numpy_rows_into(
        self, name, indices, destination, *, allow_opaque=False
    ):
        """Verify sparse rows into a writable NumPy array in request order.

        The destination must be C-contiguous and independent of the archive.
        Discard or refill it if a page check or transfer fails.
        """
        info = self._row_info(name)
        count = len(indices)
        raw, swap_lane = _numpy_destination(
            info,
            destination,
            allow_opaque=allow_opaque,
            shape=(count, *info.shape[1:]),
        )
        row_bytes = info.nbytes // info.shape[0] if info.shape[0] else 0
        selected = _gather_indices(
            indices, count, info.shape[0], materialize=bool(raw.nbytes)
        )
        self._fill_numpy_rows(
            raw,
            swap_lane,
            partial(self._copy_gather, info, row_bytes, selected),
        )
        return destination

    def _copy_gather(self, info, row_bytes, indices, target):
        order = indices.argsort()
        ranges = _sparse_byte_ranges(
            indices,
            order,
            row_bytes,
            self._page_bytes,
            info.offset,
            info.nbytes,
        )
        with self._page_window(ranges) as read_at:
            _copy_sparse_rows(
                row_bytes,
                indices,
                self._page_bytes,
                partial(self._read_page, info, read_at=read_at),
                target,
                order=order,
            )

    @contextmanager
    def _payload_access(self):
        archive = self._archive
        with archive._lock:
            file = archive._file
            if file.closed:
                raise ValueError("Archive reader is closed")
            if archive._active_payload_read is not None:
                raise ArchiveError(
                    "Tensor row access cannot run inside an active full-tensor prefetch"
                )
            if self._revision is not None:
                _check_revision(self._source, self._revision)
            yield
            if self._revision is not None:
                _check_revision(self._source, self._revision)

    def _materialize_rows(self, info, count, byte_count, copy_rows):
        shape = (count, *info.shape[1:])
        dtype = getattr(torch, info.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ArchiveError(
                f"This PyTorch build does not support dtype {info.dtype!r}"
            )
        with self._payload_access():
            try:
                tensor = torch.empty(shape, dtype=dtype, device="cpu")
            except (RuntimeError, OverflowError) as error:
                raise ArchiveError(
                    f"Cannot allocate tensor rows {info.name!r} with shape {shape}"
                ) from error
            if byte_count:
                raw = tensor.reshape(-1).view(torch.uint8).numpy()
                with memoryview(raw) as target:
                    copy_rows(target)
                lane = DTYPES[info.dtype][1]
                if sys.byteorder != "little" and lane > 1:
                    raw.view(f"u{lane}").byteswap(inplace=True)
        return tensor
