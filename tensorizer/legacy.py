"""Read and migrate flat CoreWeave Tensorizer 2.x checkpoints."""

import hashlib
import os
import stat
import struct
import sys
import threading
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ._http import DEFAULT_HTTP_TIMEOUT, HTTPRangeFile
from ._legacy_encryption import (
    DEFAULT_MAX_SEQUENTIAL_BYTES,
    ChunkAuthentication,
    LegacySecretBox,
    password_bytes,
    read_authentication_table,
)
from ._s3 import S3RangeFile
from .archive import (
    CHUNK_BYTES,
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveWriter,
    _positive_integer,
    _separate_paths,
)
from .format import (
    DTYPES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    check_name,
    tensor_nbytes,
)

_FILE_PREFIX = struct.Struct("<5sI32sQ8sQQ")
_MAGIC = b"|TZR|"
_MAX_INDEX_BYTES = 1 << 20
_MAX_HEADER_BYTES = 1 << 17
_MAX_CACHED_HEADERS = 16
_VERSIONED_INDEX = 2
_ENCRYPTED = 1
_LEGACY_METADATA = "__tensorizer_legacy__"
_DTYPES_BY_STORAGE = {
    "b1": "bool",
    "u1": "uint8",
    "u2": "uint16",
    "u4": "uint32",
    "u8": "uint64",
    "i1": "int8",
    "i2": "int16",
    "i4": "int32",
    "i8": "int64",
    "f2": "float16",
    "f4": "float32",
    "f8": "float64",
    "c8": "complex64",
    "c16": "complex128",
}


@dataclass(frozen=True, slots=True)
class LegacyTensorInfo:
    """Tensor metadata whose legacy digest includes its record header."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int
    legacy_sha256: str
    metadata_only: bool = False

    @property
    def stored_nbytes(self):
        return 0 if self.metadata_only else self.nbytes

    @property
    def codec(self):
        return "raw"


@dataclass(frozen=True, slots=True)
class _Record:
    info: LegacyTensorInfo
    header_for_hash: bytes
    crc32: int | None
    big_endian: bool
    encryption: ChunkAuthentication | None


@dataclass(frozen=True, slots=True)
class _IndexEntry:
    name: str
    encoded_name: bytes
    kind: int
    dtype: str
    encoded_dtype: bytes
    shape: tuple[int, ...]
    width: int
    start: int
    offset: int
    nbytes: int
    big_endian: bool
    metadata_only: bool


class _Cursor:
    def __init__(self, data, label):
        self.data = data
        self.label = label
        self.position = 0

    def take(self, size):
        start = self.position
        end = start + size
        if end > len(self.data):
            raise ArchiveError(f"Truncated legacy {self.label}")
        self.position = end
        return self.data[start:end]

    def uint(self, size):
        return int.from_bytes(self.take(size), "little")

    def shape(self, width):
        rank = self.uint(1)
        if rank > 64:
            raise ArchiveError("Legacy tensor has more than 64 dimensions")
        return tuple(self.uint(width) for _ in range(rank))


def _read_exact(file, length, label):
    data = file.read(length)
    if len(data) != length:
        raise ArchiveError(f"Truncated legacy {label}")
    return data


def _state_name(encoded, kind):
    if encoded.startswith(b"\x1e"):
        raise ArchiveError("Structured legacy tensor paths cannot be imported")
    try:
        name = encoded.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ArchiveError("Legacy tensor name is not valid UTF-8") from error
    # write_module prefixes names in the root module with a single dot.
    return check_name(name.removeprefix(".") if kind in (0, 1) else name)


def _dtype(encoded, version):
    try:
        storage, separator, logical = encoded.decode("ascii").partition("\0")
    except UnicodeDecodeError as error:
        raise ArchiveError("Legacy tensor dtype is not valid ASCII") from error
    if separator:
        dtype = logical.removeprefix("torch.")
        if (
            version < 2
            or logical != f"torch.{dtype}"
            or dtype not in DTYPES
            or storage[1:] != f"V{DTYPES[dtype][0]}"
        ):
            raise ArchiveError("Unsupported opaque legacy tensor dtype")
    else:
        dtype = _DTYPES_BY_STORAGE.get(storage[1:])
        if dtype is None:
            raise ArchiveError("Unsupported legacy tensor dtype")
    order = storage[:1]
    if order not in ("<", ">", "|") or (order == "|" and DTYPES[dtype][0] != 1):
        raise ArchiveError("Unsupported legacy tensor byte order")
    return dtype, order == ">"


def _parse_header(
    raw_header,
    encoded_name,
    kind,
    encoded_dtype,
    shape,
    width,
    nbytes,
    *,
    encrypted,
    max_sequential_bytes,
):
    header = _Cursor(raw_header, "tensor header")
    declared_size = header.uint(8)
    header.take(2)  # Module ordinal only appears in the tensor header.
    actual_kind = header.uint(1)
    actual_name = header.take(header.uint(2))
    actual_dtype = header.take(header.uint(1))
    actual_shape = header.shape(width)
    if declared_size != len(raw_header) or (
        actual_name,
        actual_kind,
        actual_dtype,
        actual_shape,
    ) != (encoded_name, kind, encoded_dtype, shape):
        raise ArchiveError(
            "Legacy tensor header disagrees with its index entry"
        )

    hashes_size = header.uint(2)
    hashes_start = header.position
    hashes = _Cursor(header.take(hashes_size), "tensor hash section")
    crypt_start = header.position
    encryption = (
        read_authentication_table(
            header.take(header.uint(8)), nbytes, max_sequential_bytes
        )
        if encrypted
        else None
    )
    length_start = header.position
    stored_length = int.from_bytes(header.take(8), "little", signed=True)
    if header.position != len(raw_header) or stored_length != nbytes:
        raise ArchiveError(
            "Legacy tensor header has unsupported fields or length"
        )
    masked = bytearray(raw_header)
    digests = {}
    for _ in range(hashes.uint(1)):
        tag, length = hashes.uint(1), hashes.uint(1)
        if {0: 4, 1: 32}.get(tag) != length or tag in digests:
            raise ArchiveError(
                "Legacy tensor has an unsupported or repeated hash"
            )
        start = hashes_start + hashes.position
        digests[tag] = hashes.take(length)
        masked[start : start + length] = bytes(length)
    if hashes.position != hashes_size or 1 not in digests:
        raise ArchiveError(
            "Legacy tensor requires a complete SHA-256 hash record"
        )
    crc32 = int.from_bytes(digests[0], "little") if 0 in digests else None
    # Legacy hashes skip the complete encryption table, including its length.
    header_for_hash = bytes(masked[:crypt_start] + masked[length_start:])
    return header_for_hash, digests[1].hex(), crc32, encryption


def _read_directory(file, *, decryption_requested, preserve_metadata):
    size = file.seek(0, os.SEEK_END)
    file.seek(0)
    magic, version, flags_bytes, _, reserved, count, index_bytes = (
        _FILE_PREFIX.unpack(_read_exact(file, _FILE_PREFIX.size, "file header"))
    )
    if magic != _MAGIC:
        raise ArchiveError("Expected a CoreWeave Tensorizer 2.x checkpoint")
    if version not in (1, 2, 3, 4, 5):
        raise ArchiveError(
            f"Unsupported legacy Tensorizer format version {version}"
        )
    flags = int.from_bytes(flags_bytes, "little")
    index_flag = _VERSIONED_INDEX if version == 5 else 0
    encryption_flag = _ENCRYPTED if version >= 4 else 0
    if flags not in (index_flag, index_flag | encryption_flag) or any(reserved):
        raise ArchiveError("Unsupported legacy Tensorizer header flags")
    encrypted = version == 3 or bool(flags & _ENCRYPTED)
    if encrypted and not decryption_requested:
        raise ArchiveError(
            "Encrypted legacy Tensorizer checkpoints require a source key or password"
        )
    if decryption_requested and not encrypted:
        raise ArchiveError("Expected an encrypted legacy Tensorizer checkpoint")
    if (
        not 0 <= index_bytes <= _MAX_INDEX_BYTES
        or not _FILE_PREFIX.size + index_bytes + 8 <= size <= MAX_OFFSET
        or count > index_bytes // 30
    ):
        raise ArchiveError("Invalid legacy index length or tensor count")

    index = _Cursor(_read_exact(file, index_bytes, "index"), "index entry")
    entries = {}
    next_header = _FILE_PREFIX.size + index_bytes
    for _ in range(count):
        entry_version = index.uint(4) if version == 5 else 1
        if entry_version not in (1, 5):
            raise ArchiveError("Unsupported legacy index entry version")
        width = 8 if entry_version == 5 else 4
        encoded_name = index.take(index.uint(2))
        kind = index.uint(1)
        if kind not in (0, 1, 2):
            raise ArchiveError("Unsupported legacy tensor record kind")
        name = _state_name(encoded_name, kind)
        if name in entries:
            raise ArchiveError(f"Duplicate legacy tensor name {name!r}")
        encoded_dtype = index.take(index.uint(1))
        dtype, big_endian = _dtype(encoded_dtype, version)
        shape = index.shape(width)
        start, offset, nbytes = (index.uint(8) for _ in range(3))
        expected = tensor_nbytes(dtype, shape)
        metadata_only = nbytes == 0 and expected > 0
        if metadata_only and (version < 4 or not preserve_metadata):
            raise ArchiveError(
                f"Metadata-only legacy tensor {name!r} requires preserve_metadata and wire version 4 or 5"
            )
        if not metadata_only and nbytes != expected:
            raise ArchiveError(
                f"Legacy tensor {name!r} length disagrees with its shape"
            )
        header_bytes = offset - start
        if (
            start != next_header
            or not 0 < header_bytes <= _MAX_HEADER_BYTES
            or offset + nbytes > size - 8
        ):
            raise ArchiveError(
                f"Legacy tensor {name!r} has an invalid byte range"
            )
        entries[name] = _IndexEntry(
            name,
            encoded_name,
            kind,
            dtype,
            encoded_dtype,
            shape,
            width,
            start,
            offset,
            expected,
            big_endian,
            metadata_only,
        )
        next_header = offset + nbytes

    if index.data[index.position :].strip(b"\0"):
        raise ArchiveError(
            "Legacy index contains nonzero data after its declared records"
        )
    file.seek(next_header)
    if next_header + 8 != size or _read_exact(file, 8, "terminator") != bytes(
        8
    ):
        raise ArchiveError(
            "Legacy tensor data does not end at the file terminator"
        )
    return version, entries, encrypted


def _read_record(file, entry, encrypted, max_sequential_bytes):
    file.seek(entry.start)
    masked, digest, crc32, authentication = _parse_header(
        _read_exact(file, entry.offset - entry.start, "tensor header"),
        entry.encoded_name,
        entry.kind,
        entry.encoded_dtype,
        entry.shape,
        entry.width,
        0 if entry.metadata_only else entry.nbytes,
        encrypted=encrypted,
        max_sequential_bytes=max_sequential_bytes,
    )
    info = LegacyTensorInfo(
        entry.name,
        entry.dtype,
        entry.shape,
        entry.offset,
        entry.nbytes,
        digest,
        entry.metadata_only,
    )
    return _Record(info, masked, crc32, entry.big_endian, authentication)


def _open_legacy_file(path):
    flags = (
        os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    )
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ArchiveError("Legacy checkpoints require regular local files")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def _legacy_revision(file):
    metadata = os.fstat(file.fileno())
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


class LegacyArchiveReader(Mapping):
    """Read verified flat tensor state from local or snapshot-pinned archives."""

    def __init__(
        self,
        path,
        *,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_sequential_bytes=DEFAULT_MAX_SEQUENTIAL_BYTES,
        encryption_key=None,
        password=None,
        preserve_metadata=False,
        lazy_headers=False,
        http=False,
        s3=False,
        timeout=DEFAULT_HTTP_TIMEOUT,
        s3_client=None,
    ):
        if http and s3:
            raise ValueError("Choose one legacy archive transport: HTTP or S3")
        if s3_client is not None and not s3:
            raise ValueError("An S3 client requires S3 archive transport")
        if encryption_key is not None and password is not None:
            raise ValueError("Choose a legacy source key or password")
        password = password_bytes(password)
        decryption_requested = (
            encryption_key is not None or password is not None
        )
        if lazy_headers and decryption_requested:
            raise ValueError(
                "Lazy legacy headers require a plaintext checkpoint"
            )
        self._lazy_headers = lazy_headers
        self._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        self._max_sequential_bytes = _positive_integer(
            max_sequential_bytes, "Sequential authentication byte limit"
        )
        self._lock = threading.Lock()
        self._decryptor = None
        self._local_revision = None
        self._resources = ExitStack()
        try:
            if s3:
                origin = self._resources.enter_context(
                    closing(
                        S3RangeFile(path, timeout=timeout, client=s3_client)
                    )
                )
                self._file = self._resources.enter_context(
                    closing(origin.fork())
                )
            elif http:
                self._file = self._resources.enter_context(
                    closing(HTTPRangeFile(path, timeout=timeout))
                )
            else:
                self._file = self._resources.enter_context(
                    _open_legacy_file(path)
                )
                self._local_revision = _legacy_revision(self._file)
            self.format_version, self._entries, self._encrypted = (
                _read_directory(
                    self._file,
                    decryption_requested=decryption_requested,
                    preserve_metadata=preserve_metadata,
                )
            )
            self._records = OrderedDict()
            if not lazy_headers:
                for name in self:
                    self._record(name)
            if decryption_requested:
                self._unlock(encryption_key, password)
            self._check_revision()
        except BaseException:
            self.close()
            raise

    def _check_revision(self):
        if (
            self._local_revision is not None
            and _legacy_revision(self._file) != self._local_revision
        ):
            raise IntegrityError(
                "Local legacy archive changed since it was opened"
            )

    def _unlock(self, key, password):
        protected = (
            record
            for record in self._records.values()
            if record.encryption is not None
        )
        first = next(protected, None)
        if first is None:
            raise IntegrityError(
                "Legacy encrypted checkpoint has no authenticatable tensor payload"
            )
        parameters = first.encryption.password_parameters
        if any(
            record.encryption.password_parameters != parameters
            for record in protected
        ):
            raise ArchiveError("Conflicting legacy key derivation records")
        self._decryptor = LegacySecretBox(
            key, password=password, parameters=parameters
        )
        self._read_block(
            first, 0, 0, min(first.encryption.block_bytes, first.info.nbytes)
        )

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __contains__(self, name):
        return name in self._entries

    def __getitem__(self, name):
        return self.read(name)

    def _record(self, name):
        with self._lock:
            record = self._records.get(name)
            if record is None:
                if self._file.closed:
                    raise ValueError("Legacy archive reader is closed")
                if self._lazy_headers:
                    self._check_revision()
                record = _read_record(
                    self._file,
                    self._entries[name],
                    self._encrypted,
                    self._max_sequential_bytes,
                )
                if self._lazy_headers:
                    self._check_revision()
                self._records[name] = record
                if (
                    self._lazy_headers
                    and len(self._records) > _MAX_CACHED_HEADERS
                ):
                    self._records.popitem(last=False)
            elif self._lazy_headers:
                self._records.move_to_end(name)
            return record

    def info(self, name):
        """Validate the tensor's record header and return its descriptor."""
        return self._record(name).info

    @property
    def state_metadata(self):
        """Legacy files have no PyTorch state-dictionary metadata."""
        return None

    def _read_block(self, record, index, start, width):
        with self._lock:
            self._file.seek(record.info.offset + start)
            data = _read_exact(self._file, width, "tensor payload")
            decryptor = self._decryptor
        if record.encryption is not None:
            data = decryptor.decrypt(
                record.encryption, index, data, record.info.name
            )
        return data

    @staticmethod
    def _check_hashes(record, sha256, crc32):
        if sha256 != record.info.legacy_sha256 or crc32 != record.crc32:
            raise IntegrityError(
                f"Legacy tensor {record.info.name!r} failed hash verification"
            )

    def _verify_metadata_only(self, record):
        with self._lock:
            if self._file.closed:
                raise ValueError("Legacy archive reader is closed")
        header = record.header_for_hash
        crc32 = zlib.crc32(header) if record.crc32 is not None else None
        self._check_hashes(record, hashlib.sha256(header).hexdigest(), crc32)

    def iter_bytes(self, name, *, chunk_bytes=CHUNK_BYTES):
        """Yield canonical little-endian bytes and verify on iterator exhaustion."""
        size = min(CHUNK_BYTES, _positive_integer(chunk_bytes, "Chunk size"))
        record = self._record(name)
        info = record.info
        with self._lock:
            if self._file.closed:
                raise ValueError("Legacy archive reader is closed")
        if info.metadata_only:
            raise ArchiveError(
                f"Metadata-only legacy tensor {name!r} has no payload"
            )
        digest = hashlib.sha256(record.header_for_hash)
        crc32 = (
            zlib.crc32(record.header_for_hash)
            if record.crc32 is not None
            else None
        )
        lane = DTYPES[info.dtype][1]
        swap = record.big_endian and lane > 1
        stride = max(lane, size - size % lane) if swap else size
        if record.encryption is not None:
            stride = record.encryption.block_bytes
        for index, start in enumerate(range(0, info.nbytes, stride)):
            data = self._read_block(
                record, index, start, min(stride, info.nbytes - start)
            )
            digest.update(data)
            if crc32 is not None:
                crc32 = zlib.crc32(data, crc32)
            if swap:
                data = (
                    np.frombuffer(data, dtype=f"u{lane}").byteswap().tobytes()
                )
            for position in range(0, len(data), size):
                yield data[position : position + size]
        self._check_hashes(record, digest.hexdigest(), crc32)

    def read(self, name):
        """Read a verified CPU tensor or preserve a metadata-only descriptor."""
        info = self.info(name)
        if not info.metadata_only and info.nbytes > self._max_tensor_bytes:
            raise ArchiveError(
                f"Legacy tensor {name!r} exceeds the materialization limit"
            )
        dtype = getattr(torch, info.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ArchiveError(
                f"This PyTorch build does not support dtype {info.dtype!r}"
            )
        if info.metadata_only:
            self._verify_metadata_only(self._record(name))
        try:
            tensor = torch.empty(
                info.shape,
                dtype=dtype,
                device="meta" if info.metadata_only else "cpu",
            )
        except (RuntimeError, OverflowError) as error:
            raise ArchiveError(
                f"Cannot allocate legacy tensor {name!r}"
            ) from error
        if info.metadata_only:
            return tensor
        raw = tensor.reshape(-1).view(torch.uint8).numpy()
        with memoryview(raw) as target:
            offset = 0
            for data in self.iter_bytes(name):
                target[offset : offset + len(data)] = data
                offset += len(data)
        lane = DTYPES[info.dtype][1]
        if sys.byteorder != "little" and lane > 1:
            raw.view(f"u{lane}").byteswap(inplace=True)
        return tensor

    def verify(self, names=None):
        """Verify selected payloads or metadata-only record headers."""
        if isinstance(names, str):
            names = (names,)
        for name in self if names is None else names:
            record = self._record(name)
            if record.info.metadata_only:
                self._verify_metadata_only(record)
                continue
            for _ in self.iter_bytes(name):
                pass

    def load_state_dict(self, names=None):
        """Read selected tensors as a standard, flat state dictionary."""
        if isinstance(names, str):
            names = (names,)
        selected = self if names is None else names
        return OrderedDict((name, self[name]) for name in selected)

    def close(self):
        with self._lock:
            try:
                self._resources.close()
            finally:
                self._decryptor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def migrate_legacy_archive(
    source,
    destination,
    *,
    names=None,
    compression="raw",
    encryption_key=None,
    source_encryption_key=None,
    source_password=None,
    plaintext_output=False,
    preserve_metadata=False,
    max_sequential_bytes=DEFAULT_MAX_SEQUENTIAL_BYTES,
    lazy_headers=False,
    http=False,
    s3=False,
    timeout=DEFAULT_HTTP_TIMEOUT,
    s3_client=None,
):
    """Verify and stream selected legacy tensors into a native archive."""
    if plaintext_output:
        if encryption_key is not None:
            raise ValueError(
                "Plaintext output cannot also have an encryption key"
            )
    elif encryption_key is None:
        if source_password is not None:
            raise ValueError(
                "Password migration requires a destination key or explicit plaintext output"
            )
        encryption_key = source_encryption_key
    destination = Path(destination)
    if not http and not s3:
        _separate_paths(Path(source), destination)
    if isinstance(names, str):
        names = (names,)
    with ExitStack() as publication:
        with LegacyArchiveReader(
            source,
            encryption_key=source_encryption_key,
            password=source_password,
            preserve_metadata=preserve_metadata,
            max_sequential_bytes=max_sequential_bytes,
            lazy_headers=lazy_headers,
            http=http,
            s3=s3,
            timeout=timeout,
            s3_client=s3_client,
        ) as reader:
            selected = tuple(reader if names is None else names)
            if len(set(selected)) != len(selected):
                raise ArchiveError("Duplicate tensor names in legacy selection")
            entries = [reader._entries[name] for name in selected]
            descriptors = []
            for entry in entries:
                if not entry.metadata_only:
                    continue
                record = reader._record(entry.name)
                reader._verify_metadata_only(record)
                info = record.info
                descriptors.append(
                    {
                        "name": info.name,
                        "dtype": info.dtype,
                        "shape": list(info.shape),
                        "nbytes": info.nbytes,
                        "legacy_sha256": info.legacy_sha256,
                    }
                )
            metadata = None
            if descriptors:
                metadata = {
                    _LEGACY_METADATA: {
                        "wire_version": reader.format_version,
                        "metadata_only": descriptors,
                    }
                }
            writer = publication.enter_context(
                ArchiveWriter(
                    destination,
                    compression=compression,
                    state_metadata=metadata,
                    encryption_key=encryption_key,
                )
            )
            for entry in entries:
                if entry.metadata_only:
                    continue
                writer._check_entry(entry.name)
                writer._append(
                    entry.name,
                    entry.dtype,
                    entry.shape,
                    entry.nbytes,
                    reader.iter_bytes(entry.name),
                )
            reader._check_revision()
