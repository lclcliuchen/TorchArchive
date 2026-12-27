"""The bounded, versioned index and framing for TorchArchive v2 archives."""

import hashlib
import json
import math
import re
import struct
import threading
from dataclasses import dataclass

MAGIC = b"TZAR2\r\n\x1a"
ENCRYPTED_MAGIC = b"TZE1\r\n\x1a\n"
KEY_BYTES = 32
INDEX_MAGIC = b"TZIDX2\r\n"
HEADER = struct.Struct("<8sI")
FOOTER = struct.Struct("<8sQQ32s")
MAX_INDEX_BYTES = 32 << 20
MAX_OFFSET = (1 << 63) - 1
CODECS = ("raw", "zlib")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TENSOR_FIELDS = (
    "name",
    "dtype",
    "shape",
    "offset",
    "stored_nbytes",
    "nbytes",
    "codec",
    "sha256",
)
_ARCHIVE_INDEX_FIELDS = frozenset({"entries", "state_metadata"})
_INDEX_RECORD_FIELDS = frozenset(_TENSOR_FIELDS)
_DECODED_INDEX_CACHE = {}
_DECODED_INDEX_CACHE_LIMIT = 4
_DECODED_INDEX_CACHE_LOCK = threading.Lock()

# (bytes per element, bytes per independently byte-ordered lane)
DTYPES = {
    "bool": (1, 1),
    "uint8": (1, 1),
    "int8": (1, 1),
    "uint16": (2, 2),
    "int16": (2, 2),
    "uint32": (4, 4),
    "int32": (4, 4),
    "uint64": (8, 8),
    "int64": (8, 8),
    "float16": (2, 2),
    "bfloat16": (2, 2),
    "float32": (4, 4),
    "float64": (8, 8),
    "complex32": (4, 2),
    "complex64": (8, 4),
    "complex128": (16, 8),
    "float8_e4m3fn": (1, 1),
    "float8_e5m2": (1, 1),
    "float8_e4m3fnuz": (1, 1),
    "float8_e5m2fnuz": (1, 1),
}


class ArchiveError(ValueError):
    """An unsupported, truncated, or inconsistent archive."""


class IntegrityError(ArchiveError):
    """An archive or tensor failed authentication or digest verification."""


@dataclass(frozen=True, slots=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    stored_nbytes: int
    nbytes: int
    codec: str
    sha256: str


def _integer(value, label):
    if type(value) is not int or not 0 <= value <= MAX_OFFSET:
        raise ArchiveError(f"{label} must be a nonnegative 64-bit file integer")
    return value


def tensor_nbytes(dtype, shape):
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ArchiveError(f"Unsupported tensor dtype {dtype!r}")
    if not isinstance(shape, (list, tuple)) or len(shape) > 64:
        raise ArchiveError("Tensor shape must contain at most 64 dimensions")
    for dimension in shape:
        if type(dimension) is not int or not 0 <= dimension <= MAX_OFFSET:
            raise ArchiveError(
                "Tensor dimension must be a nonnegative 64-bit file integer"
            )
    nbytes = math.prod(shape) * DTYPES[dtype][0]
    if not 0 <= nbytes <= MAX_OFFSET:
        raise ArchiveError(
            "Tensor byte length must be a nonnegative 64-bit file integer"
        )
    return nbytes


def check_name(name):
    if not isinstance(name, str) or not name or "\0" in name:
        raise ArchiveError(
            "Tensor names must be nonempty strings without NUL characters"
        )
    return name


def _no_duplicate_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise ArchiveError(f"Duplicate index field {key!r}")
            seen.add(key)
    return obj


def _reject_constant(value):
    raise ArchiveError(f"Nonfinite index number {value!r}")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        _reject_constant(value)
    return parsed


def state_metadata(value):
    """Validate JSON-compatible per-module PyTorch state dictionary metadata."""
    if value is None:
        return None
    if not isinstance(value, dict) or any(
        not isinstance(name, str) or not isinstance(record, dict)
        for name, record in value.items()
    ):
        raise ArchiveError(
            "State metadata must map module names to dictionaries"
        )
    return value


def _metadata_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArchiveError("State metadata keys must be strings")
            _metadata_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _metadata_keys(item)


def encode_index(entries, metadata):
    try:
        _metadata_keys(metadata)
        entries_payload = json.dumps(
            [
                {
                    "codec": entry.codec,
                    "dtype": entry.dtype,
                    "name": entry.name,
                    "nbytes": entry.nbytes,
                    "offset": entry.offset,
                    "sha256": entry.sha256,
                    "shape": entry.shape,
                    "stored_nbytes": entry.stored_nbytes,
                }
                for entry in entries
            ],
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        metadata_payload = json.dumps(
            state_metadata(metadata),
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        index = (
            '{"entries":'
            + entries_payload
            + ',"state_metadata":'
            + metadata_payload
            + "}"
        ).encode("ascii")
    except (TypeError, ValueError, RecursionError) as error:
        raise ArchiveError(
            "State metadata must be JSON serializable"
        ) from error
    if len(index) > MAX_INDEX_BYTES:
        raise ArchiveError("Archive index exceeds the 32 MiB format limit")
    return index


def decode_index(index, offset):
    try:
        data = json.loads(
            index.decode("utf-8"),
            object_pairs_hook=_no_duplicate_fields,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ArchiveError(f"Invalid archive index: {error}") from error
    if type(data) is not dict or data.keys() != _ARCHIVE_INDEX_FIELDS:
        raise ArchiveError(
            "Archive index must contain entries and state metadata"
        )
    if type(data["entries"]) is not list:
        raise ArchiveError("Archive entries must be a list")
    entries = {}
    previous_end = HEADER.size
    sha256_pattern = _SHA256.fullmatch
    dtypes = DTYPES
    max_offset = MAX_OFFSET
    for record in data["entries"]:
        if type(record) is not dict or record.keys() != _INDEX_RECORD_FIELDS:
            raise ArchiveError("Invalid tensor index record")
        name = record["name"]
        if type(name) is not str or not name or "\0" in name:
            raise ArchiveError(
                "Tensor names must be nonempty strings without NUL characters"
            )
        if name in entries:
            raise ArchiveError(f"Duplicate tensor name {name!r}")
        dtype, shape = record["dtype"], record["shape"]
        if type(dtype) is not str or dtype not in dtypes:
            raise ArchiveError(f"Unsupported tensor dtype {dtype!r}")
        width = dtypes[dtype][0]
        if type(shape) is not list:
            raise ArchiveError(f"Invalid tensor shape for {name!r}")
        if len(shape) > 64:
            raise ArchiveError("Tensor shape must contain at most 64 dimensions")
        for dimension in shape:
            if type(dimension) is not int or not 0 <= dimension <= max_offset:
                raise ArchiveError(
                    "Tensor dimension must be a nonnegative 64-bit file integer"
                )
        length = math.prod(shape) * width
        if not 0 <= length <= max_offset:
            raise ArchiveError(
                "Tensor byte length must be a nonnegative 64-bit file integer"
            )
        start = record["offset"]
        stored = record["stored_nbytes"]
        nbytes = record["nbytes"]
        if type(start) is not int or not 0 <= start <= max_offset:
            raise ArchiveError(
                "Tensor offset must be a nonnegative 64-bit file integer"
            )
        if type(stored) is not int or not 0 <= stored <= max_offset:
            raise ArchiveError(
                "Stored tensor length must be a nonnegative 64-bit file integer"
            )
        if type(nbytes) is not int or not 0 <= nbytes <= max_offset:
            raise ArchiveError(
                "Tensor length must be a nonnegative 64-bit file integer"
            )
        if nbytes != length:
            raise ArchiveError(
                f"Tensor byte length disagrees with shape for {name!r}"
            )
        codec = record["codec"]
        if (
            codec not in CODECS
            or (codec == "raw" and stored != length)
            or (codec == "zlib" and not stored)
        ):
            raise ArchiveError(
                f"Invalid tensor codec or stored length for {name!r}"
            )
        if start != previous_end or stored > offset - start:
            raise ArchiveError(
                f"Tensor payload is outside its expected byte range for {name!r}"
            )
        digest = record["sha256"]
        if type(digest) is not str or sha256_pattern(digest) is None:
            raise ArchiveError(f"Invalid tensor digest for {name!r}")
        entries[name] = TensorInfo(
            name, dtype, tuple(shape), start, stored, length, codec, digest
        )
        previous_end = start + stored
    if previous_end != offset:
        raise ArchiveError(
            "Tensor payload does not fill the archive data region"
        )
    return entries, state_metadata(data["state_metadata"])


def read_index(file, *, max_index_bytes=MAX_INDEX_BYTES):
    entries, metadata, _ = _read_index(file, max_index_bytes=max_index_bytes)
    return entries, metadata


def _decoded_index(index, offset, digest):
    with _DECODED_INDEX_CACHE_LOCK:
        cached = _DECODED_INDEX_CACHE.get(digest)
        if cached is not None and cached[0] == offset:
            return cached[1], cached[2]
    entries, metadata = decode_index(index, offset)
    with _DECODED_INDEX_CACHE_LOCK:
        if len(_DECODED_INDEX_CACHE) >= _DECODED_INDEX_CACHE_LIMIT:
            del _DECODED_INDEX_CACHE[next(iter(_DECODED_INDEX_CACHE))]
        _DECODED_INDEX_CACHE[digest] = (offset, entries, metadata)
    return entries, metadata


def _decode_index_footer(footer):
    if len(footer) != FOOTER.size:
        raise ArchiveError("Truncated TorchArchive v2 footer")
    magic, offset, length, digest = FOOTER.unpack(footer)
    if magic != INDEX_MAGIC:
        raise ArchiveError("Invalid TorchArchive v2 footer")
    if (
        not 0 < length <= MAX_INDEX_BYTES
        or not HEADER.size <= offset <= MAX_OFFSET
    ):
        raise ArchiveError("Invalid archive index size or offset")
    return offset, length, digest


def _read_index(file, *, max_index_bytes, expected_digest=None, cache=False):
    index, _, offset, digest = _read_index_trailer(
        file, max_index_bytes=max_index_bytes, expected_digest=expected_digest
    )
    if cache:
        entries, metadata = _decoded_index(index, offset, digest)
    else:
        entries, metadata = decode_index(index, offset)
    return entries, metadata, digest.hex()


def _read_index_trailer(file, *, max_index_bytes, expected_digest=None):
    file.seek(0, 2)
    size = file.tell()
    if size < HEADER.size + FOOTER.size:
        raise ArchiveError(
            "Archive is too short for a TorchArchive v2 header and footer"
        )
    file.seek(0)
    header = file.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ArchiveError("Truncated TorchArchive v2 header")
    magic, flags = HEADER.unpack(header)
    if magic == ENCRYPTED_MAGIC:
        raise ArchiveError("Encrypted archive requires an encryption key")
    if magic != MAGIC or flags:
        raise ArchiveError(
            "Expected a TorchArchive v2 archive with supported flags"
        )
    file.seek(size - FOOTER.size)
    footer = file.read(FOOTER.size)
    offset, length, digest = _decode_index_footer(footer)
    if offset + length != size - FOOTER.size:
        raise ArchiveError("Archive index does not end at the footer")
    if length > max_index_bytes:
        raise ArchiveError(
            f"Archive index exceeds the configured {max_index_bytes}-byte limit"
        )
    if expected_digest is not None and digest != expected_digest:
        raise IntegrityError("Archive index does not match its trusted SHA-256")
    file.seek(offset)
    index = file.read(length)
    if len(index) != length or hashlib.sha256(index).digest() != digest:
        raise IntegrityError("Archive index SHA-256 verification failed")
    return index, footer, offset, digest
