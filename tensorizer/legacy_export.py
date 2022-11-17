"""Stream indexed archives to the independent v5 checkpoint wire format."""

import hashlib
import json
import secrets
import struct
import zlib
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from ._http import DEFAULT_HTTP_TIMEOUT
from ._legacy_encryption import (
    _BLOCK_HEADER,
    _ENTRY,
    _MAX_BLOCK_BYTES,
    _NONCE_LIMIT,
    _PARALLEL_XSALSA20,
    _TAG_BYTES,
)
from .archive import ArchiveReader, _AtomicFile, _separate_paths, _write
from .format import (
    DTYPES,
    KEY_BYTES,
    MAX_OFFSET,
    ArchiveError,
    check_name,
    tensor_nbytes,
)
from .legacy import (
    _DTYPES_BY_STORAGE,
    _ENCRYPTED,
    _FILE_PREFIX,
    _LEGACY_METADATA,
    _MAGIC,
    _MAX_HEADER_BYTES,
    _MAX_INDEX_BYTES,
    _VERSIONED_INDEX,
)

_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_RANGES = struct.Struct("<QQQ")
_RECORD_PREFIX = struct.Struct("<QHB")
_RECORD_KIND = 2
_WIRE_VERSION = 5
_LONG_DIMENSION = (1 << 32) - 1
_BOTH_HASHES = b"\x02\x00\x04" + bytes(4) + b"\x01\x20" + bytes(32)
_SHA256 = b"\x01\x01\x20" + bytes(32)
_EMPTY_CRYPTO = struct.pack("<QH", 2, 0)
_BLOCK_CRYPTO_BYTES = _U64.size + _U16.size + _ENTRY.size + _BLOCK_HEADER.size
_STORAGE_BY_DTYPE = {
    dtype: ("|" if storage.endswith("1") else "<") + storage
    for storage, dtype in _DTYPES_BY_STORAGE.items()
}


@dataclass(frozen=True, slots=True)
class _ExportTensor:
    name: str
    path: bytes
    descriptor: bytes
    index_version: int
    stored_bytes: int
    blocks: int
    header_bytes: int

    @property
    def index_bytes(self):
        return (
            _U32.size + len(self.path) + 1 + len(self.descriptor) + _RANGES.size
        )


def _wire_path(components):
    if (
        not isinstance(components, Sequence)
        or isinstance(components, (str, bytes, bytearray))
        or not components
    ):
        raise ArchiveError("Each legacy output path must be a nonempty array")
    try:
        for component in components:
            if type(component) is str:
                component.encode("utf-8")
            elif type(component) is not int or not 0 <= component <= MAX_OFFSET:
                raise ArchiveError(
                    "Legacy path components must be strings or nonnegative integers"
                )
        if len(components) == 1 and isinstance(components[0], str):
            path = check_name(components[0]).encode("utf-8")
            if path.startswith(b"\x1e"):
                raise ArchiveError(
                    "A flat legacy name cannot begin with U+001E"
                )
        else:
            path = b"\x1e" + json.dumps(
                list(components), ensure_ascii=True, separators=(",", ":")
            ).encode("ascii")
    except UnicodeError:
        raise ArchiveError(
            "Legacy output paths must contain valid UTF-8"
        ) from None
    if len(path) > 65535:
        raise ArchiveError("Legacy output path exceeds 65535 encoded bytes")
    return _U16.pack(len(path)) + path


def _insert_path(tree, components):
    branch = tree
    for component in components[:-1]:
        _check_branch_type(branch, component)
        branch = branch.setdefault(component, {})
        if branch is None:
            raise ArchiveError("Legacy output paths conflict")
    leaf = components[-1]
    if leaf in branch:
        raise ArchiveError("Legacy output paths conflict")
    _check_branch_type(branch, leaf)
    branch[leaf] = None


def _check_branch_type(branch, component):
    if branch and type(next(iter(branch))) is not type(component):
        raise ArchiveError(
            "Legacy output path siblings must use the same key type"
        )


def _check_sequences(tree):
    branches = [tree]
    while branches:
        branch = branches.pop()
        if branch and isinstance(next(iter(branch)), int):
            if max(branch) != len(branch) - 1:
                raise ArchiveError(
                    "Legacy output sequence indexes must be consecutive from zero"
                )
        branches.extend(value for value in branch.values() if value is not None)


def _metadata_only(reader):
    metadata = reader.state_metadata or {}
    if _LEGACY_METADATA not in metadata:
        return {}
    section = metadata[_LEGACY_METADATA]
    if (
        type(section.get("wire_version")) is not int
        or section["wire_version"] not in (4, 5)
        or not isinstance(section.get("metadata_only"), list)
    ):
        raise ArchiveError(
            "Invalid legacy metadata-only section in indexed archive"
        )
    records = {}
    for item in section["metadata_only"]:
        if not isinstance(item, dict) or set(item) != {
            "name",
            "dtype",
            "shape",
            "nbytes",
            "legacy_sha256",
        }:
            raise ArchiveError("Invalid legacy metadata-only tensor descriptor")
        name = check_name(item["name"])
        dtype, shape = item["dtype"], item["shape"]
        nbytes = tensor_nbytes(dtype, shape)
        digest = item["legacy_sha256"]
        if (
            name in reader
            or name in records
            or not nbytes
            or type(item["nbytes"]) is not int
            or item["nbytes"] != nbytes
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ArchiveError("Invalid legacy metadata-only tensor descriptor")
        records[name] = dtype, shape
    return records


def _descriptor(dtype, shape, stored_bytes):
    encoding = _STORAGE_BY_DTYPE.get(dtype)
    if encoding is None:
        if not stored_bytes:
            raise ArchiveError(
                f"The upstream v5 reader cannot load an empty opaque dtype {dtype!r}"
            )
        encoding = f"<V{DTYPES[dtype][0]}\0torch.{dtype}"
    dtype_bytes = encoding.encode("ascii")
    long_shape = bool(shape) and max(shape) > _LONG_DIMENSION
    width = "Q" if long_shape else "I"
    shape_bytes = struct.pack(f"<B{len(shape)}{width}", len(shape), *shape)
    return bytes((len(dtype_bytes),)) + dtype_bytes + shape_bytes, (
        5 if long_shape else 1
    )


def _plan(reader, names, tensor_paths, preserve_metadata, encrypted):
    metadata_only = _metadata_only(reader)
    if names is None:
        selected = chain(reader, metadata_only)
    else:
        selected = (names,) if isinstance(names, str) else names
    if tensor_paths is None:
        tensor_paths = {}
    if not isinstance(tensor_paths, Mapping):
        raise ArchiveError("Legacy output tensor paths must be a mapping")
    records, tree, seen = [], {}, set()
    index_bytes = payload_bytes = header_bytes = blocks = 0
    for name in selected:
        check_name(name)
        if name in seen:
            raise ArchiveError(
                f"Duplicate tensor in export selection: {name!r}"
            )
        seen.add(name)
        components = tensor_paths.get(name, (name,))
        path = _wire_path(components)
        _insert_path(tree, components)
        if name in metadata_only:
            if not preserve_metadata:
                raise ArchiveError(
                    f"Exporting metadata-only tensor {name!r} requires preserve_metadata"
                )
            dtype, shape = metadata_only[name]
            stored = 0
        else:
            info = reader.info(name)
            dtype, shape, stored = info.dtype, info.shape, info.nbytes
        descriptor, version = _descriptor(dtype, shape, stored)
        count = (
            (stored + _MAX_BLOCK_BYTES - 1) // _MAX_BLOCK_BYTES
            if encrypted
            else 0
        )
        crypto_bytes = 0
        if encrypted:
            crypto_bytes = (
                _BLOCK_CRYPTO_BYTES + count * _TAG_BYTES
                if count
                else len(_EMPTY_CRYPTO)
            )
        length = (
            _RECORD_PREFIX.size
            + len(path)
            + len(descriptor)
            + _U16.size
            + len(_SHA256 if count else _BOTH_HASHES)
            + crypto_bytes
            + _U64.size
        )
        if length > _MAX_HEADER_BYTES:
            raise ArchiveError(
                f"Legacy output header for {name!r} exceeds {_MAX_HEADER_BYTES} bytes"
            )
        record = _ExportTensor(
            name, path, descriptor, version, stored, count, length
        )
        records.append(record)
        index_bytes += record.index_bytes
        payload_bytes += stored
        header_bytes += length
        blocks += count
        if index_bytes > _MAX_INDEX_BYTES:
            raise ArchiveError("Legacy output index exceeds its byte limit")
        if (
            _FILE_PREFIX.size
            + index_bytes
            + payload_bytes
            + header_bytes
            + _U64.size
            > MAX_OFFSET
        ):
            raise ArchiveError(
                "Legacy output exceeds the signed file length limit"
            )
    if any(name not in seen for name in tensor_paths):
        raise ArchiveError("Legacy output paths include unselected tensors")
    _check_sequences(tree)
    if not records:
        raise ArchiveError("Legacy wire v5 requires at least one tensor")
    if encrypted and not blocks:
        raise ArchiveError(
            "An encrypted legacy output requires a nonempty tensor"
        )
    return records, index_bytes, payload_bytes, blocks


def _write_index(file, records, index_bytes, payload_bytes, encrypted):
    flags = _VERSIONED_INDEX | (_ENCRYPTED if encrypted else 0)
    _write(
        file,
        _FILE_PREFIX.pack(
            _MAGIC,
            _WIRE_VERSION,
            flags.to_bytes(32, "little"),
            payload_bytes,
            bytes(8),
            len(records),
            index_bytes,
        ),
    )
    position = _FILE_PREFIX.size + index_bytes
    for record in records:
        offset = position + record.header_bytes
        entry = (
            _U32.pack(record.index_version)
            + record.path
            + bytes((_RECORD_KIND,))
            + record.descriptor
            + _RANGES.pack(position, offset, record.stored_bytes)
        )
        _write(file, entry)
        position = offset + record.stored_bytes


def _secret_box(key):
    if not isinstance(key, bytes) or len(key) != KEY_BYTES:
        raise ValueError("Legacy encryption key must be exactly 32 raw bytes")
    try:
        from nacl.secret import SecretBox
    except ModuleNotFoundError as error:
        if error.name != "nacl":
            raise
        raise ArchiveError(
            "Legacy encrypted archives require the tensorizer[legacy-encryption] extra"
        ) from None
    return SecretBox(key)


def _encrypted_payload(file, chunks, box, first_nonce, checksum):
    staged = bytearray()
    tags = bytearray()
    for chunk in chunks:
        checksum.update(chunk)
        view = memoryview(chunk)
        while view:
            take = min(len(view), _MAX_BLOCK_BYTES - len(staged))
            staged.extend(view[:take])
            view = view[take:]
            if len(staged) == _MAX_BLOCK_BYTES:
                _write_encrypted_block(file, box, first_nonce, tags, staged)
                staged.clear()
    if staged:
        _write_encrypted_block(file, box, first_nonce, tags, staged)
    return tags


def _write_encrypted_block(file, box, first_nonce, tags, payload):
    nonce = (first_nonce + len(tags) // _TAG_BYTES).to_bytes(24, "little")
    sealed = box.encrypt(bytes(payload), nonce).ciphertext
    _write(file, memoryview(sealed)[_TAG_BYTES:])
    tags.extend(sealed[:_TAG_BYTES])


def _write_record(file, reader, record, box, first_nonce):
    start = file.tell()
    file.seek(start + record.header_bytes)
    hashes = _SHA256 if record.blocks else _BOTH_HASHES
    prefix = (
        _RECORD_PREFIX.pack(record.header_bytes, 0, _RECORD_KIND)
        + record.path
        + record.descriptor
        + _U16.pack(len(hashes))
    )
    tail = _U64.pack(record.stored_bytes)
    masked = prefix + hashes + tail
    digest = hashlib.sha256(masked)
    # An indexed zero-length tensor still has a source digest to verify.
    chunks = reader.iter_bytes(record.name) if record.name in reader else ()
    if record.blocks:
        tags = _encrypted_payload(file, chunks, box, first_nonce, digest)
        block_info = _BLOCK_HEADER.pack(
            _MAX_BLOCK_BYTES, first_nonce.to_bytes(24, "little"), record.blocks
        )
        table = (
            _U16.pack(1)
            + _ENTRY.pack(2 + len(block_info) + len(tags), _PARALLEL_XSALSA20)
            + block_info
            + tags
        )
        crypto = _U64.pack(len(table)) + table
        hashes = hashes[:3] + digest.digest()
    else:
        crc = zlib.crc32(masked)
        for chunk in chunks:
            _write(file, chunk)
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
        hashes = hashes[:3] + _U32.pack(crc) + hashes[7:9] + digest.digest()
        crypto = _EMPTY_CRYPTO if box is not None else b""

    end = file.tell()
    header = prefix + hashes + crypto + tail
    if (
        len(header) != record.header_bytes
        or end != start + record.header_bytes + record.stored_bytes
    ):
        raise ArchiveError(
            "Legacy output record length changed while streaming"
        )
    file.seek(start)
    _write(file, header)
    file.seek(end)


def export_legacy_archive(
    source,
    destination,
    *,
    names=None,
    tensor_paths: Mapping[str, Sequence[str | int]] | None = None,
    source_encryption_key=None,
    encryption_key=None,
    plaintext_output=False,
    preserve_metadata=False,
    http=False,
    s3=False,
    s3_client=None,
    redis=False,
    redis_client=None,
    timeout=DEFAULT_HTTP_TIMEOUT,
):
    """Export selected records to an atomically replaced Tensorizer wire v5 file."""
    if plaintext_output:
        if encryption_key is not None:
            raise ValueError(
                "Plaintext output cannot also have an encryption key"
            )
    elif encryption_key is None:
        encryption_key = source_encryption_key
    destination = Path(destination)
    if not (http or s3 or redis):
        _separate_paths(Path(source), destination)
    box = None if encryption_key is None else _secret_box(encryption_key)
    with ExitStack() as cleanup:
        reader = cleanup.enter_context(
            ArchiveReader(
                source,
                http=http,
                s3=s3,
                s3_client=s3_client,
                redis=redis,
                redis_client=redis_client,
                timeout=timeout,
                encryption_key=source_encryption_key,
            )
        )
        records, index_bytes, payload_bytes, blocks = _plan(
            reader, names, tensor_paths, preserve_metadata, box is not None
        )
        nonce = secrets.randbelow(_NONCE_LIMIT - blocks + 1) if blocks else 0
        with _AtomicFile(destination) as output:
            file = output.file
            _write_index(
                file, records, index_bytes, payload_bytes, box is not None
            )
            for record in records:
                _write_record(file, reader, record, box, nonce)
                nonce += record.blocks
            _write(file, bytes(_U64.size))
            cleanup.close()
            output.commit()
