"""Content-addressed updates between local native TorchArchive checkpoints."""

import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .archive import (
    CHUNK_BYTES,
    ArchiveReader,
    ArchiveWriter,
    _positive_integer,
    _separate_paths,
)
from .format import (
    CODECS,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    check_name,
    state_metadata,
    tensor_nbytes,
)

_MARKER = "__torcharchive_delta__"
_VERSION = 1
_IDENTITY = b"TorchArchive checkpoint identity v1\n"
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class _Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    sha256: str

    def fields(self):
        return self.name, self.dtype, self.shape, self.nbytes, self.sha256


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    metadata: dict | None
    tensors: tuple[_Tensor, ...]

    def identity(self):
        digest = hashlib.sha256(_IDENTITY)
        digest.update(_canonical_json(self.metadata))
        digest.update(b"\n")
        for tensor in self.tensors:
            digest.update(_canonical_json(tensor.fields()))
            digest.update(b"\n")
        return digest.hexdigest()


@dataclass(slots=True)
class _Snapshot:
    reader: ArchiveReader
    file: object
    revision: tuple[int, ...]
    path: Path

    def verify_revision(self):
        if _revision(os.fstat(self.file.fileno())) != self.revision:
            raise IntegrityError(
                f"Checkpoint {self.path} changed during delta operation"
            )


def _revision(metadata):
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


@contextmanager
def _snapshot(path, key, *, max_index_bytes=MAX_INDEX_BYTES):
    initial = path.stat()
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError("Checkpoint deltas require regular local files")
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
        actual = os.fstat(file.fileno())
        if not stat.S_ISREG(actual.st_mode) or _revision(initial) != _revision(
            actual
        ):
            raise IntegrityError(f"Checkpoint {path} changed while opening")
        with ArchiveReader._from_stream(
            file, key, max_index_bytes=max_index_bytes
        ) as reader:
            snapshot = _Snapshot(reader, file, _revision(actual), path)
            snapshot.verify_revision()
            yield snapshot


def _canonical_json(value):
    # Newlines separate records unambiguously because JSON escapes string newlines.
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _sha256(value):
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ArchiveError("Invalid SHA-256 in checkpoint delta")
    return value


def _source_tensors(reader):
    return tuple(
        _Tensor(info.name, info.dtype, info.shape, info.nbytes, info.sha256)
        for info in (reader.info(name) for name in reader)
    )


def _checkpoint_metadata(metadata):
    metadata = state_metadata(metadata)
    if metadata is not None and _MARKER in metadata:
        raise ArchiveError(
            "Expected a complete native checkpoint, received delta metadata"
        )
    # Legacy metadata-only descriptors are part of this exact metadata. A delta
    # preserves them as metadata, so no materialized payload is fabricated.
    return metadata


def _checkpoint(reader):
    return _Checkpoint(
        _checkpoint_metadata(reader.state_metadata), _source_tensors(reader)
    )


def _payload_bytes(tensors):
    length = sum(tensor.nbytes for tensor in tensors)
    if length > MAX_OFFSET:
        raise ArchiveError(
            "Checkpoint logical payload exceeds the signed file size limit"
        )
    return length


def _size_matches(value, tensors):
    return type(value) is int and value == _payload_bytes(tensors)


def _manifest(base, target, changed):
    return {
        _MARKER: {
            "version": _VERSION,
            "base_sha256": base.identity(),
            "target_sha256": target.identity(),
            "target_metadata": target.metadata,
            "target_tensors": [tensor.fields() for tensor in target.tensors],
            "target_payload_bytes": _payload_bytes(target.tensors),
            "delta_payload_bytes": _payload_bytes(changed),
        }
    }


def _decode_target(value):
    if not isinstance(value, list):
        raise ArchiveError(
            "Checkpoint delta target must contain an ordered tensor list"
        )
    tensors = {}
    for record in value:
        if not isinstance(record, list) or len(record) != 5:
            raise ArchiveError("Invalid tensor descriptor in checkpoint delta")
        name, dtype, shape, nbytes, digest = record
        name = check_name(name)
        if name in tensors:
            raise ArchiveError(
                f"Duplicate target tensor {name!r} in checkpoint delta"
            )
        if type(nbytes) is not int or tensor_nbytes(dtype, shape) != nbytes:
            raise ArchiveError(
                f"Invalid byte length for target tensor {name!r}"
            )
        tensors[name] = _Tensor(
            name, dtype, tuple(shape), nbytes, _sha256(digest)
        )
    return tuple(tensors.values())


def _decode_delta(reader):
    metadata = reader.state_metadata
    if metadata is None or metadata.keys() != {_MARKER}:
        raise ArchiveError("Expected a versioned checkpoint delta manifest")
    info = metadata[_MARKER]
    if type(info.get("version")) is not int or info["version"] != _VERSION:
        raise ArchiveError("Unsupported checkpoint delta manifest version")
    if info.keys() != {
        "version",
        "base_sha256",
        "target_sha256",
        "target_metadata",
        "target_tensors",
        "target_payload_bytes",
        "delta_payload_bytes",
    }:
        raise ArchiveError("Invalid checkpoint delta manifest fields")
    target = _Checkpoint(
        _checkpoint_metadata(info["target_metadata"]),
        _decode_target(info["target_tensors"]),
    )
    if not _size_matches(info["target_payload_bytes"], target.tensors):
        raise ArchiveError(
            "Checkpoint delta target payload size does not match its manifest"
        )
    if target.identity() != _sha256(info["target_sha256"]):
        raise IntegrityError(
            "Checkpoint delta target identity does not match its manifest"
        )
    changed = _source_tensors(reader)
    if not _size_matches(info["delta_payload_bytes"], changed):
        raise ArchiveError(
            "Checkpoint delta payload size does not match its manifest"
        )
    return _sha256(info["base_sha256"]), target, changed


def _changes(base, target):
    prior = {tensor.name: tensor for tensor in base}
    return tuple(
        tensor for tensor in target if prior.get(tensor.name) != tensor
    )


def _check_transition(prior, reader):
    expected_base, target, changed = _decode_delta(reader)
    if prior.identity() != expected_base:
        raise IntegrityError(
            "Checkpoint delta base identity does not match the supplied base"
        )
    if changed != _changes(prior.tensors, target.tensors):
        raise IntegrityError(
            "Checkpoint delta payload index does not match the target changes"
        )
    return target, changed


def _chunk_size(chunk_bytes):
    chunk_bytes = _positive_integer(chunk_bytes, "Delta chunk size")
    if chunk_bytes > CHUNK_BYTES:
        raise ValueError(
            f"Delta chunk size must be at most {CHUNK_BYTES} bytes"
        )
    return chunk_bytes


def _options(source_keys, output_key, plaintext, chunk_bytes, compression):
    chunk_bytes = _chunk_size(chunk_bytes)
    if compression not in CODECS:
        raise ValueError(f"Compression must be one of {CODECS}")
    if plaintext:
        if output_key is not None:
            raise ValueError(
                "Plaintext output cannot also have an encryption key"
            )
    elif output_key is None:
        for key in source_keys:
            if key is None:
                continue
            if output_key is not None and output_key != key:
                raise ValueError(
                    "Different source keys require a destination key or explicit plaintext output"
                )
            output_key = key
    return output_key, chunk_bytes


def _verify_remaining(reader, copied, chunk_bytes):
    for name in reader:
        if name not in copied:
            for _ in reader.iter_bytes(name, chunk_bytes=chunk_bytes):
                pass


def _copy(writer, reader, entry, chunk_bytes):
    writer._check_entry(entry.name)
    writer._append(
        entry.name,
        entry.dtype,
        entry.shape,
        entry.nbytes,
        reader.iter_bytes(entry.name, chunk_bytes=chunk_bytes, verify=False),
        expected_sha256=entry.sha256,
    )


def create_delta(
    base,
    target,
    destination,
    *,
    compression="raw",
    base_encryption_key=None,
    target_encryption_key=None,
    destination_encryption_key=None,
    plaintext_output=False,
    chunk_bytes=CHUNK_BYTES,
):
    """Write added and changed payloads and their exact checkpoint identities."""
    key, chunk_bytes = _options(
        (base_encryption_key, target_encryption_key),
        destination_encryption_key,
        plaintext_output,
        chunk_bytes,
        compression,
    )
    base, target, destination = Path(base), Path(target), Path(destination)
    _separate_paths(base, destination)
    _separate_paths(target, destination)
    with (
        _snapshot(base, base_encryption_key) as before,
        _snapshot(target, target_encryption_key) as after,
    ):
        prior, updated = _checkpoint(before.reader), _checkpoint(after.reader)
        changed = _changes(prior.tensors, updated.tensors)
        metadata = _manifest(prior, updated, changed)
        _verify_remaining(before.reader, (), chunk_bytes)
        with ArchiveWriter(
            destination,
            compression=compression,
            state_metadata=metadata,
            encryption_key=key,
        ) as writer:
            for tensor in changed:
                _copy(writer, after.reader, tensor, chunk_bytes)
            _verify_remaining(
                after.reader, {tensor.name for tensor in changed}, chunk_bytes
            )
            before.verify_revision()
            after.verify_revision()
    return destination


def apply_delta(
    base,
    delta,
    destination,
    *,
    compression="raw",
    base_encryption_key=None,
    delta_encryption_key=None,
    destination_encryption_key=None,
    plaintext_output=False,
    chunk_bytes=CHUNK_BYTES,
):
    """Verify a pinned base and reconstruct the logical target atomically."""
    key, chunk_bytes = _options(
        (base_encryption_key, delta_encryption_key),
        destination_encryption_key,
        plaintext_output,
        chunk_bytes,
        compression,
    )
    base, delta, destination = Path(base), Path(delta), Path(destination)
    _separate_paths(base, destination)
    _separate_paths(delta, destination)
    with (
        _snapshot(base, base_encryption_key) as before,
        _snapshot(delta, delta_encryption_key) as update,
    ):
        prior = _checkpoint(before.reader)
        target, changed = _check_transition(prior, update.reader)
        changed_names = {tensor.name for tensor in changed}
        unchanged_names = {
            tensor.name
            for tensor in target.tensors
            if tensor.name not in changed_names
        }
        _verify_remaining(before.reader, unchanged_names, chunk_bytes)
        with ArchiveWriter(
            destination,
            compression=compression,
            state_metadata=target.metadata,
            encryption_key=key,
        ) as writer:
            for tensor in target.tensors:
                source = (
                    update.reader
                    if tensor.name in changed_names
                    else before.reader
                )
                _copy(writer, source, tensor, chunk_bytes)
            before.verify_revision()
            update.verify_revision()
    return destination
