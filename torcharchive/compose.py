"""Compose verified tensor selections from independent checkpoint readers."""

import io
import os
import re
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack, closing, nullcontext, suppress
from dataclasses import dataclass, replace
from itertools import chain, groupby
from pathlib import Path

from .archive import CHUNK_BYTES, ArchiveReader, ArchiveWriter, _separate_paths
from .format import (
    HEADER,
    ArchiveError,
    IntegrityError,
    TensorInfo,
    check_name,
    decode_index,
    encode_index,
)
from .safetensors_remote import RemoteSafetensorsIndexReader, _TensorInfo
from .shards import (
    ShardedArchiveReader,
    ShardTensorInfo,
    _check_shard_destination,
    _identity,
    _revision,
    _sync_directory,
    _verify_merge,
)


@dataclass(frozen=True, slots=True)
class TensorSelection:
    """Copy one named tensor from a source reader into a destination key."""

    source: str
    tensor: str
    output: str
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class _Planned:
    reader: ArchiveReader | ShardedArchiveReader | RemoteSafetensorsIndexReader
    original: str
    output: TensorInfo | ShardTensorInfo | _TensorInfo
    shard: str | tuple[str, ...] | None


def _selected(sources, selections):
    if not isinstance(sources, Mapping):
        raise TypeError(
            "Composition sources must map names to open archive readers"
        )
    outputs, used, plan = set(), {}, []
    for selection in selections:
        if not isinstance(selection, TensorSelection):
            raise TypeError(
                "Composition entries must be TensorSelection objects"
            )
        check_name(selection.source)
        check_name(selection.tensor)
        name = check_name(selection.output)
        if name in outputs:
            raise ArchiveError(f"Duplicate composed tensor name {name!r}")
        outputs.add(name)
        reader = sources[selection.source]
        if not isinstance(
            reader,
            (ArchiveReader, ShardedArchiveReader, RemoteSafetensorsIndexReader),
        ):
            raise TypeError(
                "Composition requires a native archive, shard, or pinned Safetensors reader"
            )
        used[id(reader)] = reader
        plan.append((selection, reader))
    if not plan:
        raise ArchiveError("Composition requires at least one tensor selection")
    return plan, used


def _check_destination(reader, destination):
    if isinstance(reader, RemoteSafetensorsIndexReader):
        if reader._resources is None:
            raise ValueError("Remote Safetensors index reader is closed")
        return
    if isinstance(reader, ShardedArchiveReader):
        if reader._closed:
            raise ValueError("Sharded archive reader is closed")
        _check_shard_destination(reader, destination)
        return
    file = reader._raw_file
    if file.closed:
        raise ValueError("Archive reader is closed")
    if isinstance(file, (io.FileIO, io.BufferedReader, io.BufferedRandom)):
        filename = getattr(file, "name", None)
        if isinstance(filename, (str, bytes, os.PathLike)):
            _separate_paths(Path(os.fsdecode(filename)), destination)
        if destination.exists() and _identity(
            os.fstat(file.fileno())
        ) == _identity(destination.stat()):
            raise ArchiveError(
                "Composition destination must be separate from its source archive"
            )


def _plan_inputs(selections):
    result = []
    for selection, reader in selections:
        safetensors = isinstance(reader, RemoteSafetensorsIndexReader)
        if safetensors:
            shard = reader._weights[selection.tensor]
            expected_shards = reader._expected_shards
            identity = (
                expected_shards.get(shard)
                if expected_shards is not None
                else None
            )
            if (
                not reader._index_pinned
                or identity is None
                or identity.header_sha256 is None
            ):
                raise IntegrityError(
                    "Safetensors composition requires trusted index and shard header digests"
                )
        info = reader.info(selection.tensor)
        digest = info.sha256
        if selection.sha256 is not None:
            if (
                not isinstance(selection.sha256, str)
                or re.fullmatch(r"[0-9a-fA-F]{64}", selection.sha256) is None
            ):
                raise ValueError("Expected a hexadecimal SHA-256 fingerprint")
            provided = selection.sha256.lower()
            if digest is not None and provided != digest:
                raise IntegrityError(
                    f"Composed tensor {selection.tensor!r} does not match its trusted SHA-256"
                )
            digest = provided
        if digest is None:
            raise IntegrityError(
                f"Composed tensor {selection.tensor!r} requires a trusted payload digest"
            )
        if not safetensors:
            shard = (
                info.shard if isinstance(reader, ShardedArchiveReader) else None
            )
        result.append(
            _Planned(
                reader,
                selection.tensor,
                replace(info, name=selection.output, sha256=digest),
                shard,
            )
        )
    return result


def _write_tensor(writer, info, chunks):
    with closing(chunks):
        writer.add_bytes(
            info.name,
            info.dtype,
            info.shape,
            chunks,
            expected_sha256=info.sha256,
        )


def _write_selection(writer, selected):
    for (_, shard), group in groupby(
        selected, key=lambda entry: (id(entry.reader), entry.shard)
    ):
        first = next(group)
        entries = chain((first,), group)
        if isinstance(first.reader, RemoteSafetensorsIndexReader):
            reader = first.reader
            stored = reader._shards[shard]
            with reader._open_shard(
                shard, stored.identity, stored.size, pinned=True
            ) as (file, _, _):
                for entry in entries:
                    _write_tensor(
                        writer,
                        entry.output,
                        reader._tensor_chunks(file, stored, entry.original),
                    )
            continue
        source = (
            first.reader._open(shard)
            if shard is not None
            else nullcontext(first.reader)
        )
        with source as reader:
            for entry in entries:
                _write_tensor(
                    writer,
                    entry.output,
                    reader.iter_bytes(entry.original, verify=False),
                )


def compose_archive(
    destination,
    sources,
    selections,
    *,
    compression="raw",
    state_metadata=None,
    encryption_key=None,
    plaintext_output=False,
):
    """Stream selected tensors to verified output, with caller-defined keys and metadata."""
    selections, used = _selected(sources, selections)
    if type(plaintext_output) is not bool:
        raise ValueError("Plaintext output must be a boolean")
    if plaintext_output and encryption_key is not None:
        raise ValueError(
            "Plaintext composition cannot also have an encryption key"
        )
    _, metadata = decode_index(encode_index((), state_metadata), HEADER.size)
    destination = Path(destination)
    parent = destination.parent.resolve(strict=True)
    identity = _identity(parent.stat())
    target = parent / destination.name
    with ExitStack() as inputs:
        for identifier in sorted(used):
            inputs.enter_context(used[identifier]._lock)
        for reader in used.values():
            _check_destination(reader, target)
        if (
            encryption_key is None
            and not plaintext_output
            and any(reader._encrypted for reader in used.values())
        ):
            raise ValueError(
                "Protected composition requires an output encryption key or explicit plaintext output"
            )
        selected = _plan_inputs(selections)
        with tempfile.NamedTemporaryFile(
            dir=parent, prefix=".torcharchive-compose-", delete=False
        ) as placeholder:
            staged = Path(placeholder.name)
        try:
            with ArchiveWriter(
                staged,
                compression=compression,
                state_metadata=metadata,
                encryption_key=encryption_key,
            ) as writer:
                _write_selection(writer, selected)
            revision = _verify_merge(
                staged,
                [item.output for item in selected],
                metadata,
                encryption_key,
                CHUNK_BYTES,
                None,
                label="Composed",
            )
            for reader in used.values():
                _check_destination(reader, target)
            if (
                destination.parent.resolve(strict=True) != parent
                or _identity(parent.stat()) != identity
            ):
                raise IntegrityError(
                    "Composition destination directory changed before publication"
                )
            if _revision(staged.lstat()) != revision:
                raise IntegrityError(
                    "Composed archive changed before publication"
                )
            os.replace(staged, target)
            try:
                _sync_directory(parent)
            except OSError as error:
                raise ArchiveError(
                    "Composed archive was published, but its directory could not be synchronized"
                ) from error
        finally:
            with suppress(FileNotFoundError):
                staged.unlink()
    return destination
