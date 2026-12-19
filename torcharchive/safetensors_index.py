"""Verified local checkpoints described by a Hugging Face Safetensors index."""

import errno
import hashlib
import json
import os
import re
import stat
import tempfile
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path

from ._http import DEFAULT_HTTP_TIMEOUT
from ._mapped_numpy import _reserve_mapping_bytes, map_raw_torch
from ._ranges import _check_range_retries
from .archive import (
    CHUNK_BYTES,
    ArchiveWriter,
    _AtomicFile,
    _positive_integer,
    _separate_paths,
    _write,
)
from .format import (
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    _integer,
    _no_duplicate_fields,
)
from .safetensors_io import (
    _append_range,
    _archive_export_source,
    _check_plaintext_output,
    _check_utf8,
    _chunk_size,
    _export_selection,
    _fingerprint_payloads,
    _header_integer,
    _METADATA,
    _name,
    _native_metadata,
    _noninteger_number,
    _open_local,
    _output_header,
    _range_chunks,
    _read_exact,
    _read_header,
    _revision,
    _safetensors_mapping_infos,
    _selected_names,
    _selected_tensor_digests,
    _string_metadata,
    _tensor_digest_map,
    _verify_source,
    _write_checkpoint,
)
from .shards import (
    ShardedArchiveReader,
    _check_shard_destination,
    _sync_directory,
)

_MAX_SHARDS = 10_000
_MAX_TOTAL_HEADERS = 100_000_000
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True, slots=True)
class _Shard:
    records: dict
    start: int
    snapshot: os.stat_result
    header_sha256: str | None = None


def _shard_path(name):
    if not isinstance(name, str):
        raise ArchiveError("Safetensors shard paths must be relative strings")
    _check_utf8(name, "shard path")
    parts = tuple(name.split("/"))
    if (
        len(parts) > 32
        or any(part in ("", ".", "..") for part in parts)
        or any(part.rstrip(" .") != part for part in parts)
        or any(mark in name for mark in ("\\", ":", "\0"))
        or not parts[-1].endswith(".safetensors")
        or parts[-1] == ".safetensors"
    ):
        raise ArchiveError(f"Unsafe Safetensors shard path {name!r}")
    return parts


def _identity(metadata):
    return metadata.st_dev, metadata.st_ino


def _check_directory(metadata):
    if not stat.S_ISDIR(metadata.st_mode) or _is_reparse_point(metadata):
        raise ArchiveError(
            "Safetensors shard directories cannot be symbolic links"
        )


def _check_file(metadata):
    if not stat.S_ISREG(metadata.st_mode) or _is_reparse_point(metadata):
        raise ArchiveError("Safetensors index and shards must be regular files")


def _is_reparse_point(metadata):
    return getattr(metadata, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
    )


def _supports_relative_files():
    return (
        os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
    )


class _CheckpointDirectory:
    """Open a contained member without following shard-path symlinks."""

    def __init__(self, path):
        self.path = path
        metadata = path.lstat()
        _check_directory(metadata)
        self.identity = _identity(metadata)

    def _check_root(self):
        metadata = self.path.lstat()
        _check_directory(metadata)
        if _identity(metadata) != self.identity:
            raise IntegrityError("Safetensors checkpoint directory changed")

    def _stat_member(self, parts):
        self._check_root()
        path = self.path
        for component in parts[:-1]:
            path /= component
            _check_directory(path.lstat())
        metadata = (path / parts[-1]).lstat()
        _check_file(metadata)
        return metadata

    def open(self, parts):
        if _supports_relative_files():
            return self._open_relative(parts)
        before = self._stat_member(parts)
        file, opened = _open_local(self.path.joinpath(*parts))
        try:
            if _revision(before) != _revision(opened) or _revision(
                self._stat_member(parts)
            ) != _revision(opened):
                raise IntegrityError(
                    "Safetensors shard path changed during open"
                )
        except BaseException:
            file.close()
            raise
        return file, opened

    def _open_root(self):
        self._check_root()
        descriptor = os.open(
            self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        if _identity(os.fstat(descriptor)) != self.identity:
            os.close(descriptor)
            raise IntegrityError("Safetensors checkpoint directory changed")
        return descriptor

    def _open_relative(self, parts):
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as directories:
            parent = self._open_root()
            directories.callback(os.close, parent)
            for component in parts[:-1]:
                before = os.stat(
                    component, dir_fd=parent, follow_symlinks=False
                )
                _check_directory(before)
                parent = os.open(component, directory_flags, dir_fd=parent)
                directories.callback(os.close, parent)
                if _identity(before) != _identity(os.fstat(parent)):
                    raise IntegrityError(
                        "Safetensors shard directory changed during open"
                    )
            name = parts[-1]
            before = os.stat(name, dir_fd=parent, follow_symlinks=False)
            _check_file(before)
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            descriptor = os.open(name, flags, dir_fd=parent)
            try:
                opened = os.fstat(descriptor)
                _check_file(opened)
                if _revision(before) != _revision(opened):
                    raise IntegrityError(
                        "Safetensors shard changed during open"
                    )
                return os.fdopen(descriptor, "rb"), opened
            except BaseException:
                os.close(descriptor)
                raise


def _check_fstat(file, snapshot):
    if _revision(os.fstat(file.fileno())) != _revision(snapshot):
        raise IntegrityError("Safetensors input changed during conversion")


def _require_member(directory, path, expected):
    file, actual = directory.open(path)
    if _revision(actual) != _revision(expected):
        file.close()
        raise IntegrityError(f"Safetensors input {'/'.join(path)!r} changed")
    return file


def _check_destination_alias(destination, sources):
    try:
        target = _identity(destination.stat())
    except FileNotFoundError:
        return
    if any(_identity(source) == target for source in sources):
        raise ValueError("Input and output must be separate files")


def _fingerprint(value):
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("Expected a hexadecimal SHA-256 fingerprint")
    return value.lower()


def _shard_header_pins(expected):
    if expected is None:
        return None
    if not isinstance(expected, Mapping):
        raise TypeError(
            "Safetensors header digests must map shard paths to SHA-256 values"
        )
    return {
        _shard_path(path): _fingerprint(digest)
        for path, digest in expected.items()
    }


def _required_shard_header(path, header_digests):
    if path not in header_digests:
        raise IntegrityError(
            f"Trusted Safetensors header digest is missing for {'/'.join(path)!r}"
        )
    return header_digests[path]


def _check_index_fingerprint(data, expected_sha256):
    if expected_sha256 is None:
        return None
    digest = hashlib.sha256(data).hexdigest()
    if digest != _fingerprint(expected_sha256):
        raise IntegrityError(
            "Safetensors index SHA-256 does not match the expected fingerprint"
        )
    return digest


def _read_index(file, initial, expected_sha256=None, *, include_sha256=False):
    if not 2 <= initial.st_size <= MAX_INDEX_BYTES:
        raise ArchiveError(
            "Safetensors index exceeds its supported size bounds"
        )
    data = _read_exact(file, initial.st_size, "index")
    digest = _check_index_fingerprint(data, expected_sha256)
    result = _decode_index(data)
    _check_fstat(file, initial)
    if include_sha256:
        if digest is None:
            digest = hashlib.sha256(data).hexdigest()
        return (*result, digest)
    return result


def _decode_index(data):
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicate_fields,
            parse_int=_header_integer,
            parse_float=_noninteger_number,
            parse_constant=_noninteger_number,
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ArchiveError(f"Invalid Safetensors index JSON: {error}") from None
    if (
        not isinstance(value, dict)
        or not value.keys() <= {"weight_map", "metadata"}
        or not isinstance(value.get("weight_map"), dict)
    ):
        raise ArchiveError("Safetensors index requires a weight_map object")
    fields = value.get("metadata", {})
    if not isinstance(fields, dict):
        raise ArchiveError("Safetensors index metadata must be an object")
    total_size = None
    if "total_size" in fields:
        total_size = fields.pop("total_size")
        if type(total_size) is not int or not 0 <= total_size <= MAX_OFFSET:
            raise ArchiveError("Invalid total_size in Safetensors index")
    if "total_parameters" in fields:
        parameters = fields.pop("total_parameters")
        if type(parameters) is not int or not 0 <= parameters <= MAX_OFFSET:
            raise ArchiveError("Invalid total_parameters in Safetensors index")
    strings = _string_metadata(fields)
    weights, sources = {}, defaultdict(set)
    paths = {}
    for name, shard in value["weight_map"].items():
        if not (
            isinstance(name, str)
            and name
            and "\0" not in name
            and name != _METADATA
            and name.isascii()
        ):
            _name(name)
        if isinstance(shard, str):
            path = paths.get(shard)
            if path is None:
                path = paths[shard] = _shard_path(shard)
        else:
            path = _shard_path(shard)
        weights[name] = path
        sources[path].add(name)
    if len(sources) > _MAX_SHARDS:
        raise ArchiveError("Safetensors index references too many shards")
    return weights, sources, strings, total_size


def _combine_strings(index_strings, shard_strings):
    if not index_strings:
        return shard_strings
    output = dict(shard_strings or {})
    for key, item in index_strings.items():
        if key in output and output[key] != item:
            raise ArchiveError(
                "Safetensors index and shard string metadata disagree"
            )
        output[key] = item
    return output


def _plan_import(
    directory,
    sources,
    index_strings,
    total_size,
    *,
    complete=True,
    header_digests=None,
    include_header_sha256=False,
):
    remaining = _MAX_TOTAL_HEADERS
    shard_strings, identities, plans = None, set(), {}
    physical_payload = 0
    for path, expected in sources.items():
        file, metadata = directory.open(path)
        with file:
            identity = _identity(metadata)
            if identity in identities:
                raise ArchiveError("Safetensors index aliases a shard file")
            identities.add(identity)
            header = _read_header(
                file,
                metadata.st_size,
                remaining_header_bytes=remaining,
                include_sha256=include_header_sha256,
                expected_header_sha256=(
                    header_digests.get(path)
                    if header_digests is not None
                    else None
                ),
            )
            records, strings, start = header[:3]
            if records.keys() != expected:
                raise ArchiveError(
                    f"Safetensors weight_map disagrees with {'/'.join(path)!r}"
                )
            if plans and strings != shard_strings:
                raise ArchiveError(
                    "Safetensors shard string metadata differs between files"
                )
            shard_strings = strings
            remaining -= start
            physical_payload += metadata.st_size - start
            if physical_payload > MAX_OFFSET:
                raise ArchiveError(
                    "Safetensors checkpoint exceeds the signed file length limit"
                )
            _check_fstat(file, metadata)

        plans[path] = _Shard(
            records,
            start,
            metadata,
            header[3] if include_header_sha256 else None,
        )
    if total_size is not None and (
        physical_payload > total_size
        or (complete and total_size != physical_payload)
    ):
        raise ArchiveError(
            "Safetensors index total_size disagrees with the shard payloads"
        )
    return plans, _combine_strings(index_strings, shard_strings)


def _group_selected_weights(weights, selected):
    grouped = defaultdict(list)
    for name in selected:
        grouped[weights[name]].append(name)
    return grouped


def _check_selected_snapshots(directory, index, index_member, initial, shards):
    for path, shard in shards.items():
        with _require_member(directory, path, shard.snapshot):
            pass
    with _require_member(directory, index_member, initial):
        if index.parent.resolve(strict=True) != directory.path:
            raise IntegrityError(
                "Safetensors index directory changed during checkpoint access"
            )


def fingerprint_safetensors_index(
    index, *, names=None, chunk_bytes=CHUNK_BYTES
):
    """Return trusted index, selected shard header, and payload SHA-256 values."""
    chunk_bytes = _chunk_size(chunk_bytes)
    index = Path(index)
    directory = _CheckpointDirectory(index.parent.resolve(strict=True))
    index_member = (index.name,)
    file, initial = directory.open(index_member)
    with file:
        weights, sources, strings, total_size, index_sha256 = _read_index(
            file, initial, include_sha256=True
        )
    selected = tuple(_selected_names(weights, names))
    grouped = _group_selected_weights(weights, selected)
    planned = {path: sources[path] for path in grouped}
    shards, _ = _plan_import(
        directory,
        planned,
        strings,
        total_size,
        complete=len(planned) == len(sources),
        include_header_sha256=True,
    )
    digests, headers = {}, {}
    for path, group in grouped.items():
        shard = shards[path]
        with _require_member(directory, path, shard.snapshot) as file:
            digests.update(
                _fingerprint_payloads(
                    file, shard.records, shard.start, group, chunk_bytes
                )
            )
            _check_fstat(file, shard.snapshot)
        headers["/".join(path)] = shard.header_sha256
    _check_selected_snapshots(directory, index, index_member, initial, shards)
    return {
        "expected_index_sha256": index_sha256,
        "shard_header_sha256": headers,
        "tensor_sha256": {name: digests[name] for name in selected},
    }


def map_safetensors_index_state_dict(
    index,
    *,
    expected_index_sha256,
    shard_header_sha256,
    tensor_sha256,
    names=None,
    max_shard_mapping_bytes=None,
    max_total_mapping_bytes=None,
):
    """Map checked local Hugging Face Safetensors shards to CPU tensors.

    Supply trusted index, selected shard header, and selected payload hashes.
    A partial local cache can omit shards outside the requested selection.
    The byte limits bound each shard mapping or their combined span.
    """
    anchor = _fingerprint(expected_index_sha256)
    header_digests = _shard_header_pins(shard_header_sha256)
    if header_digests is None:
        raise ValueError(
            "Trusted Safetensors shard header digests are required"
        )
    digests = _tensor_digest_map(tensor_sha256)
    if digests is None:
        raise ValueError("Trusted Safetensors tensor digests are required")
    if max_shard_mapping_bytes is not None:
        _integer(max_shard_mapping_bytes, "Shard mapping byte limit")
    remaining = max_total_mapping_bytes
    if remaining is not None:
        remaining = _integer(remaining, "Total mapping byte limit")

    index = Path(index)
    directory = _CheckpointDirectory(index.parent.resolve(strict=True))
    index_member = (index.name,)
    file, initial = directory.open(index_member)
    with file:
        weights, sources, index_strings, total_size = _read_index(
            file, initial, anchor
        )

    selected = tuple(_selected_names(weights, names))
    _selected_tensor_digests(selected, digests)
    grouped = _group_selected_weights(weights, selected)
    for path in grouped:
        _required_shard_header(path, header_digests)
    planned = {path: sources[path] for path in grouped}
    shards, _ = _plan_import(
        directory,
        planned,
        index_strings,
        total_size,
        complete=len(planned) == len(sources),
        header_digests=header_digests,
    )

    mapped = {}
    try:
        for path, names_in_shard in grouped.items():
            shard = shards[path]
            tensors = tuple(
                _safetensors_mapping_infos(
                    shard.records, shard.start, names_in_shard, digests
                )
            )
            remaining = _reserve_mapping_bytes(remaining, tensors)
            with _require_member(directory, path, shard.snapshot) as file:
                mapped.update(
                    map_raw_torch(
                        file,
                        tensors,
                        archive_offset=0,
                        max_mapping_bytes=max_shard_mapping_bytes,
                    )
                )
                _check_fstat(file, shard.snapshot)
        _check_selected_snapshots(
            directory, index, index_member, initial, shards
        )
        return OrderedDict((name, mapped[name]) for name in selected)
    except BaseException:
        mapped.clear()
        raise


def import_safetensors_index(
    index,
    destination,
    *,
    names=None,
    compression="raw",
    encryption_key=None,
    chunk_bytes=CHUNK_BYTES,
    http=False,
    s3=False,
    s3_client=None,
    timeout=DEFAULT_HTTP_TIMEOUT,
    expected_index_sha256=None,
    shard_identities=None,
    shard_header_sha256=None,
    tensor_sha256=None,
    max_range_retries=0,
    selected_shards_only=False,
):
    """Stream selected tensors from a local, HTTP(S), or S3 Safetensors index."""
    chunk_bytes = _chunk_size(chunk_bytes)
    max_range_retries = _check_range_retries(max_range_retries)
    if not isinstance(selected_shards_only, bool):
        raise TypeError("selected_shards_only must be a boolean")
    if http or s3:
        from .safetensors_remote import RemoteSafetensorsIndexReader

        with RemoteSafetensorsIndexReader(
            index,
            http=http,
            s3=s3,
            s3_client=s3_client,
            timeout=timeout,
            expected_index_sha256=expected_index_sha256,
            shard_identities=shard_identities,
            shard_header_sha256=shard_header_sha256,
            tensor_sha256=tensor_sha256,
            max_range_retries=max_range_retries,
        ) as reader:
            return reader.write_archive(
                destination,
                names=names,
                compression=compression,
                encryption_key=encryption_key,
                chunk_bytes=chunk_bytes,
            )
    if s3_client is not None or shard_identities is not None:
        raise ValueError(
            "Custom shard identities require remote Safetensors input"
        )
    if max_range_retries:
        raise ValueError("Range retries require a remote Safetensors index")
    index, destination = Path(index), Path(destination)
    _separate_paths(index, destination)
    directory = _CheckpointDirectory(index.parent.resolve(strict=True))
    index_member = (index.name,)
    file, initial = directory.open(index_member)
    with file:
        weights, sources, index_strings, total_size = _read_index(
            file, initial, expected_index_sha256
        )

    selected = tuple(_selected_names(weights, names))
    digests = _selected_tensor_digests(
        selected, _tensor_digest_map(tensor_sha256)
    )
    members = {weights[name] for name in selected}
    header_digests = _shard_header_pins(shard_header_sha256)
    if header_digests is not None:
        for path in members:
            _required_shard_header(path, header_digests)
    planned = sources
    if selected_shards_only:
        planned = {
            path: expected
            for path, expected in sources.items()
            if path in members
        }
        unused = sources.keys() - planned.keys()
        if unused:
            target = destination.parent.resolve() / destination.name
            if any(target == directory.path.joinpath(*path) for path in unused):
                raise ValueError(
                    "Output cannot replace a shard listed by the Safetensors index"
                )
    shards, strings = _plan_import(
        directory,
        planned,
        index_strings,
        total_size,
        complete=len(planned) == len(sources),
        header_digests=header_digests,
    )
    snapshots = {path: shard.snapshot for path, shard in shards.items()}
    snapshots[index_member] = initial
    _check_destination_alias(destination, snapshots.values())
    with ArchiveWriter(
        destination,
        compression=compression,
        encryption_key=encryption_key,
        state_metadata=_native_metadata(strings),
    ) as writer:
        for path, group in groupby(selected, key=weights.__getitem__):
            shard = shards[path]
            with _require_member(directory, path, shard.snapshot) as file:
                for name in group:
                    _append_range(
                        writer,
                        name,
                        shard.records[name],
                        file,
                        shard.start,
                        chunk_bytes,
                        expected_sha256=digests.get(name),
                    )
                _check_fstat(file, shard.snapshot)
        for path, snapshot in snapshots.items():
            with _require_member(directory, path, snapshot):
                pass
        if index.parent.resolve(strict=True) != directory.path:
            raise IntegrityError(
                "Safetensors index directory changed during conversion"
            )
        _check_destination_alias(destination, snapshots.values())
    return destination


def _shard_groups(reader, names, budget):
    group, groups, used = [], [], 0
    for name in names:
        nbytes = reader.info(name).nbytes
        if nbytes > budget:
            raise ArchiveError(
                f"Tensor {name!r} exceeds the Safetensors shard byte budget"
            )
        if group and used + nbytes > budget:
            groups.append(group)
            group, used = [], 0
        group.append(name)
        used += nbytes
    if group:
        groups.append(group)
    if not groups or len(groups) > _MAX_SHARDS:
        raise ArchiveError(
            "Safetensors sharded export requires between 1 and 10000 shards"
        )
    return groups


def _digest_range(
    file, start, length, chunk_bytes, *digests, check_cancel=None
):
    for chunk in _range_chunks(file, start, length, chunk_bytes):
        if check_cancel is not None:
            check_cancel()
        for digest in digests:
            digest.update(chunk)


def _verify_shard_stream(
    file, size, reader, names, metadata, chunk_bytes, *, check_cancel=None
):
    file.seek(0)
    records, strings, base = _read_header(file, size)
    if tuple(records) != tuple(names) or strings != metadata:
        raise IntegrityError(
            "Staged Safetensors shard index or metadata disagrees"
        )
    digest = hashlib.sha256()
    _digest_range(file, 0, base, chunk_bytes, digest, check_cancel=check_cancel)
    header_sha256 = digest.hexdigest()
    position = 0
    for name in names:
        record, info = records[name], reader.info(name)
        end = position + info.nbytes
        if (record.dtype, record.shape, record.start, record.end) != (
            info.dtype,
            info.shape,
            position,
            end,
        ):
            raise IntegrityError(
                f"Staged Safetensors tensor {name!r} descriptor disagrees"
            )
        payload = hashlib.sha256()
        _digest_range(
            file,
            base + position,
            info.nbytes,
            chunk_bytes,
            payload,
            digest,
            check_cancel=check_cancel,
        )
        if payload.hexdigest() != info.sha256:
            raise IntegrityError(
                f"Staged Safetensors tensor {name!r} SHA-256 disagrees"
            )
        position = end
    return digest, header_sha256


def _verify_written_shard(path, reader, names, metadata, chunk_bytes):
    file, snapshot = _open_local(path)
    with file:
        digest, _ = _verify_shard_stream(
            file, snapshot.st_size, reader, names, metadata, chunk_bytes
        )
        _verify_source(file, path, snapshot)
    return digest.hexdigest(), snapshot


def _existing_generation(directory, fingerprints, chunk_bytes):
    existing = _CheckpointDirectory(directory)
    verified = {}
    for name, (expected, _) in fingerprints.items():
        file, snapshot = existing.open((name,))
        with file:
            digest = hashlib.sha256()
            _digest_range(file, 0, snapshot.st_size, chunk_bytes, digest)
            _check_fstat(file, snapshot)
            if digest.hexdigest() != expected:
                raise IntegrityError(
                    f"Safetensors generation shard {name!r} has changed"
                )
        verified[name] = snapshot
    return verified


def _publish_generation(staged, destination, fingerprints, chunk_bytes):
    if not os.path.lexists(destination):
        try:
            os.rename(staged, destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
        else:
            return {
                name: snapshot for name, (_, snapshot) in fingerprints.items()
            }
    return _existing_generation(destination, fingerprints, chunk_bytes)


def _commit_index(output, parent, generation):
    if not _supports_relative_files() or os.rename not in os.supports_dir_fd:
        output.commit()
        return
    descriptor = parent._open_root()
    try:
        generated = os.stat(
            generation.path.name, dir_fd=descriptor, follow_symlinks=False
        )
        _check_directory(generated)
        if _identity(generated) != generation.identity:
            raise IntegrityError(
                "Safetensors shard generation changed before publication"
            )
        output.file.flush()
        os.fsync(output.file.fileno())
        staged = os.stat(
            output.stage.name, dir_fd=descriptor, follow_symlinks=False
        )
        _check_file(staged)
        if _identity(staged) != _identity(os.fstat(output.file.fileno())):
            raise IntegrityError(
                "Safetensors staged index changed before publication"
            )
        output.file.close()
        os.replace(
            output.stage.name,
            output.path.name,
            src_dir_fd=descriptor,
            dst_dir_fd=descriptor,
        )
        output.committed = True
    finally:
        os.close(descriptor)


class _ShardExport:
    def __init__(self, reader, resources):
        self._reader = reader
        self._resources = resources
        self._current = None
        self._archive = None

    @property
    def state_metadata(self):
        return self._reader.state_metadata

    def __iter__(self):
        return iter(self._reader)

    def __contains__(self, name):
        return name in self._reader

    def info(self, name):
        return self._reader.info(name)

    def iter_bytes(self, name, *, chunk_bytes):
        filename = self.info(name).shard
        if filename != self._current:
            self._resources.close()
            self._archive = self._resources.enter_context(
                self._reader._open(filename)
            )
            self._current = filename
        yield from self._archive.iter_bytes(name, chunk_bytes=chunk_bytes)


@contextmanager
def _export_source(source, index, key, plaintext_output, expected_index_sha256):
    if isinstance(source, ShardedArchiveReader):
        if expected_index_sha256 is not None:
            raise ValueError("An index pin requires a single native archive")
        if key is not None:
            raise ValueError(
                "An open shard reader already has its source encryption key"
            )
        with source._lock, ExitStack() as shards:
            if source._closed:
                raise ValueError("Sharded archive reader is closed")
            _check_plaintext_output(source._key, plaintext_output)
            check = partial(_check_shard_destination, source, index)
            check()
            yield _ShardExport(source, shards), check
        return

    with _archive_export_source(
        source, key, plaintext_output, expected_index_sha256, destination=index
    ) as opened:
        yield opened


def export_safetensors_index(
    source,
    index,
    *,
    max_shard_bytes,
    names=None,
    source_encryption_key=None,
    plaintext_output=False,
    metadata=None,
    chunk_bytes=CHUNK_BYTES,
    expected_index_sha256=None,
):
    """Publish a Safetensors index and shards from a native path or reader."""
    chunk_bytes = _chunk_size(chunk_bytes)
    budget = _positive_integer(max_shard_bytes, "Safetensors shard byte budget")
    if budget > MAX_OFFSET:
        raise ValueError(
            "Safetensors shard byte budget exceeds the signed file length limit"
        )
    index = Path(index)
    output_directory = _CheckpointDirectory(index.parent.resolve(strict=True))
    index_target = output_directory.path / index.name
    with ExitStack() as inputs:
        reader, check_source = inputs.enter_context(
            _export_source(
                source,
                index,
                source_encryption_key,
                plaintext_output,
                expected_index_sha256,
            )
        )
        selected, strings = _export_selection(reader, names, metadata)
        strings = {"format": "pt", **(strings or {})}
        groups = _shard_groups(reader, selected, budget)
        with tempfile.TemporaryDirectory(
            dir=output_directory.path, prefix=".torcharchive-safetensors-"
        ) as stage_path:
            stage = Path(stage_path)
            fingerprints, files = {}, {}
            total_headers = 0
            for ordinal, group in enumerate(groups, start=1):
                name = f"model-{ordinal:05d}-of-{len(groups):05d}.safetensors"
                path = stage / name
                header = _output_header(reader, group, strings)
                total_headers += 8 + len(header)
                if total_headers > _MAX_TOTAL_HEADERS:
                    raise ArchiveError(
                        "Combined Safetensors headers exceed their size limit"
                    )
                with path.open("xb") as output:
                    _write_checkpoint(
                        output, reader, group, header, chunk_bytes
                    )
                    output.flush()
                    os.fsync(output.fileno())
                fingerprints[name] = _verify_written_shard(
                    path, reader, group, strings, chunk_bytes
                )
                files.update((key, name) for key in group)
            digest = hashlib.sha256()
            for fingerprint, _ in fingerprints.values():
                digest.update(bytes.fromhex(fingerprint))
            generation = f"model-shards-{digest.hexdigest()}"
            manifest = (
                json.dumps(
                    {
                        "metadata": {
                            "total_size": sum(
                                reader.info(name).nbytes for name in selected
                            )
                        },
                        "weight_map": {
                            key: f"{generation}/{filename}"
                            for key, filename in files.items()
                        },
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )
            if len(manifest) > MAX_INDEX_BYTES:
                raise ArchiveError(
                    "Safetensors output index exceeds its size limit"
                )
            check_source()
            inputs.close()
            _sync_directory(stage)
            output_directory._check_root()
            if index.parent.resolve(strict=True) != output_directory.path:
                raise IntegrityError(
                    "Safetensors index directory changed during export"
                )
            published = output_directory.path / generation
            snapshots = _publish_generation(
                stage, published, fingerprints, chunk_bytes
            )
            _sync_directory(output_directory.path)
            with _AtomicFile(index_target) as output:
                _write(output.file, manifest)
                directory = _CheckpointDirectory(published)
                for name, snapshot in snapshots.items():
                    with _require_member(directory, (name,), snapshot):
                        pass
                output_directory._check_root()
                if index.parent.resolve(strict=True) != output_directory.path:
                    raise IntegrityError(
                        "Safetensors index directory changed during export"
                    )
                _commit_index(output, output_directory, directory)
    return index
