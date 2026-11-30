"""Atomically published collections of independently indexed tensor archives."""

import copy
import errno
import hashlib
import heapq
import json
import os
import re
import shutil
import stat
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path

from ._archive_encode import _TensorEncoding
from ._module_select import _signature
from ._module_select import load_into_module as _load_into_module
from ._ordered_payloads import check_worker_count
from ._prefetch import MAX_PREFETCH_WORKERS
from ._shard_prefetch import iter_prefetched_shards, visit_prefetched_shards
from ._tensor_out import read_into as _read_into
from ._tensor_out import read_into_many as _read_into_many
from .archive import (
    CHUNK_BYTES,
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveReader,
    ArchiveWriter,
    _append_state_pairs,
    _archive_read_limits,
    _encrypted_archive,
    _index_digest,
    _numpy_destination,
    _numpy_destinations,
    _positive_integer,
    _restore_targets,
    _restore_values,
    _separate_paths,
    _state_dict_selection,
    _state_tensor_codecs,
    _tensor_layout,
    _trackable_cpu_tensor,
    _write,
)
from .format import (
    CODECS,
    ENCRYPTED_MAGIC,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    _finite_float,
    _integer,
    _no_duplicate_fields,
    _reject_constant,
    check_name,
    encode_index,
    state_metadata,
    tensor_nbytes,
)

_FORMAT = "torcharchive-shards"
_VERSION = 1
_PREFIX = ".torcharchive-shards-"
_DIRECTORY = re.compile(r"\.torcharchive-shards-[a-z0-9_]{8}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MANIFEST_FIELDS = frozenset(
    {
        "format",
        "version",
        "directory",
        "encrypted",
        "max_shard_bytes",
        "state_metadata",
        "shards",
    }
)
_SHARD_FIELDS = frozenset({"file", "size", "sha256", "tensors"})
_SHARD_TENSOR_FIELDS = frozenset(
    {"name", "dtype", "shape", "nbytes", "sha256"}
)


class ShardPublicationCancelled(ArchiveError):
    """A sharded archive was cancelled before its manifest was published."""


@dataclass(frozen=True, slots=True)
class ShardTensorInfo:
    """Expected tensor identity and its shard in the checkpoint manifest."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    sha256: str
    shard: str


@dataclass(frozen=True, slots=True)
class _Shard:
    file: str
    size: int
    sha256: str
    tensors: tuple[ShardTensorInfo, ...]


def _cancel_if_requested(cancel):
    if cancel is not None and cancel.is_set():
        raise ShardPublicationCancelled(
            "Sharded archive publication was cancelled"
        )


def _validate_cancel(cancel):
    if cancel is not None and not callable(getattr(cancel, "is_set", None)):
        raise TypeError(
            "Shard cancellation requires an event with an is_set method"
        )
    _cancel_if_requested(cancel)


def _filename(number, encrypted):
    return f"shard-{number:05d}.{'tze' if encrypted else 'tza'}"


def _sha256(value):
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ArchiveError("Invalid SHA-256 in shard manifest")
    return value


def _regular_file(path, *, directory_fd=None, label="Sharded archives"):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    options = {} if directory_fd is None else {"dir_fd": directory_fd}
    initial = os.stat(path, follow_symlinks=False, **options)
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError(f"{label} require regular files")
    descriptor = os.open(path, flags, **options)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ArchiveError(f"{label} require regular files")
        if _identity(metadata) != _identity(initial):
            raise IntegrityError("Shard archive file changed during open")
        return os.fdopen(descriptor, "rb"), metadata
    except BaseException:
        with suppress(OSError):
            os.close(descriptor)
        raise


def _identity(metadata):
    return metadata.st_dev, metadata.st_ino


def _revision(metadata):
    return (
        _identity(metadata),
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _assert_unchanged(file, initial, message):
    if _revision(os.fstat(file.fileno())) != _revision(initial):
        raise IntegrityError(message)


class _ShardDirectory:
    """Keep a stable directory handle for independent safe shard opens."""

    def __init__(self, path):
        self.path = path
        self._descriptor = None
        metadata = path.lstat()
        if not stat.S_ISDIR(metadata.st_mode):
            raise ArchiveError("Shard manifest requires a real shard directory")
        self._identity = _identity(metadata)
        if os.open in os.supports_dir_fd and hasattr(os, "O_DIRECTORY"):
            flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(path, flags)
            if _identity(os.fstat(descriptor)) != self._identity:
                os.close(descriptor)
                raise IntegrityError("Shard directory changed during open")
            self._descriptor = descriptor

    def open(self, name):
        if self._descriptor is not None:
            return _regular_file(name, directory_fd=self._descriptor)
        metadata = self.path.lstat()
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or _identity(metadata) != self._identity
        ):
            raise IntegrityError("Shard directory changed since it was opened")
        file, info = _regular_file(self.path / name)
        try:
            if _identity(self.path.lstat()) != self._identity:
                raise IntegrityError("Shard directory changed during file open")
        except BaseException:
            file.close()
            raise
        return file, info

    def close(self):
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None

    def __del__(self):
        with suppress(OSError):
            self.close()


def _file_digest(file, metadata, cancel=None):
    digest = hashlib.sha256()
    remaining = metadata.st_size
    with memoryview(bytearray(min(remaining, CHUNK_BYTES))) as buffer:
        while remaining:
            _cancel_if_requested(cancel)
            width = min(remaining, CHUNK_BYTES)
            with buffer[:width] as block:
                if file.readinto(block) != width:
                    raise IntegrityError("Truncated shard file")
                digest.update(block)
            remaining -= width
    _assert_unchanged(
        file, metadata, "Shard changed during SHA-256 verification"
    )
    return digest.hexdigest()


def _decode_manifest(data, encrypted):
    try:
        raw = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicate_fields,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ArchiveError(f"Invalid shard manifest: {error}") from error
    if not isinstance(raw, dict) or raw.keys() != _MANIFEST_FIELDS:
        raise ArchiveError("Invalid shard manifest fields")
    if (
        raw["format"] != _FORMAT
        or type(raw["version"]) is not int
        or raw["version"] != _VERSION
    ):
        raise ArchiveError("Unsupported shard manifest format or version")
    if raw["encrypted"] is not encrypted:
        raise ArchiveError(
            "Shard manifest encryption flag disagrees with its framing"
        )
    directory, limit = raw["directory"], raw["max_shard_bytes"]
    if (
        not isinstance(directory, str)
        or _DIRECTORY.fullmatch(directory) is None
    ):
        raise ArchiveError("Unsafe shard directory name")
    if type(limit) is not int or not 0 < limit <= MAX_OFFSET:
        raise ArchiveError("Invalid shard byte budget")
    if not isinstance(raw["shards"], list):
        raise ArchiveError("Shard manifest entries must be a list")

    shards, seen = {}, set()
    sha256_pattern = _SHA256.fullmatch
    previous_bytes = None
    for number, item in enumerate(raw["shards"], start=1):
        if not isinstance(item, dict) or item.keys() != _SHARD_FIELDS:
            raise ArchiveError("Invalid shard entry fields")
        filename = item["file"]
        if filename != _filename(number, encrypted):
            raise ArchiveError(
                "Shard file names must match their declared ordering"
            )
        size = item["size"]
        if type(size) is not int or not 0 < size <= MAX_OFFSET:
            raise ArchiveError("Invalid shard file size")
        if not isinstance(item["tensors"], list) or not item["tensors"]:
            raise ArchiveError("Each shard must declare a nonempty tensor list")

        tensors = []
        for item_tensor in item["tensors"]:
            if (
                not isinstance(item_tensor, dict)
                or item_tensor.keys() != _SHARD_TENSOR_FIELDS
            ):
                raise ArchiveError("Invalid shard tensor entry fields")
            name = item_tensor["name"]
            if not isinstance(name, str) or not name or "\0" in name:
                raise ArchiveError(
                    "Tensor names must be nonempty strings without NUL characters"
                )
            if name in seen:
                raise ArchiveError(
                    f"Duplicate tensor name {name!r} in shard manifest"
                )
            seen.add(name)
            dtype, shape = item_tensor["dtype"], item_tensor["shape"]
            nbytes = tensor_nbytes(dtype, shape)
            if (
                type(item_tensor["nbytes"]) is not int
                or nbytes != item_tensor["nbytes"]
            ):
                raise ArchiveError(
                    f"Shard tensor length disagrees with shape for {name!r}"
                )
            sha = item_tensor["sha256"]
            if not isinstance(sha, str) or sha256_pattern(sha) is None:
                raise ArchiveError("Invalid SHA-256 in shard manifest")
            tensors.append(
                ShardTensorInfo(
                    name,
                    dtype,
                    tuple(shape),
                    nbytes,
                    sha,
                    filename,
                )
            )
        total = sum(tensor.nbytes for tensor in tensors)
        if total > limit or (
            previous_bytes is not None
            and previous_bytes + tensors[0].nbytes <= limit
        ):
            raise ArchiveError(
                "Shard tensor placement disagrees with the byte budget"
            )
        previous_bytes = total
        sha = item["sha256"]
        if not isinstance(sha, str) or sha256_pattern(sha) is None:
            raise ArchiveError("Invalid SHA-256 in shard manifest")
        shards[filename] = _Shard(filename, size, sha, tuple(tensors))
    return directory, state_metadata(raw["state_metadata"]), shards


@contextmanager
def _read_manifest(
    file, key, *, expected_sha256=None, expected_logical_sha256=None
):
    with ExitStack() as cleanup:
        physical_size = file.seek(0, os.SEEK_END)
        file.seek(0)
        prefix = file.read(min(physical_size, len(ENCRYPTED_MAGIC)))
        encrypted = prefix == ENCRYPTED_MAGIC
        if encrypted != (key is not None):
            raise ArchiveError(
                "Shard manifest encryption requires the matching key option"
            )
        if encrypted:
            encrypted_archive = _encrypted_archive()
            if expected_sha256 is not None:
                if physical_size > encrypted_archive._physical_size(
                    MAX_INDEX_BYTES
                ):
                    raise ArchiveError("Shard manifest exceeds its size limit")
                digest = hashlib.sha256()
                file.seek(0)
                for offset in range(0, physical_size, CHUNK_BYTES):
                    width = min(CHUNK_BYTES, physical_size - offset)
                    block = file.read(width)
                    if len(block) != width:
                        raise IntegrityError(
                            "Truncated encrypted shard manifest"
                        )
                    digest.update(block)
                if digest.hexdigest() != expected_sha256:
                    raise IntegrityError(
                        "Shard manifest SHA-256 does not match its trusted fingerprint"
                    )
            file.seek(0)
            reader = cleanup.enter_context(
                closing(encrypted_archive.EncryptedReader(file, key))
            )
            size = reader.seek(0, os.SEEK_END)
            if size > MAX_INDEX_BYTES:
                raise ArchiveError("Shard manifest exceeds its size limit")
            reader.seek(0)
            data = reader.read(size)
        else:
            size = physical_size
            if size > MAX_INDEX_BYTES:
                raise ArchiveError("Shard manifest exceeds its size limit")
            data = prefix + file.read(size - len(prefix))
        if len(data) != size:
            raise ArchiveError("Truncated shard manifest")
        if (
            not encrypted
            and expected_sha256 is not None
            and (hashlib.sha256(data).hexdigest() != expected_sha256)
        ):
            raise IntegrityError(
                "Shard manifest SHA-256 does not match its trusted fingerprint"
            )
        if (
            expected_logical_sha256 is not None
            and hashlib.sha256(data).hexdigest() != expected_logical_sha256
        ):
            raise IntegrityError(
                "Staged shard manifest SHA-256 verification failed"
            )
        yield _decode_manifest(data, encrypted)


def _manifest(path, key, *, expected_sha256=None):
    file, metadata = _regular_file(path)
    with (
        file,
        _read_manifest(file, key, expected_sha256=expected_sha256) as manifest,
    ):
        _assert_unchanged(file, metadata, "Shard manifest changed during read")
        return manifest


def _tensor_signature(info):
    return info.dtype, info.shape, info.nbytes, info.sha256


class _VerifiedShardRevisions:
    """Reuse physical verification only for the same opened file revision."""

    def __init__(self, limit=32):
        self.limit = limit
        self.revisions = OrderedDict()
        self.lock = threading.Lock()

    def contains(self, name, revision):
        with self.lock:
            if self.revisions.get(name) != revision:
                return False
            self.revisions.move_to_end(name)
            return True

    def remember(self, name, revision):
        with self.lock:
            self.revisions[name] = revision
            self.revisions.move_to_end(name)
            if len(self.revisions) > self.limit:
                self.revisions.popitem(last=False)


@contextmanager
def _admitted_shard(directory, shard, cancel=None, *, verified_revisions=None):
    _cancel_if_requested(cancel)
    file, metadata = directory.open(shard.file)
    with file:
        error = f"Shard file {shard.file!r} failed size or SHA-256 verification"
        if metadata.st_size != shard.size:
            raise IntegrityError(error)
        revision = _revision(metadata)
        cached = verified_revisions is not None and verified_revisions.contains(
            shard.file, revision
        )
        if not cached:
            if _file_digest(file, metadata, cancel) != shard.sha256:
                raise IntegrityError(error)
            if verified_revisions is not None:
                verified_revisions.remember(shard.file, revision)
        yield file, metadata


def _check_shard_index(reader, shard):
    if reader.state_metadata is not None:
        raise IntegrityError(
            f"Shard file {shard.file!r} contains unexpected module metadata"
        )
    if tuple(reader) != tuple(tensor.name for tensor in shard.tensors):
        raise IntegrityError(
            f"Shard file {shard.file!r} contains a different tensor order"
        )
    for expected in shard.tensors:
        actual = reader.info(expected.name)
        if _tensor_signature(actual) != _tensor_signature(expected):
            raise IntegrityError(
                f"Shard tensor {expected.name!r} disagrees with its manifest"
            )


@contextmanager
def _read_shard(file, metadata, shard, key, max_tensor_bytes):
    _assert_unchanged(
        file,
        metadata,
        f"Shard file {shard.file!r} changed after SHA-256 verification",
    )
    file.seek(0)
    with ArchiveReader._from_stream(file, key) as reader:
        _check_shard_index(reader, shard)
        reader._max_tensor_bytes = max_tensor_bytes
        yield reader
        _assert_unchanged(
            file,
            metadata,
            f"Shard file {shard.file!r} changed during read",
        )


@contextmanager
def _verified_shard(
    directory, shard, key, max_tensor_bytes, cancel=None, **admission
):
    with _admitted_shard(directory, shard, cancel, **admission) as (
        file,
        metadata,
    ):
        with _read_shard(
            file, metadata, shard, key, max_tensor_bytes
        ) as reader:
            yield reader


class ShardedArchiveReader(Mapping):
    """Read verified shards and optionally prefetch shards for module loading."""

    def __init__(
        self,
        manifest,
        *,
        encryption_key=None,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        prefetch_workers=1,
        expected_manifest_sha256=None,
        cache_verified_shards=False,
    ):
        if type(cache_verified_shards) is not bool:
            raise TypeError("cache_verified_shards must be a boolean")
        self._admission_options = (
            {"verified_revisions": _VerifiedShardRevisions()}
            if cache_verified_shards
            else {}
        )
        self._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        self._prefetch_workers = _positive_integer(
            prefetch_workers, "Prefetch worker count"
        )
        if self._prefetch_workers > MAX_PREFETCH_WORKERS:
            raise ValueError(
                f"Prefetch supports at most {MAX_PREFETCH_WORKERS} workers"
            )
        path = Path(manifest)
        self._manifest_path = path
        if expected_manifest_sha256 is not None:
            _sha256(expected_manifest_sha256)
        directory, self._metadata, self._shards = _manifest(
            path, encryption_key, expected_sha256=expected_manifest_sha256
        )
        self._entries = {
            tensor.name: tensor
            for shard in self._shards.values()
            for tensor in shard.tensors
        }
        self._key = encryption_key
        self._directory = _ShardDirectory(path.parent / directory)
        self._lock = threading.RLock()
        self._closed = False
        self._open_archives = {}
        self._prefetched_streams = set()

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __contains__(self, name):
        return name in self._entries

    def __getitem__(self, name):
        return self.read(name)

    def info(self, name):
        """Return the tensor's expected metadata and shard name."""
        return self._entries[name]

    def index_summary(self, *, largest=5):
        """Count decoded tensor bytes and shard file sizes from the manifest."""
        if type(largest) is not int or largest < 0:
            raise ValueError("largest must be a nonnegative integer")

        tensors = 0
        nbytes_total = 0
        by_dtype = {}
        for info in self._entries.values():
            nbytes = info.nbytes
            tensors += 1
            nbytes_total += nbytes
            dtype = by_dtype.get(info.dtype)
            if dtype is None:
                dtype = by_dtype[info.dtype] = [0, 0]
            dtype[0] += 1
            dtype[1] += nbytes
        top = (
            heapq.nsmallest(
                largest,
                self._entries.values(),
                key=lambda item: (-item.nbytes, item.name),
            )
            if largest
            else ()
        )
        return {
            "tensors": tensors,
            "nbytes": nbytes_total,
            "shards": len(self._shards),
            "shard_file_bytes": sum(shard.size for shard in self._shards.values()),
            "by_dtype": {
                name: {"tensors": values[0], "nbytes": values[1]}
                for name, values in by_dtype.items()
            },
            "largest": [
                {
                    "name": info.name,
                    "dtype": info.dtype,
                    "nbytes": info.nbytes,
                    "shard": info.shard,
                }
                for info in top
            ],
        }

    @property
    def state_metadata(self):
        return copy.deepcopy(self._metadata)

    @property
    def _encrypted(self):
        return self._key is not None

    @property
    def shard_files(self):
        return tuple(
            self._directory.path / filename for filename in self._shards
        )

    @contextmanager
    def _open(self, filename, *, cancel=None):
        with ExitStack() as resources:
            with self._lock:
                if self._closed:
                    raise ValueError("Sharded archive reader is closed")
                archive = resources.enter_context(
                    _verified_shard(
                        self._directory,
                        self._shards[filename],
                        self._key,
                        self._max_tensor_bytes,
                        cancel,
                        **self._admission_options,
                    )
                )
                self._open_archives[id(archive)] = archive
            try:
                yield archive
            finally:
                with self._lock:
                    self._open_archives.pop(id(archive), None)

    def read(self, name):
        """Materialize one verified tensor on CPU."""
        with self._open(self.info(name).shard) as archive:
            return archive.read(name)

    def read_numpy_into(self, name, destination, *, allow_opaque=False):
        """Verify a selected sharded tensor and fill an existing NumPy array.

        The destination must be independent and exclusively writable. Discard
        or refill the output after a payload failure.
        """
        info = self.info(name)
        raw, swap_lane = _numpy_destination(
            info, destination, allow_opaque=allow_opaque
        )
        with self._open(info.shard) as archive:
            archive._read_numpy_data(archive.info(name), raw, swap_lane)
        return destination

    def read_numpy_into_many(self, destinations, *, allow_opaque=False):
        """Verify admitted shards and fill disjoint caller-owned NumPy arrays."""
        with self._lock:
            if self._closed:
                raise ValueError("Sharded archive reader is closed")
            targets = _numpy_destinations(
                self, destinations, allow_opaque=allow_opaque
            )

            def fill(archive, name):
                archive._read_numpy_data(archive.info(name), *targets[name])

            ordered = tuple(name for name in self if name in targets)
            self._visit_module_payloads(ordered, fill)
        return destinations

    def map_numpy(self, name, *, allow_opaque=False, max_mapping_bytes=None):
        """Verify and map one tensor in an immutable local raw shard."""
        return self.map_numpy_many(
            (name,),
            allow_opaque=allow_opaque,
            max_shard_mapping_bytes=max_mapping_bytes,
        )[name]

    def map_numpy_many(
        self,
        names=None,
        *,
        allow_opaque=False,
        max_shard_mapping_bytes=None,
        max_total_mapping_bytes=None,
    ):
        """Return read-only arrays, sharing one admitted mapping per local shard.

        Use a byte limit per shard or across all selected mappings. Keep
        backing shard files unchanged while using any of the arrays.
        """
        if not isinstance(allow_opaque, bool):
            raise TypeError("allow_opaque must be a boolean")
        if max_shard_mapping_bytes is not None:
            _integer(max_shard_mapping_bytes, "Shard mapping byte limit")
        return self._map_local_shards(
            names,
            partial(
                ArchiveReader.map_numpy_many,
                allow_opaque=allow_opaque,
                max_mapping_bytes=max_shard_mapping_bytes,
            ),
            max_total_mapping_bytes=max_total_mapping_bytes,
        )

    def map_tensor(self, name, *, max_mapping_bytes=None):
        """Return a CPU tensor backed by a private mapping of its local shard."""
        return self.map_state_dict(
            (name,), max_shard_mapping_bytes=max_mapping_bytes
        )[name]

    def map_state_dict(
        self,
        names=None,
        *,
        max_shard_mapping_bytes=None,
        max_total_mapping_bytes=None,
    ):
        """Map selected local raw shards into a copy-on-write CPU state dictionary."""
        if max_shard_mapping_bytes is not None:
            _integer(max_shard_mapping_bytes, "Shard mapping byte limit")
        result = OrderedDict(
            self._map_local_shards(
                names,
                partial(
                    ArchiveReader.map_state_dict,
                    max_mapping_bytes=max_shard_mapping_bytes,
                ),
                max_total_mapping_bytes=max_total_mapping_bytes,
            )
        )
        if self._metadata is not None:
            result._metadata = self.state_metadata
        return result

    def hydrate_mapped_module(
        self,
        module,
        *,
        max_shard_mapping_bytes=None,
        max_total_mapping_bytes=None,
    ):
        """Hydrate a tied meta model from private mappings of local shards."""
        from ._module import hydrate_mapped_module

        return hydrate_mapped_module(
            self,
            module,
            partial(
                self.map_state_dict,
                max_shard_mapping_bytes=max_shard_mapping_bytes,
                max_total_mapping_bytes=max_total_mapping_bytes,
            ),
        )

    def _map_local_shards(self, names, map_shard, *, max_total_mapping_bytes):
        from ._mapped_numpy import _reserve_mapping_bytes, mapping_selection

        remaining = max_total_mapping_bytes
        if remaining is not None:
            remaining = _integer(remaining, "Total mapping byte limit")

        with self._lock:
            if self._closed:
                raise ValueError("Sharded archive reader is closed")
            if self._manifest_path is None:
                raise ArchiveError("Tensor mapping requires local shard files")
            if self._encrypted:
                raise ArchiveError(
                    "Tensor mapping requires unencrypted raw tensors"
                )
            selected = mapping_selection(self, names)
            grouped = {}
            for info in selected.values():
                grouped.setdefault(info.shard, []).append(info.name)
            arrays = {}
            try:
                for filename, group in grouped.items():
                    with self._open(filename) as archive:
                        remaining = _reserve_mapping_bytes(
                            remaining, (archive.info(name) for name in group)
                        )
                        arrays.update(map_shard(archive, group))
            except BaseException:
                arrays.clear()
                raise
            return {name: arrays[name] for name in selected}

    def read_into(
        self,
        name,
        destination,
        *,
        transactional=True,
        dtype_policy="exact",
        journal_dir=None,
        max_journal_bytes=None,
    ):
        """Verify a selected sharded tensor before filling an existing CPU tensor."""
        with self._lock:
            if self._closed:
                raise ValueError("Sharded archive reader is closed")
            return _read_into(
                self,
                name,
                destination,
                transactional=transactional,
                dtype_policy=dtype_policy,
                journal_dir=journal_dir,
                max_journal_bytes=max_journal_bytes,
            )

    def read_into_many(
        self,
        destinations,
        *,
        transactional=True,
        dtype_policy="exact",
        journal_dir=None,
        max_journal_bytes=None,
        stage_payloads=True,
    ):
        """Stage batches across selected shards before filling CPU buffers."""

        def visit_payloads(names, visit):
            ordered = sorted(names, key=lambda name: self.info(name).shard)
            self._visit_module_payloads(ordered, visit)

        with self._lock:
            if self._closed:
                raise ValueError("Sharded archive reader is closed")
            return _read_into_many(
                self,
                destinations,
                transactional=transactional,
                dtype_policy=dtype_policy,
                journal_dir=journal_dir,
                max_journal_bytes=max_journal_bytes,
                stage_payloads=stage_payloads,
                visit_payloads=visit_payloads,
                allow_raw=True,
            )

    def iter_bytes(self, name, *, chunk_bytes=CHUNK_BYTES):
        """Stream a tensor directly from its verified shard."""
        with self._open(self.info(name).shard) as archive:
            yield from archive.iter_bytes(name, chunk_bytes=chunk_bytes)

    def iter_tensors(
        self, names=None, *, prefetch_workers=1, shard_prefetch_workers=1
    ):
        """Yield verified CPU tensors in the requested order across selected shards."""
        return self._iter_selected(
            names,
            prefetch_workers,
            shard_prefetch_workers,
            ArchiveReader.iter_tensors,
        )

    def iter_numpy_arrays(
        self,
        names=None,
        *,
        prefetch_workers=1,
        shard_prefetch_workers=1,
        allow_opaque=False,
    ):
        """Yield verified NumPy arrays directly from selected shards."""
        if not isinstance(allow_opaque, bool):
            raise TypeError("allow_opaque must be a boolean")
        return self._iter_selected(
            names,
            prefetch_workers,
            shard_prefetch_workers,
            partial(ArchiveReader.iter_numpy_arrays, allow_opaque=allow_opaque),
        )

    def _iter_selected(
        self, names, prefetch_workers, shard_prefetch_workers, read
    ):
        workers, _ = _archive_read_limits(prefetch_workers, MAX_INDEX_BYTES)
        shard_workers, _ = _archive_read_limits(
            shard_prefetch_workers, MAX_INDEX_BYTES
        )
        with self._lock:
            if self._closed:
                raise ValueError("Sharded archive reader is closed")
            if shard_workers > 1 and self._manifest_path is None:
                raise ValueError(
                    "Shard stream admission prefetch requires local shards"
                )
            selected = _merge_names(self, names, None)
        groups = self._groups(info.name for info in selected)
        if shard_workers > 1 and selected:
            yield from self._iter_prefetched(
                groups, workers, shard_workers, read
            )
            return
        for filename, group in groups:
            with self._open(filename) as archive:
                yield from read(archive, group, prefetch_workers=workers)

    def _admit(self, filename, *, cancel):
        return _admitted_shard(
            self._directory,
            self._shards[filename],
            cancel,
            **self._admission_options,
        )

    def _iter_prefetched(self, groups, workers, shard_workers, read):
        with ExitStack() as resources:
            with self._lock:
                if self._closed:
                    raise ValueError("Sharded archive reader is closed")
                admitted = resources.enter_context(
                    closing(
                        iter_prefetched_shards(
                            groups, self._admit, shard_workers
                        )
                    )
                )
                active = resources.enter_context(ExitStack())
                self._prefetched_streams.add(resources)
            try:
                while True:
                    with active:
                        with self._lock:
                            if self._closed:
                                raise ValueError(
                                    "Sharded archive reader is closed"
                                )
                            ready = next(admitted, None)
                            if ready is None:
                                return
                            filename, (file, metadata), names = ready
                            archive = active.enter_context(
                                _read_shard(
                                    file,
                                    metadata,
                                    self._shards[filename],
                                    self._key,
                                    self._max_tensor_bytes,
                                )
                            )
                        yield from read(
                            archive, names, prefetch_workers=workers
                        )
            finally:
                with self._lock:
                    self._prefetched_streams.discard(resources)
                    resources.close()

    def _groups(self, names):
        if isinstance(names, str):
            names = (names,)
        return groupby(
            self if names is None else names,
            key=lambda name: self.info(name).shard,
        )

    def verify(self, names=None):
        """Verify the selected tensors without materializing them."""
        for filename, group in self._groups(names):
            with self._open(filename) as archive:
                archive.verify(group)

    def restore_module(self, module, *, streaming=False):
        """Verify all shards, then restore existing registered CPU state."""
        with self._lock:
            if self._closed:
                raise ValueError("Sharded archive reader is closed")
            targets = _restore_targets(self, module, streaming=streaming)
            self.verify()
            for filename, group in self._groups(None):
                with self._open(filename) as archive:
                    _restore_values(
                        archive, targets, group, streaming=streaming
                    )

    def verify_module(
        self, module, *, names=None, prefixes=None, verify_payloads=True
    ):
        """Compare registered CPU model state and verify selected payloads."""
        from .module_verification import verify_module

        return verify_module(
            self,
            module,
            names=names,
            prefixes=prefixes,
            verify_payloads=verify_payloads,
        )

    def load_state_dict(self, names=None, *, max_selection_bytes=None):
        """Load tensors and module metadata with an optional total byte limit."""
        selected = _state_dict_selection(self, names, max_selection_bytes)
        state = OrderedDict()
        for filename, group in self._groups(selected):
            with self._open(filename) as archive:
                state.update(archive.load_state_dict(group))
        if self._metadata is not None:
            state._metadata = self.state_metadata
        return state

    def _visit_module_payloads(self, names, visit, *, decode_workers=1):
        # The caller groups names by shard so each admitted shard opens once.
        groups = self._groups(names)
        if self._prefetch_workers > 1 and names:

            def consume(filename, source, group):
                file, metadata = source
                shard = self._shards[filename]
                with _read_shard(
                    file, metadata, shard, self._key, self._max_tensor_bytes
                ) as archive:
                    archive._visit_module_payloads(
                        group, visit, decode_workers=decode_workers
                    )

            visit_prefetched_shards(
                groups, self._admit, consume, self._prefetch_workers
            )
            return
        for filename, group in groups:
            with self._open(filename) as archive:
                archive._visit_module_payloads(
                    group, visit, decode_workers=decode_workers
                )

    def load_into_module(
        self,
        module,
        *,
        names=None,
        prefixes=None,
        dtype_policy="exact",
        device=None,
        device_map=None,
        cuda_staging_buffers=0,
        decode_workers=1,
        journal_dir=None,
        max_journal_bytes=None,
    ):
        """Load selected existing or meta state after verifying its shards."""
        with self._lock:
            if self._closed:
                raise ValueError("Sharded archive reader is closed")
            return _load_into_module(
                self,
                module,
                names=names,
                prefixes=prefixes,
                dtype_policy=dtype_policy,
                device=device,
                device_map=device_map,
                cuda_staging_buffers=cuda_staging_buffers,
                journal_dir=journal_dir,
                max_journal_bytes=max_journal_bytes,
                decode_workers=decode_workers,
                visit_payloads=self._visit_module_payloads,
            )

    def close(self):
        with self._lock, ExitStack() as resources:
            self._closed = True
            resources.callback(self._directory.close)
            for archive in self._open_archives.values():
                resources.callback(archive.close)
            self._open_archives.clear()
            for stream in self._prefetched_streams:
                resources.callback(stream.close)
            self._prefetched_streams.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def _pack(archive, names, budget, cancel):
    if isinstance(names, str):
        names = (names,)
    selected = archive if names is None else names

    def records():
        for name in selected:
            _cancel_if_requested(cancel)
            yield archive.info(name)

    return _pack_records(records(), budget, cancel)


def _pack_records(records, budget, cancel):
    groups, current, used, seen = [], [], 0, set()
    for info in records:
        _cancel_if_requested(cancel)
        name = info.name
        if name in seen:
            raise ArchiveError(f"Tensor {name!r} was selected more than once")
        seen.add(name)
        if info.nbytes > budget:
            raise ArchiveError(f"Tensor {name!r} exceeds the shard byte budget")
        if current and used + info.nbytes > budget:
            groups.append(current)
            current, used = [], 0
        current.append(info)
        used += info.nbytes
    if current:
        groups.append(current)
    return groups


def _chunks(archive, name, cancel, chunk_bytes=CHUNK_BYTES, *, verify=False):
    for chunk in archive.iter_bytes(
        name, chunk_bytes=chunk_bytes, verify=verify
    ):
        _cancel_if_requested(cancel)
        yield chunk


def _copy_tensor(
    writer, archive, info, cancel, chunk_bytes=CHUNK_BYTES, *, preserve=False
):
    _cancel_if_requested(cancel)
    if preserve:
        if not isinstance(archive, ArchiveReader):
            archive = archive._native_tensor_source(info.name)
        info = archive.info(info.name)
        with closing(
            archive._stored_chunks(info, chunk_bytes, archive._read_at)
        ) as stored:
            writer._copy_stored_encoding(
                info,
                stored,
                check_cancel=(
                    partial(_cancel_if_requested, cancel)
                    if cancel is not None
                    else None
                ),
            )
        return
    writer._check_entry(info.name)
    writer._append(
        info.name,
        info.dtype,
        info.shape,
        info.nbytes,
        _chunks(archive, info.name, cancel, chunk_bytes),
        expected_sha256=info.sha256,
    )


def _write_shard(path, archive, inputs, compression, key, cancel):
    preserve = compression == "preserve"
    with ArchiveWriter(
        path, compression="raw" if preserve else compression, encryption_key=key
    ) as writer:
        _cancel_if_requested(cancel)
        if isinstance(archive, ArchiveReader):
            records = {info.name: info for info in inputs}

            def append(name):
                _copy_tensor(
                    writer, archive, records[name], cancel, preserve=preserve
                )

            archive._visit_payloads(records, append)
        else:
            for info in inputs:
                _copy_tensor(writer, archive, info, cancel, preserve=preserve)
    return _verify_written_shard(path, inputs, key, cancel)


def _verify_written_shard(path, inputs, key, cancel):
    file, metadata = _regular_file(path)
    with file:
        digest = _file_digest(file, metadata, cancel)
        expected = _Shard(
            path.name,
            metadata.st_size,
            digest,
            tuple(
                ShardTensorInfo(
                    info.name,
                    info.dtype,
                    info.shape,
                    info.nbytes,
                    info.sha256,
                    path.name,
                )
                for info in inputs
            ),
        )
        with _read_shard(file, metadata, expected, key, MAX_OFFSET) as staged:
            for name in staged:
                for _ in _chunks(staged, name, cancel, verify=True):
                    pass
    return {
        "file": path.name,
        "size": metadata.st_size,
        "sha256": digest,
        "tensors": [
            {
                "name": info.name,
                "dtype": info.dtype,
                "shape": info.shape,
                "nbytes": info.nbytes,
                "sha256": info.sha256,
            }
            for info in inputs
        ],
    }, _revision(metadata)


def _write_manifest(file, data, key):
    encoded = json.dumps(
        data,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("ascii")
    if len(encoded) > MAX_INDEX_BYTES:
        raise ArchiveError("Shard manifest exceeds its size limit")
    if key is None:
        _write(file, encoded)
    else:
        encrypted = _encrypted_archive().EncryptedWriter(file, key)
        _write(encrypted, encoded)
        encrypted.finish()
    file.flush()
    os.fsync(file.fileno())
    return hashlib.sha256(encoded).hexdigest()


def _verify_staged_manifest(path, key, revision, digest):
    file, metadata = _regular_file(path)
    with file:
        if _revision(metadata) != revision:
            raise IntegrityError(
                "Staged shard manifest changed before publication"
            )
        with _read_manifest(file, key, expected_logical_sha256=digest):
            _assert_unchanged(
                file, metadata, "Staged shard manifest changed during read"
            )


def _still_published(staged, destination):
    if staged is None:
        return False
    try:
        return staged.samefile(destination)
    except FileNotFoundError:
        return False


def _sync_directory(path):
    if not hasattr(os, "O_DIRECTORY"):
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise
    finally:
        os.close(descriptor)


class _SequentialShardSource:
    """Keep one verified source shard open across adjacent output records."""

    def __init__(self, reader, resources, cancel):
        self.reader = reader
        self.resources = resources
        self.cancel = cancel
        self.filename = None
        self.archive = None

    def _native_tensor_source(self, name):
        filename = self.reader.info(name).shard
        if self.filename != filename:
            self.resources.close()
            self.archive = self.resources.enter_context(
                self.reader._open(filename, cancel=self.cancel)
            )
            self.filename = filename
        return self.archive

    def iter_bytes(self, name, *, chunk_bytes, verify):
        yield from self._native_tensor_source(name).iter_bytes(
            name, chunk_bytes=chunk_bytes, verify=verify
        )


@contextmanager
def _split_source(source, manifest, source_key, cancel, expected_index_sha256):
    from .delta_overlay import DeltaArchiveReader

    if isinstance(
        source, (ArchiveReader, ShardedArchiveReader, DeltaArchiveReader)
    ):
        if source_key is not None:
            raise ValueError(
                "An open source already has its source encryption key"
            )
        if expected_index_sha256 is not None and not isinstance(
            source, ArchiveReader
        ):
            raise ValueError("A source index SHA-256 requires a native archive")
        if isinstance(source, DeltaArchiveReader):
            with source._access():
                yield source, source, source._encrypted
        elif isinstance(source, ShardedArchiveReader):
            with source._lock, ExitStack() as resources:
                if source._closed:
                    raise ValueError("Sharded archive reader is closed")
                _check_shard_destination(source, manifest)
                yield source, _SequentialShardSource(
                    source, resources, cancel
                ), source._encrypted
        else:
            with source._lock:
                if source._file.closed:
                    raise ValueError("Archive reader is closed")
                if expected_index_sha256 is not None and (
                    source.index_sha256
                    != _index_digest(expected_index_sha256).hex()
                ):
                    raise IntegrityError(
                        "Archive index does not match its trusted SHA-256"
                    )
                yield source, source, source._encrypted
    else:
        file, metadata = _regular_file(source)
        with (
            file,
            ArchiveReader._from_stream(
                file, source_key, expected_index_sha256=expected_index_sha256
            ) as archive,
        ):
            yield archive, archive, False
            _assert_unchanged(
                file, metadata, "Source archive changed during split"
            )


def _check_split_options(
    manifest,
    max_shard_bytes,
    compression,
    destination_key,
    plaintext_output,
    cancel,
):
    budget = _positive_integer(max_shard_bytes, "Shard byte budget")
    if budget > MAX_OFFSET:
        raise ValueError(
            "Shard byte budget exceeds the signed file length limit"
        )
    if compression not in (*CODECS, "preserve"):
        raise ValueError(f"Compression must be one of {(*CODECS, 'preserve')}")
    if plaintext_output and destination_key is not None:
        raise ValueError("Plaintext output cannot also have an encryption key")
    _validate_cancel(cancel)
    manifest = Path(manifest)
    if os.path.lexists(manifest):
        raise FileExistsError(f"Shard manifest already exists: {manifest}")
    return manifest, budget


def _publish_shard_generation(
    manifest, budget, state_metadata, key, write_shards, finish_source, cancel
):
    directory = staged = directory_identity = None
    try:
        directory = Path(tempfile.mkdtemp(prefix=_PREFIX, dir=manifest.parent))
        directory_identity = _identity(directory.lstat())
        verified = write_shards(directory)
        data = {
            "format": _FORMAT,
            "version": _VERSION,
            "directory": directory.name,
            "encrypted": key is not None,
            "max_shard_bytes": budget,
            "state_metadata": state_metadata,
            "shards": [record for record, _ in verified],
        }
        with tempfile.NamedTemporaryFile(
            mode="w+b", dir=directory, prefix=".manifest-", delete=False
        ) as output:
            staged = Path(output.name)
            staged_digest = _write_manifest(output, data, key)
            staged_revision = _revision(os.fstat(output.fileno()))
        finish_source()
        _sync_directory(directory)
        _sync_directory(manifest.parent)
        _cancel_if_requested(cancel)
        if _identity(directory.lstat()) != directory_identity:
            raise IntegrityError(
                "Staged shard directory changed before publication"
            )
        _verify_staged_manifest(staged, key, staged_revision, staged_digest)
        for record, revision in verified:
            name = record["file"]
            if _revision((directory / name).lstat()) != revision:
                raise IntegrityError(
                    f"Staged shard {name!r} changed before publication"
                )
        if _revision(staged.lstat()) != staged_revision:
            raise IntegrityError(
                "Staged shard manifest changed before publication"
            )
        _cancel_if_requested(cancel)
        os.link(staged, manifest)
        _sync_directory(manifest.parent)
    except BaseException:
        if _still_published(staged, manifest):
            with suppress(OSError):
                staged.unlink()
        elif directory is not None:
            with suppress(OSError):
                if _identity(directory.lstat()) == directory_identity:
                    shutil.rmtree(directory)
        raise
    with suppress(OSError):
        staged.unlink()
    return manifest


def split_archive(
    source,
    manifest,
    *,
    max_shard_bytes,
    names=None,
    compression="raw",
    source_encryption_key=None,
    expected_index_sha256=None,
    destination_encryption_key=None,
    plaintext_output=False,
    cancel=None,
):
    """Split a local path or open checkpoint reader into new verified shards."""
    manifest, budget = _check_split_options(
        manifest,
        max_shard_bytes,
        compression,
        destination_encryption_key,
        plaintext_output,
        cancel,
    )
    with ExitStack() as inputs:
        archive, payloads, needs_output_policy = inputs.enter_context(
            _split_source(
                source,
                manifest,
                source_encryption_key,
                cancel,
                expected_index_sha256,
            )
        )
        key = destination_encryption_key
        if key is None and not plaintext_output:
            if needs_output_policy:
                raise ValueError(
                    "An encrypted open source requires a destination key "
                    "or plaintext_output=True"
                )
            key = source_encryption_key
        groups = _pack(archive, names, budget, cancel)

        def write_shards(directory):
            return [
                _write_shard(
                    directory / _filename(number, key is not None),
                    payloads,
                    group,
                    compression,
                    key,
                    cancel,
                )
                for number, group in enumerate(groups, start=1)
            ]

        return _publish_shard_generation(
            manifest,
            budget,
            archive.state_metadata,
            key,
            write_shards,
            inputs.close,
            cancel,
        )


def save_sharded_state_dict(
    state_dict,
    manifest,
    *,
    max_shard_bytes,
    names=None,
    compression="raw",
    encryption_key=None,
    encode_workers=1,
    tensor_compression=None,
    cancel=None,
):
    """Write a flat PyTorch state dictionary directly to verified native shards.

    Keep input tensors stable until publication. The budget counts uncompressed
    bytes per shard and a tensor must fit in one shard.
    Optional CPU workers encode independent payloads within each shard in order.
    Use tensor_compression to choose a different codec for selected tensors.
    """
    if not isinstance(state_dict, Mapping):
        raise TypeError("Expected a mapping from tensor names to tensors")
    if compression not in CODECS:
        raise ValueError(f"Compression must be one of {CODECS}")
    encode_workers = check_worker_count(encode_workers, "encode_workers")
    codecs = _state_tensor_codecs(state_dict, tensor_compression)
    manifest, budget = _check_split_options(
        manifest, max_shard_bytes, compression, encryption_key, False, cancel
    )
    metadata = copy.deepcopy(getattr(state_dict, "_metadata", None))
    encode_index((), metadata)
    if isinstance(names, str):
        names = (names,)
    tensors, watched = {}, {}

    def records():
        for name in state_dict if names is None else names:
            _cancel_if_requested(cancel)
            check_name(name)
            tensor = state_dict[name]
            dtype, shape, nbytes = _tensor_layout(name, tensor)
            tensors[name] = tensor
            if _trackable_cpu_tensor(tensor):
                watched.setdefault(
                    id(tensor), (name, tensor, _signature(tensor))
                )
            yield _TensorEncoding(name, dtype, shape, nbytes, compression)

    groups = _pack_records(records(), budget, cancel)

    def pairs(group):
        for record in group:
            _cancel_if_requested(cancel)
            yield record.name, tensors[record.name]

    def write_shards(directory):
        verified = []
        for number, group in enumerate(groups, start=1):
            path = directory / _filename(number, encryption_key is not None)
            with ArchiveWriter(
                path, compression=compression, encryption_key=encryption_key
            ) as writer:
                _append_state_pairs(
                    writer,
                    pairs(group),
                    encode_workers,
                    tensor_compression=codecs,
                )
            verified.append(
                _verify_written_shard(
                    path,
                    tuple(writer._entries.values()),
                    encryption_key,
                    cancel,
                )
            )
        return verified

    def check_tensors():
        for name, tensor, initial in watched.values():
            if _signature(tensor) != initial:
                raise IntegrityError(
                    f"Tensor {name!r} changed during sharded serialization"
                )

    return _publish_shard_generation(
        manifest,
        budget,
        metadata,
        encryption_key,
        write_shards,
        check_tensors,
        cancel,
    )


def _merge_names(reader, names, cancel):
    if isinstance(names, str):
        names = (names,)
    selected, seen = [], set()
    for name in reader if names is None else names:
        _cancel_if_requested(cancel)
        check_name(name)
        if name in seen:
            raise ArchiveError(f"Tensor {name!r} was selected more than once")
        seen.add(name)
        selected.append(reader.info(name))
    return selected


def _check_shard_destination(reader, destination):
    manifest = reader._manifest_path
    if manifest is None:
        return
    _separate_paths(manifest, destination)
    if destination.resolve().is_relative_to(reader._directory.path.resolve()):
        raise ArchiveError(
            "Destination must be outside the source shard directory"
        )
    if destination.is_file() and destination.stat().st_nlink > 1:
        if any(
            shard.is_file() and shard.samefile(destination)
            for shard in reader.shard_files
        ):
            raise ArchiveError("Destination must not refer to a source shard")


def _verify_merge(
    staged, expected, metadata, key, chunk_bytes, cancel, *, label="Merged"
):
    file, initial = _regular_file(staged)
    with file, ArchiveReader._from_stream(file, key) as archive:
        if archive.state_metadata != metadata or tuple(archive) != tuple(
            info.name for info in expected
        ):
            raise IntegrityError(
                f"{label} archive index disagrees with the source selection"
            )
        for info in expected:
            _cancel_if_requested(cancel)
            if _tensor_signature(archive.info(info.name)) != _tensor_signature(
                info
            ):
                raise IntegrityError(
                    f"{label} tensor {info.name!r} disagrees with the source"
                )
            for _ in _chunks(
                archive, info.name, cancel, chunk_bytes, verify=True
            ):
                pass
        _assert_unchanged(
            file, initial, f"{label} archive changed during verification"
        )
    return _revision(initial)


def merge_sharded_archive(
    manifest,
    destination,
    *,
    names=None,
    compression="raw",
    source_encryption_key=None,
    destination_encryption_key=None,
    plaintext_output=False,
    chunk_bytes=CHUNK_BYTES,
    cancel=None,
):
    """Stream selected shards from a local manifest or open reader into one archive."""
    _validate_cancel(cancel)
    chunk_bytes = _positive_integer(chunk_bytes, "Merge chunk size")
    if chunk_bytes > CHUNK_BYTES:
        raise ValueError(
            f"Merge chunk size must be at most {CHUNK_BYTES} bytes"
        )
    if compression not in (*CODECS, "preserve"):
        raise ValueError(f"Compression must be one of {(*CODECS, 'preserve')}")
    preserve = compression == "preserve"
    borrowed = isinstance(manifest, ShardedArchiveReader)
    if borrowed:
        if source_encryption_key is not None:
            raise ValueError(
                "An open shard reader already has its source encryption key"
            )
        source_encryption_key = manifest._key
    if plaintext_output:
        if destination_encryption_key is not None:
            raise ValueError(
                "Plaintext output cannot also have an encryption key"
            )
    elif destination_encryption_key is None:
        destination_encryption_key = source_encryption_key

    destination = Path(destination)
    source = (
        nullcontext(manifest)
        if borrowed
        else ShardedArchiveReader(
            manifest, encryption_key=source_encryption_key
        )
    )
    staged = None
    try:
        with source as reader, reader._lock:
            if reader._closed:
                raise ValueError("Sharded archive reader is closed")
            _check_shard_destination(reader, destination)
            selected = _merge_names(reader, names, cancel)
            metadata = reader.state_metadata
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=".torcharchive-merge-",
                delete=False,
            ) as placeholder:
                staged = Path(placeholder.name)
            with ArchiveWriter(
                staged,
                compression="raw" if preserve else compression,
                state_metadata=metadata,
                encryption_key=destination_encryption_key,
            ) as writer:
                for filename, group in groupby(
                    selected, key=lambda item: item.shard
                ):
                    with reader._open(filename, cancel=cancel) as archive:
                        for info in group:
                            _copy_tensor(
                                writer,
                                archive,
                                info,
                                cancel,
                                chunk_bytes,
                                preserve=preserve,
                            )
            revision = _verify_merge(
                staged,
                selected,
                metadata,
                destination_encryption_key,
                chunk_bytes,
                cancel,
            )
            _check_shard_destination(reader, destination)
        _cancel_if_requested(cancel)
        if _revision(staged.lstat()) != revision:
            raise IntegrityError("Merged archive changed before publication")
        os.replace(staged, destination)
    except BaseException:
        if staged is not None:
            with suppress(OSError):
                staged.unlink(missing_ok=True)
        raise
    return destination
