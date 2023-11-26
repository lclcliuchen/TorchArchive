"""Resume byte-identical native archive copies against a trusted digest catalog."""

import errno
import hashlib
import os
import re
import stat
import struct
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from itertools import groupby, islice
from pathlib import Path

from ._http import HTTPRangeFile
from ._ranges import (
    DEFAULT_RANGE_TIMEOUT,
    MAX_RANGE_BYTES,
    _TransientRangeError,
)
from ._s3 import S3RangeFile
from .archive import _AtomicFile, _positive_integer, _separate_paths, _write
from .format import (
    ENCRYPTED_MAGIC,
    FOOTER,
    HEADER,
    MAGIC,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    read_index,
)
from .shards import _assert_unchanged, _identity, _regular_file, _revision

_CATALOG_MAGIC = b"TZREPL1\x00"
_CATALOG_HEADER = struct.Struct("<8sQI")
_DIGEST_BYTES = 32
_MIN_CHUNK_BYTES = 4096
_SYNC_BYTES = 16 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ArchiveReplicationCancelled(ArchiveError):
    """Archive replication stopped before publishing its destination."""


@dataclass(frozen=True, slots=True)
class ArchiveReplica:
    """Result of a verified local archive publication."""

    sha256: str
    size: int
    reused_bytes: int
    transferred_bytes: int


@dataclass(frozen=True, slots=True)
class ArchiveReplicaPlan:
    """Verified local progress and the remaining sizes of a replica."""

    sha256: str
    size: int
    staged_bytes: int
    destination_bytes: int
    remaining_bytes: int
    remote_payload_requests: int


@dataclass(frozen=True, slots=True)
class _Catalog:
    size: int
    chunk_bytes: int
    hashes: memoryview
    sha256: bytes

    def blocks(self, start=0):
        for offset in range(start, self.size, self.chunk_bytes):
            index = offset // self.chunk_bytes * _DIGEST_BYTES
            yield (
                offset,
                min(self.chunk_bytes, self.size - offset),
                self.hashes[index : index + _DIGEST_BYTES],
            )


class _DestinationBlocks:
    """Locate an incumbent block using its verified prior manifest."""

    def __init__(self, catalog):
        import numpy as np

        self.catalog = catalog
        self.hashes = np.frombuffer(catalog.hashes, dtype=f"S{_DIGEST_BYTES}")
        self.order = self.hashes.argsort()

    def offset(self, width, digest):
        position = self.hashes.searchsorted(bytes(digest), sorter=self.order)
        if position == len(self.order):
            return None
        index = int(self.order[position])
        digest_offset = index * _DIGEST_BYTES
        if (
            self.catalog.hashes[digest_offset : digest_offset + _DIGEST_BYTES]
            != digest
        ):
            return None
        offset = index * self.catalog.chunk_bytes
        if min(self.catalog.chunk_bytes, self.catalog.size - offset) != width:
            return None
        return offset


def _cancel_if_requested(cancel):
    if cancel is not None and cancel.is_set():
        raise ArchiveReplicationCancelled("Archive replication was cancelled")


def _validate_cancel(cancel):
    if cancel is not None and not callable(getattr(cancel, "is_set", None)):
        raise TypeError(
            "Replica cancellation requires an event with an is_set method"
        )
    _cancel_if_requested(cancel)


def _catalog_size(size, chunk_bytes):
    if not HEADER.size + FOOTER.size < size <= MAX_OFFSET:
        raise ArchiveError("Invalid native archive size in replica manifest")
    if not _MIN_CHUNK_BYTES <= chunk_bytes <= MAX_RANGE_BYTES:
        raise ArchiveError(
            "Replica chunk size must be from 4096 to 1048576 bytes"
        )
    count = (size + chunk_bytes - 1) // chunk_bytes
    length = _CATALOG_HEADER.size + (count + 1) * _DIGEST_BYTES
    if length > MAX_INDEX_BYTES:
        raise ArchiveError("Replica manifest exceeds its byte limit")
    return length


def _inspect_archive(file):
    file.seek(0)
    prefix = file.read(len(MAGIC))
    if prefix == MAGIC:
        read_index(file)
    elif prefix != ENCRYPTED_MAGIC:
        raise ArchiveError("Replica source is not a native Tensorizer archive")
    file.seek(0)


def _read_exact(file, width):
    data = file.read(width)
    if len(data) != width:
        raise IntegrityError("Replica source ended before its declared length")
    return data


def build_replica_manifest(
    source, manifest, *, chunk_bytes=MAX_RANGE_BYTES, cancel=None
):
    """Atomically write a block-hash catalog and return its trusted SHA-256."""
    _validate_cancel(cancel)
    chunk_bytes = _positive_integer(chunk_bytes, "Replica chunk size")
    source, manifest = Path(source), Path(manifest)
    _separate_paths(source, manifest)
    stream, initial = _regular_file(source)
    size = initial.st_size
    archive_digest, manifest_digest = hashlib.sha256(), hashlib.sha256()
    with stream:
        _catalog_size(size, chunk_bytes)
        _inspect_archive(stream)
        with _AtomicFile(manifest) as output:
            header = _CATALOG_HEADER.pack(_CATALOG_MAGIC, size, chunk_bytes)
            _write(output.file, header)
            manifest_digest.update(header)
            for offset in range(0, size, chunk_bytes):
                _cancel_if_requested(cancel)
                data = _read_exact(stream, min(chunk_bytes, size - offset))
                archive_digest.update(data)
                block = hashlib.sha256(data).digest()
                _write(output.file, block)
                manifest_digest.update(block)
            _cancel_if_requested(cancel)
            _assert_unchanged(
                stream,
                initial,
                "Replica source changed while building its manifest",
            )
            digest = archive_digest.digest()
            _write(output.file, digest)
            manifest_digest.update(digest)
            output.commit()
    return manifest_digest.hexdigest()


def _read_catalog(path, expected_sha256):
    if (
        not isinstance(expected_sha256, str)
        or _SHA256.fullmatch(expected_sha256) is None
    ):
        raise ValueError(
            "Replica manifest SHA-256 must contain 64 lowercase hex characters"
        )
    file, initial = _regular_file(path)
    with file:
        if not _CATALOG_HEADER.size < initial.st_size <= MAX_INDEX_BYTES:
            raise ArchiveError("Invalid replica manifest length")
        data = _read_exact(file, initial.st_size)
        _assert_unchanged(file, initial, "Replica manifest changed during read")
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise IntegrityError("Replica manifest SHA-256 verification failed")
    signature, size, chunk_bytes = _CATALOG_HEADER.unpack_from(data)
    if signature != _CATALOG_MAGIC:
        raise ArchiveError("Unsupported replica manifest format")
    if len(data) != _catalog_size(size, chunk_bytes):
        raise ArchiveError(
            "Replica manifest length does not match its block count"
        )
    return _Catalog(
        size,
        chunk_bytes,
        memoryview(data)[_CATALOG_HEADER.size : -_DIGEST_BYTES],
        data[-_DIGEST_BYTES:],
    )


def _destination_catalog(manifest, expected, destination, stage):
    if (manifest is None) != (expected is None):
        raise ValueError(
            "Provide a previous destination manifest and its trusted SHA-256"
        )
    if manifest is None:
        return None
    manifest = Path(manifest)
    _separate_paths(manifest, destination)
    _separate_paths(manifest, stage)
    return _read_catalog(manifest, expected)


def _stage_name(destination):
    name_hash = hashlib.sha256(os.fsencode(destination.name)).hexdigest()
    return f".tensorizer-replica-{name_hash}.part"


def _sync_directory(descriptor):
    try:
        os.fsync(descriptor)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise


def _check_stage(stat_result):
    if (
        not stat.S_ISREG(stat_result.st_mode)
        or stat_result.st_nlink != 1
        or stat_result.st_uid != os.geteuid()
        or stat_result.st_mode & 0o077
    ):
        raise ArchiveError(
            "Replica staging requires a private regular file with one link"
        )


@contextmanager
def _open_stage(destination, name):
    try:
        import fcntl
    except ImportError:
        raise ArchiveError(
            "Resumable archive replication requires POSIX file locking"
        ) from None
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise ArchiveError(
            "Resumable archive replication requires safe POSIX file opens"
        )
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        descriptor = os.open(name, flags, 0o600, dir_fd=directory)
        try:
            _check_stage(os.fstat(descriptor))
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno in (
                    errno.EAGAIN,
                    errno.EACCES,
                    errno.EWOULDBLOCK,
                ):
                    raise ArchiveError(
                        "A replica for this destination is already in progress"
                    ) from error
                raise
            stage = os.fdopen(descriptor, "r+b", buffering=0)
        except BaseException:
            os.close(descriptor)
            raise
        with stage:
            _sync_directory(directory)
            yield stage, directory
    finally:
        os.close(directory)


def _retry_remote_range(read, max_retries, cancel):
    for attempt in range(max_retries + 1):
        _cancel_if_requested(cancel)
        try:
            return read()
        except _TransientRangeError:
            if attempt == max_retries:
                raise


@contextmanager
def _open_source(
    source, http, s3, s3_client, timeout, *, max_retries=0, cancel=None
):
    if http or s3:

        def open_remote():
            return (
                HTTPRangeFile(source, timeout=timeout)
                if http
                else S3RangeFile(source, timeout=timeout, client=s3_client)
            )

        remote = _retry_remote_range(open_remote, max_retries, cancel)
        with closing(remote):
            yield remote
    else:
        file, initial = _regular_file(source)
        with file:
            yield file
            _assert_unchanged(
                file, initial, "Replica source changed during replication"
            )


def _check_source_size(stream, catalog):
    if stream.seek(0, os.SEEK_END) != catalog.size:
        raise IntegrityError(
            "Replica source length disagrees with its manifest"
        )


def _check_source_block(data, offset, digest):
    if hashlib.sha256(data).digest() != digest:
        raise IntegrityError(
            f"Replica source block at byte {offset} failed SHA-256 verification"
        )


def _verified_source_block(stream, offset, width, digest):
    data = _read_exact(stream, width)
    _check_source_block(data, offset, digest)
    return data


def _verified_source_blocks(stream, catalog, start, cancel):
    _check_source_size(stream, catalog)
    stream.seek(start)
    for offset, width, digest in catalog.blocks(start):
        _cancel_if_requested(cancel)
        yield _verified_source_block(stream, offset, width, digest)


@contextmanager
def _open_incumbent(directory, name, enabled, *, label="destination"):
    if not enabled:
        yield None, None
        return
    try:
        initial = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        yield None, None
        return
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError(f"Replica {label} requires a regular file")
    try:
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ELOOP):
            raise IntegrityError(
                f"Replica {label} changed while opening for reuse"
            ) from error
        raise
    try:
        if _revision(os.fstat(descriptor)) != _revision(initial):
            raise IntegrityError(
                f"Replica {label} changed while opening for reuse"
            )
        file = os.fdopen(descriptor, "rb", buffering=0)
    except BaseException:
        os.close(descriptor)
        raise
    with file:
        yield file, initial


def _check_incumbent(
    directory, name, initial, *, label="destination", phase="reuse"
):
    try:
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        current = None
    if (initial is None) != (current is None) or (
        initial is not None and _revision(initial) != _revision(current)
    ):
        raise IntegrityError(f"Replica {label} changed during {phase}")


def _reusable_block(file, size, offset, width, expected):
    if file is None or offset + width > size:
        return None
    file.seek(offset)
    data = file.read(width)
    if len(data) == width and hashlib.sha256(data).digest() == expected:
        return data
    return None


def _classify_blocks(
    catalog, stage, staging_size, incumbent, cancel, *, destination_catalog=None
):
    previous, previous_stat = incumbent
    previous_size = 0 if previous_stat is None else previous_stat.st_size
    _cancel_if_requested(cancel)
    locations = (
        _DestinationBlocks(destination_catalog)
        if previous is not None and destination_catalog is not None
        else None
    )
    for block in catalog.blocks():
        _cancel_if_requested(cancel)
        if _reusable_block(stage, staging_size, *block) is not None:
            yield "stage", block, None
            continue
        offset, width, digest = block
        old_offset = (
            None if locations is None else locations.offset(width, digest)
        )
        prior_offset = offset if old_offset is None else old_offset
        prior = _reusable_block(
            previous, previous_size, prior_offset, width, digest
        )
        if prior is None and prior_offset != offset:
            prior = _reusable_block(previous, previous_size, *block)
        yield "missing" if prior is None else "destination", block, prior


def _remote_batch_limit(catalog):
    return MAX_RANGE_BYTES // catalog.chunk_bytes


def _repair_stage(
    stage,
    catalog,
    source,
    cancel,
    *,
    remote,
    incumbent,
    destination_catalog=None,
    max_retries=0,
):
    existing_size = os.fstat(stage.fileno()).st_size
    reused = since_sync = 0
    stream = None
    batch_limit = _remote_batch_limit(catalog) if remote else 1

    def write_block(offset, block):
        nonlocal since_sync
        stage.seek(offset)
        _write(stage, block)
        since_sync += len(block)
        if since_sync >= _SYNC_BYTES:
            os.fsync(stage.fileno())
            since_sync = 0

    with ExitStack() as resources:
        progress = _classify_blocks(
            catalog,
            stage,
            existing_size,
            incumbent,
            cancel,
            destination_catalog=destination_catalog,
        )
        for kind, run in groupby(progress, key=lambda item: item[0]):
            if kind != "missing":
                for _, (offset, width, _), prior in run:
                    if prior is not None:
                        write_block(offset, prior)
                    reused += width
                continue
            if stream is None:
                stream = resources.enter_context(source)
                _check_source_size(stream, catalog)
            while group := tuple(item[1] for item in islice(run, batch_limit)):
                _cancel_if_requested(cancel)
                first = group[0][0]
                length = sum(width for _, width, _ in group)
                if stream.tell() != first:
                    stream.seek(first)
                response = _retry_remote_range(
                    lambda: _read_exact(stream, length), max_retries, cancel
                )
                with memoryview(response) as data:
                    for offset, width, digest in group:
                        _cancel_if_requested(cancel)
                        position = offset - first
                        with data[position : position + width] as block:
                            _check_source_block(block, offset, digest)
                            write_block(offset, block)
        if existing_size > catalog.size:
            stage.truncate(catalog.size)
    return reused


def _verify_stage(stage, catalog, cancel):
    os.fsync(stage.fileno())
    initial = os.fstat(stage.fileno())
    _check_stage(initial)
    if initial.st_size != catalog.size:
        raise IntegrityError(
            "Replica staging file length disagrees with its manifest"
        )
    digest = hashlib.sha256()
    stage.seek(0)
    for offset in range(0, catalog.size, MAX_RANGE_BYTES):
        _cancel_if_requested(cancel)
        digest.update(
            _read_exact(stage, min(MAX_RANGE_BYTES, catalog.size - offset))
        )
    if digest.digest() != catalog.sha256:
        raise IntegrityError(
            "Replica staging file failed complete SHA-256 verification"
        )
    _inspect_archive(stage)
    _assert_unchanged(
        stage, initial, "Replica staging file changed during verification"
    )
    return initial


def _source_location(source, http, s3, s3_client):
    if http and s3:
        raise ValueError("Choose one replica source transport")
    if s3_client is not None and not s3:
        raise ValueError("An S3 client requires S3 replica source transport")
    return source if http or s3 else Path(source)


def plan_archive_replica(
    destination,
    manifest,
    *,
    expected_manifest_sha256,
    reuse_destination=False,
    destination_manifest=None,
    expected_destination_manifest_sha256=None,
    cancel=None,
):
    """Inspect verified local progress without creating or publishing files."""
    _validate_cancel(cancel)
    if type(reuse_destination) is not bool:
        raise TypeError("reuse_destination must be a boolean")
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise ArchiveError("Replica planning requires safe POSIX file opens")

    destination, manifest = Path(destination), Path(manifest)
    stage_name = _stage_name(destination)
    stage_path = destination.with_name(stage_name)
    _separate_paths(manifest, destination)
    _separate_paths(manifest, stage_path)
    _separate_paths(destination, stage_path)
    catalog = _read_catalog(manifest, expected_manifest_sha256)
    destination_catalog = _destination_catalog(
        destination_manifest,
        expected_destination_manifest_sha256,
        destination,
        stage_path,
    )
    reuse_destination = reuse_destination or destination_catalog is not None

    with ExitStack() as handles:
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        handles.callback(os.close, directory)
        stage, stage_stat = handles.enter_context(
            _open_incumbent(directory, stage_name, True, label="staging file")
        )
        if stage_stat is not None:
            _check_stage(stage_stat)
        incumbent = handles.enter_context(
            _open_incumbent(directory, destination.name, reuse_destination)
        )
        sizes = {"stage": 0, "destination": 0, "missing": 0}
        ranges = 0
        batch_limit = _remote_batch_limit(catalog)
        progress = _classify_blocks(
            catalog,
            stage,
            0 if stage_stat is None else stage_stat.st_size,
            incumbent,
            cancel,
            destination_catalog=destination_catalog,
        )
        for kind, run in groupby(progress, key=lambda item: item[0]):
            count = 0
            for _, (_, width, _), _ in run:
                sizes[kind] += width
                count += 1
            if kind == "missing":
                ranges += (count + batch_limit - 1) // batch_limit
        _cancel_if_requested(cancel)
        _check_incumbent(
            directory,
            stage_name,
            stage_stat,
            label="staging file",
            phase="planning",
        )
        if reuse_destination:
            _check_incumbent(
                directory, destination.name, incumbent[1], phase="planning"
            )
        if _identity(destination.parent.stat()) != _identity(
            os.fstat(directory)
        ):
            raise IntegrityError(
                "Replica destination directory changed during planning"
            )

    return ArchiveReplicaPlan(
        sha256=catalog.sha256.hex(),
        size=catalog.size,
        staged_bytes=sizes["stage"],
        destination_bytes=sizes["destination"],
        remaining_bytes=sizes["missing"],
        remote_payload_requests=ranges,
    )


def replicate_archive(
    source,
    destination,
    manifest,
    *,
    expected_manifest_sha256,
    http=False,
    s3=False,
    s3_client=None,
    timeout=DEFAULT_RANGE_TIMEOUT,
    cancel=None,
    max_retries=0,
    reuse_destination=False,
    destination_manifest=None,
    expected_destination_manifest_sha256=None,
):
    """Verify, resume, and atomically publish an exact native archive replica."""
    _validate_cancel(cancel)
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if type(reuse_destination) is not bool:
        raise TypeError("reuse_destination must be a boolean")
    source = _source_location(source, http, s3, s3_client)
    destination, manifest = Path(destination), Path(manifest)
    name = _stage_name(destination)
    stage_path = destination.with_name(name)
    _separate_paths(manifest, destination)
    _separate_paths(manifest, stage_path)
    _separate_paths(destination, stage_path)
    if not http and not s3:
        _separate_paths(source, destination)
        _separate_paths(source, stage_path)
    catalog = _read_catalog(manifest, expected_manifest_sha256)
    destination_catalog = _destination_catalog(
        destination_manifest,
        expected_destination_manifest_sha256,
        destination,
        stage_path,
    )
    reuse_destination = reuse_destination or destination_catalog is not None
    with _open_stage(destination, name) as (stage, directory):
        try:
            with _open_incumbent(
                directory, destination.name, reuse_destination
            ) as incumbent:
                reused = _repair_stage(
                    stage,
                    catalog,
                    _open_source(
                        source,
                        http,
                        s3,
                        s3_client,
                        timeout,
                        max_retries=max_retries,
                        cancel=cancel,
                    ),
                    cancel,
                    remote=http or s3,
                    incumbent=incumbent,
                    destination_catalog=destination_catalog,
                    max_retries=max_retries,
                )
            if reuse_destination:
                previous_stat = incumbent[1]
            initial = _verify_stage(stage, catalog, cancel)
            _cancel_if_requested(cancel)
            stage_stat = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if _revision(stage_stat) != _revision(initial):
                raise IntegrityError(
                    "Replica staging path changed before publication"
                )
            if _identity(destination.parent.stat()) != _identity(
                os.fstat(directory)
            ):
                raise IntegrityError(
                    "Replica destination directory changed before publication"
                )
            if reuse_destination:
                _check_incumbent(directory, destination.name, previous_stat)
            os.replace(
                name,
                destination.name,
                src_dir_fd=directory,
                dst_dir_fd=directory,
            )
        except BaseException:
            with suppress(OSError):
                os.fsync(stage.fileno())
            raise
        try:
            _sync_directory(directory)
        except OSError as error:
            raise ArchiveError(
                "Replica was published, but its directory could not be synchronized"
            ) from error
    return ArchiveReplica(
        catalog.sha256.hex(), catalog.size, reused, catalog.size - reused
    )
