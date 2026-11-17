"""Selective reads from checked native shard manifests over HTTP or S3."""

import hashlib
import io
import os
import tempfile
import threading
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from functools import partial
from urllib.parse import quote, unquote, urlunsplit

from ._http import DEFAULT_HTTP_TIMEOUT, HTTPRangeFile, _endpoint
from ._ranges import _check_range_retries
from ._s3 import S3RangeFile, _object_parameters, _open_s3_client
from .archive import (
    CHUNK_BYTES,
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveReader,
    _positive_integer,
    _write,
)
from .format import MAX_OFFSET, ArchiveError, IntegrityError
from .shards import (
    ShardedArchiveReader,
    _cancel_if_requested,
    _check_shard_index,
    _read_manifest,
    _sha256,
)

DEFAULT_REMOTE_SHARD_BYTES = 8 << 30
DEFAULT_REMOTE_SPOOL_MEMORY_BYTES = 8 << 20
_MAX_SPOOL_MEMORY_BYTES = 64 << 20
_MAX_OPEN_SHARDS = 2


@dataclass(slots=True)
class _VerifiedSpool:
    archive: ArchiveReader
    uses: int = 0


def _safe_components(parts):
    for part in parts:
        if (
            part in ("", ".", "..")
            or "/" in part
            or "\\" in part
            or any(ord(char) < 32 or ord(char) == 127 for char in part)
        ):
            raise ValueError(
                "Remote shard manifest requires an unambiguous file path"
            )


def _manifest_location(manifest, s3):
    if s3:
        parameters = _object_parameters(manifest)
        parts = parameters["Key"].split("/")
        _safe_components(parts)
        base = quote("/".join(parts[:-1]), safe="/")
        return "s3", parameters["Bucket"], f"/{base}/" if base else "/"
    parsed, _ = _endpoint(manifest)
    parts = parsed.path[1:].split("/")
    try:
        _safe_components(unquote(part, errors="strict") for part in parts)
    except UnicodeError:
        raise ValueError("Invalid UTF-8 in remote shard manifest URL") from None
    parent = parsed.path.rsplit("/", 1)[0]
    return parsed.scheme, parsed.netloc, parent + "/"


class RemoteShardedArchiveReader(ShardedArchiveReader):
    """Verify whole shards by default, or selected ranges with a trusted manifest."""

    def __init__(
        self,
        manifest,
        *,
        http=False,
        s3=False,
        s3_client=None,
        encryption_key=None,
        timeout=DEFAULT_HTTP_TIMEOUT,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_shard_bytes=DEFAULT_REMOTE_SHARD_BYTES,
        spool_memory_bytes=DEFAULT_REMOTE_SPOOL_MEMORY_BYTES,
        expected_manifest_sha256=None,
        range_only=False,
        max_range_retries=0,
    ):
        if bool(http) == bool(s3):
            raise ValueError(
                "Choose either HTTP or S3 for a remote shard manifest"
            )
        if s3_client is not None and not s3:
            raise ValueError("An S3 client requires S3 shard transport")
        max_range_retries = _check_range_retries(max_range_retries)
        if type(range_only) is not bool:
            raise ValueError("Shard range mode must be a boolean")
        if range_only and expected_manifest_sha256 is None:
            raise ValueError(
                "Shard range mode requires a trusted manifest SHA-256"
            )
        if expected_manifest_sha256 is not None:
            _sha256(expected_manifest_sha256)
        self._range_only = range_only
        self._range_revisions = {}
        self._range_archives = {}
        self._manifest_path = None
        self._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        self._max_shard_bytes = _positive_integer(
            max_shard_bytes, "Remote shard byte limit"
        )
        if self._max_shard_bytes > MAX_OFFSET:
            raise ValueError(
                "Remote shard byte limit exceeds the supported file length"
            )
        if (
            type(spool_memory_bytes) is not int
            or not 0 <= spool_memory_bytes <= _MAX_SPOOL_MEMORY_BYTES
        ):
            raise ValueError(
                f"Remote spool memory limit must be between 0 and {_MAX_SPOOL_MEMORY_BYTES} bytes"
            )
        self._spool_memory_bytes = spool_memory_bytes
        scheme, authority, parent = _manifest_location(manifest, s3)
        self._owned_client = None

        with ExitStack() as cleanup:
            if s3:
                client, _, _ = _open_s3_client(timeout, s3_client)
                if s3_client is None:
                    self._owned_client = client
                    cleanup.callback(client.close)
                self._connect = partial(
                    S3RangeFile,
                    timeout=timeout,
                    client=client,
                    max_retries=max_range_retries,
                )
            else:
                self._connect = partial(
                    HTTPRangeFile,
                    timeout=timeout,
                    max_retries=max_range_retries,
                )
            with self._remote_file(manifest) as source:
                with _read_manifest(
                    source,
                    encryption_key,
                    expected_sha256=expected_manifest_sha256,
                ) as parsed:
                    directory, self._metadata, self._shards = parsed
            self._paths = {
                name: urlunsplit(
                    (
                        scheme,
                        authority,
                        parent + directory + "/" + name,
                        "",
                        "",
                    )
                )
                for name in self._shards
            }
            self._entries = {
                tensor.name: tensor
                for shard in self._shards.values()
                for tensor in shard.tensors
            }
            self._key = encryption_key
            self._lock = threading.RLock()
            self._closed = False
            self._spools = {}
            self._cached = None
            cleanup.pop_all()

    @property
    def shard_files(self):
        """The checked shard URLs or S3 URIs in manifest order."""
        return tuple(self._paths.values())

    @contextmanager
    def _remote_file(self, uri):
        with closing(self._connect(uri)) as remote:
            if isinstance(remote, S3RangeFile) and remote._version is not None:
                with closing(remote.fork()) as versioned:
                    yield versioned
            else:
                yield remote

    def _range_archive(self, shard, resources):
        if len(self._range_archives) == _MAX_OPEN_SHARDS:
            raise ArchiveError(
                "At most two remote shard streams can be active at once"
            )
        if shard.size > self._max_shard_bytes:
            raise ArchiveError(
                f"Remote shard {shard.file!r} exceeds the configured byte limit"
            )
        identity = self._range_revisions.get(shard.file)
        uri = self._paths[shard.file]
        if identity is not None and identity[1] is not None:
            uri += "?versionId=" + quote(identity[1], safe="")
        file = resources.enter_context(self._remote_file(uri))
        actual = file._etag, getattr(file, "_version", None)
        if identity is not None and identity != actual:
            raise IntegrityError(
                f"Remote shard {shard.file!r} changed after opening"
            )
        if file.seek(0, os.SEEK_END) != shard.size:
            raise IntegrityError(
                f"Remote shard {shard.file!r} disagrees with its manifest size"
            )
        file.seek(0)
        archive = resources.enter_context(
            ArchiveReader._from_stream(file, self._key)
        )
        _check_shard_index(archive, shard)
        archive._max_tensor_bytes = self._max_tensor_bytes
        self._range_revisions[shard.file] = actual
        return archive

    def _download(self, shard, cancel):
        _cancel_if_requested(cancel)
        if shard.size > self._max_shard_bytes:
            raise ArchiveError(
                f"Remote shard {shard.file!r} exceeds the configured byte limit"
            )
        with ExitStack() as stages:
            with closing(self._connect(self._paths[shard.file])) as remote:
                if remote.seek(0, os.SEEK_END) != shard.size:
                    raise IntegrityError(
                        f"Remote shard {shard.file!r} disagrees with its manifest size"
                    )
                remote.seek(0)
                spool = stages.enter_context(
                    io.BytesIO()
                    if shard.size <= self._spool_memory_bytes
                    else tempfile.TemporaryFile(mode="w+b")
                )
                digest = hashlib.sha256()
                remaining = shard.size
                while remaining:
                    _cancel_if_requested(cancel)
                    width = min(remaining, CHUNK_BYTES)
                    payload = remote.read(width)
                    if len(payload) != width:
                        raise IntegrityError(
                            f"Remote shard {shard.file!r} was truncated"
                        )
                    digest.update(payload)
                    _write(spool, payload)
                    remaining -= width
            if digest.hexdigest() != shard.sha256:
                raise IntegrityError(
                    f"Remote shard {shard.file!r} failed SHA-256 verification"
                )
            spool.seek(0)
            archive = stages.enter_context(
                ArchiveReader._from_stream(spool, self._key)
            )
            _check_shard_index(archive, shard)
            archive._max_tensor_bytes = self._max_tensor_bytes
            _cancel_if_requested(cancel)
            stages.pop_all()
            return archive

    def _discard(self, filename):
        self._spools.pop(filename).archive.close()

    def _get_spool(self, filename, cancel):
        spool = self._spools.get(filename)
        if spool is None:
            if len(self._spools) == _MAX_OPEN_SHARDS:
                idle = next(
                    (
                        name
                        for name, item in self._spools.items()
                        if not item.uses
                    ),
                    None,
                )
                if idle is None:
                    raise ArchiveError(
                        "At most two remote shard streams can be active at once"
                    )
                self._discard(idle)
            spool = _VerifiedSpool(
                self._download(self._shards[filename], cancel)
            )
            self._spools[filename] = spool
        previous, self._cached = self._cached, filename
        if (
            previous != filename
            and previous in self._spools
            and not self._spools[previous].uses
        ):
            self._discard(previous)
        return spool

    @contextmanager
    def _open(self, filename, *, cancel=None):
        with ExitStack() as resources:
            with self._lock:
                if self._closed:
                    raise ValueError("Sharded archive reader is closed")
                _cancel_if_requested(cancel)
                if self._range_only:
                    spool = None
                    archive = self._range_archive(
                        self._shards[filename], resources
                    )
                    self._range_archives[id(archive)] = archive
                else:
                    spool = self._get_spool(filename, cancel)
                    spool.uses += 1
                    archive = spool.archive
            try:
                yield archive
            finally:
                with self._lock:
                    if spool is None:
                        self._range_archives.pop(id(archive), None)
                    else:
                        spool.uses -= 1
                        if (
                            filename != self._cached
                            and not spool.uses
                            and filename in self._spools
                        ):
                            self._discard(filename)

    def _visit_module_payloads(self, names, visit, *, decode_workers=1):
        for filename, group in self._groups(names):
            with self._open(filename) as archive:
                archive._visit_module_payloads(
                    group, visit, decode_workers=decode_workers
                )

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with ExitStack() as cleanup:
                if self._owned_client is not None:
                    cleanup.callback(self._owned_client.close)
                for spool in self._spools.values():
                    cleanup.callback(spool.archive.close)
                for archive in self._range_archives.values():
                    cleanup.callback(archive.close)
                self._spools.clear()
                self._range_archives.clear()
                self._key = None
