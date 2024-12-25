"""Read selected HF-indexed Safetensors ranges over pinned HTTP/S3 objects."""

import hashlib
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import torch

from ._http import DEFAULT_HTTP_TIMEOUT, HTTPRangeFile
from ._module_select import load_into_module as _load_into_module
from ._ranges import (
    MAX_RANGE_BYTES,
    RangeFile,
    _check_range_retries,
    strong_etag,
)
from ._s3 import S3RangeFile, _open_s3_client
from ._tensor_out import read_into as _read_into
from ._tensor_out import read_into_many as _read_into_many
from .archive import (
    CHUNK_BYTES,
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveWriter,
    _copy_payload_bytes,
    _numpy_destinations,
    _positive_integer,
)
from .format import (
    DTYPES,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
)
from .remote_shards import _manifest_location
from .safetensors_index import (
    _MAX_TOTAL_HEADERS,
    _combine_strings,
    _decode_index,
    _fingerprint,
    _required_shard_header,
    _shard_header_pins,
    _shard_path,
)
from .safetensors_io import (
    _append_range,
    _chunk_size,
    _native_metadata,
    _range_chunks,
    _read_exact,
    _read_header,
    _selected_names,
)


@dataclass(frozen=True, slots=True)
class SafetensorsShardIdentity:
    """A trusted strong ETag, optional S3 version, and optional wire header SHA-256."""

    etag: str
    version_id: str | None = None
    header_sha256: str | None = None

    def __post_init__(self):
        strong_etag(self.etag, "Expected Safetensors shard identity")
        version = self.version_id
        if version is not None and (
            not isinstance(version, str)
            or not version
            or any(ord(char) < 32 or ord(char) == 127 for char in version)
        ):
            raise ValueError("Invalid Safetensors shard version ID")
        if self.header_sha256 is not None:
            object.__setattr__(
                self, "header_sha256", _fingerprint(self.header_sha256)
            )


@dataclass(frozen=True, slots=True)
class _RemoteShard:
    records: dict
    start: int
    size: int
    identity: SafetensorsShardIdentity
    header_sha256: str


@dataclass(frozen=True, slots=True)
class _TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    sha256: str | None


@dataclass(slots=True)
class _TensorPayload:
    reader: "RemoteSafetensorsIndexReader"
    file: RangeFile
    shard: _RemoteShard
    aliases: dict[str, str] | None
    digests: dict[str, bytes] | None

    def info(self, name):
        return self.reader.info(name)

    def iter_bytes(self, name):
        chunks = self.reader._tensor_chunks(self.file, self.shard, name)
        representative = self.aliases.get(name) if self.aliases else None
        if representative is None:
            yield from chunks
            return
        digest = hashlib.sha256()
        for data in chunks:
            digest.update(data)
            yield data
        actual = digest.digest()
        if self.digests.setdefault(representative, actual) != actual:
            raise IntegrityError(
                f"Safetensors tensor {name!r} has a different payload from its tied group {representative!r}"
            )

    def _verify_tensor(self, name):
        for _ in self.iter_bytes(name):
            pass


def _remote_path(parts):
    if any(
        any(
            char in "%?#" or ord(char) < 32 or ord(char) == 127 for char in part
        )
        for part in parts
    ):
        raise ArchiveError(
            f"Unsafe remote Safetensors shard path {'/'.join(parts)!r}"
        )
    return "/".join(quote(part, safe="") for part in parts)


def _number_limit(value, limit, label):
    value = _positive_integer(value, label)
    if value > limit:
        raise ValueError(f"{label} must be at most {limit} bytes")
    return value


def _extent_groups(records, names):
    """Group adjacent selected records without crossing any unselected bytes."""
    group = []
    start = stop = 0
    for name in sorted(
        names, key=lambda item: (records[item].start, records[item].end)
    ):
        record = records[name]
        if group and (
            record.start != stop or record.end - start > MAX_RANGE_BYTES
        ):
            yield group, start, stop
            group = []
        if not group:
            start = record.start
        group.append(name)
        stop = record.end
    if group:
        yield group, start, stop


class RemoteSafetensorsIndexReader(Mapping):
    """Pin shard revisions as needed and load only selected tensor bytes."""

    _metadata = (
        None  # Safetensors string metadata is not PyTorch module metadata.
    )
    _encrypted = False

    def __init__(
        self,
        index,
        *,
        http=False,
        s3=False,
        s3_client=None,
        timeout=DEFAULT_HTTP_TIMEOUT,
        expected_index_sha256=None,
        expected_index_etag=None,
        expected_index_size=None,
        shard_identities=None,
        shard_header_sha256=None,
        shard_sizes=None,
        tensor_sha256=None,
        require_complete_pins=False,
        max_index_bytes=MAX_INDEX_BYTES,
        max_header_bytes=MAX_INDEX_BYTES,
        max_total_header_bytes=_MAX_TOTAL_HEADERS,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_selection_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_range_retries=0,
    ):
        if bool(http) == bool(s3):
            raise ValueError(
                "Choose either HTTP or S3 for a remote Safetensors index"
            )
        if s3_client is not None and not s3:
            raise ValueError("An S3 client requires S3 Safetensors transport")
        max_range_retries = _check_range_retries(max_range_retries)
        index_limit = _number_limit(
            max_index_bytes, MAX_INDEX_BYTES, "Safetensors index byte limit"
        )
        self._header_limit = _number_limit(
            max_header_bytes,
            _MAX_TOTAL_HEADERS,
            "Safetensors shard header byte limit",
        )
        self._headers_remaining = _number_limit(
            max_total_header_bytes,
            _MAX_TOTAL_HEADERS,
            "Safetensors combined header byte limit",
        )
        self._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Safetensors tensor byte limit"
        )
        self._selection_limit = _positive_integer(
            max_selection_bytes, "Safetensors selection byte limit"
        )
        self._s3 = bool(s3)
        self._lock = threading.RLock()
        self._shards = {}
        self._streams = set()
        self._shard_strings = None
        self._admitted_payload = 0
        scheme, authority, parent = _manifest_location(index, s3)
        # Disallow nested escapes in the index path as well as its member paths.
        _remote_path(
            tuple(unquote(urlsplit(index).path, errors="strict")[1:].split("/"))
        )
        if expected_index_sha256 is not None:
            expected_index_sha256 = _fingerprint(expected_index_sha256)
        if expected_index_etag is not None:
            expected_index_etag = strong_etag(
                expected_index_etag, "Expected Safetensors index identity"
            )
        if expected_index_size is not None and (
            type(expected_index_size) is not int
            or not 2 <= expected_index_size <= MAX_INDEX_BYTES
        ):
            raise ValueError("Invalid expected Safetensors index size")
        if require_complete_pins and any(
            pin is None
            for pin in (
                expected_index_sha256,
                expected_index_etag,
                expected_index_size,
                shard_identities,
                shard_sizes,
                tensor_sha256,
            )
        ):
            raise ValueError(
                "Complete Safetensors pins require index, shard, and tensor identities"
            )
        with ExitStack() as resources:
            if s3:
                client, _, _ = _open_s3_client(timeout, s3_client)
                if s3_client is None:
                    resources.callback(client.close)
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
            with self._cursor(index) as file:
                length = file.seek(0, os.SEEK_END)
                if (
                    expected_index_size is not None
                    and length != expected_index_size
                ) or (
                    expected_index_etag is not None
                    and file._etag != expected_index_etag
                ):
                    raise IntegrityError(
                        "Remote Safetensors index does not match its expected identity"
                    )
                if not 2 <= length <= index_limit:
                    raise ArchiveError(
                        "Remote Safetensors index exceeds its configured size bounds"
                    )
                file.seek(0)
                data = _read_exact(file, length, "index")
            self._index_sha256 = hashlib.sha256(data).hexdigest()
            self._index_pinned = expected_index_sha256 is not None
            if (
                self._index_pinned
                and self._index_sha256 != expected_index_sha256
            ):
                raise IntegrityError(
                    "Safetensors index SHA-256 does not match the expected fingerprint"
                )
            (
                self._weights,
                self._sources,
                self._index_strings,
                self._total_size,
            ) = _decode_index(data)
            if not self._weights and self._total_size not in (None, 0):
                raise ArchiveError(
                    "An empty Safetensors weight_map cannot declare a nonzero total size"
                )
            self._paths = {
                path: urlunsplit(
                    (scheme, authority, parent + _remote_path(path), "", "")
                )
                for path in self._sources
            }
            self._expected_shards = self._shard_pins(shard_identities)
            self._expected_headers = _shard_header_pins(shard_header_sha256)
            self._expected_sizes = self._size_pins(shard_sizes)
            self._digests = self._tensor_pins(tensor_sha256)
            if require_complete_pins and (
                self._expected_shards.keys() != self._paths.keys()
                or self._expected_sizes.keys() != self._paths.keys()
                or self._digests.keys() != self._weights.keys()
            ):
                raise IntegrityError(
                    "Safetensors receipt does not cover every index member and tensor"
                )
            self._resources = resources.pop_all()

    def _shard_pins(self, identities):
        if identities is None:
            return None
        if not isinstance(identities, Mapping):
            raise TypeError(
                "Expected a mapping of Safetensors shard paths to identities"
            )
        result = {}
        for name, identity in identities.items():
            path = _shard_path(name)
            if path not in self._paths or not isinstance(
                identity, SafetensorsShardIdentity
            ):
                raise ValueError(
                    f"Invalid expected Safetensors identity for {name!r}"
                )
            if identity.version_id is not None and not self._s3:
                raise ValueError(
                    "Expected shard version IDs require S3 transport"
                )
            result[path] = identity
        return result

    def _tensor_pins(self, checksums):
        if checksums is None:
            return None
        if not isinstance(checksums, Mapping) or any(
            name not in self._weights for name in checksums
        ):
            raise ValueError(
                "Expected Safetensors digests must map known tensor names to SHA-256 fingerprints"
            )
        return {
            name: _fingerprint(digest) for name, digest in checksums.items()
        }

    def _size_pins(self, sizes):
        if sizes is None:
            return {}
        if not isinstance(sizes, Mapping):
            raise TypeError(
                "Expected a mapping of Safetensors shard paths to sizes"
            )
        result = {}
        for name, size in sizes.items():
            path = _shard_path(name)
            if (
                path not in self._paths
                or type(size) is not int
                or not 8 <= size <= MAX_OFFSET
            ):
                raise ValueError(
                    f"Invalid expected Safetensors shard size for {name!r}"
                )
            result[path] = size
        return result

    @contextmanager
    def _cursor(self, uri):
        with closing(self._connect(uri)) as original:
            if self._s3 and original._version is not None:
                # Fork fixes an S3 version discovered by HEAD on subsequent GETs.
                with closing(original.fork()) as pinned:
                    yield pinned
            else:
                yield original

    @contextmanager
    def _open_shard(
        self, path, expected=None, expected_size=None, *, pinned=False
    ):
        uri = self._paths[path]
        if expected is not None and expected.version_id is not None:
            uri += "?versionId=" + quote(expected.version_id, safe="")
        with self._cursor(uri) as file:
            size = file.seek(0, os.SEEK_END)
            actual = SafetensorsShardIdentity(
                file._etag, getattr(file, "_version", None)
            )
            if expected is not None and (
                expected.etag != actual.etag
                or (
                    expected.version_id is not None
                    and expected.version_id != actual.version_id
                )
            ):
                raise IntegrityError(
                    f"Remote Safetensors shard {'/'.join(path)!r} changed from its expected identity"
                )
            if pinned and (expected_size != size or expected != actual):
                raise IntegrityError(
                    f"Remote Safetensors shard {'/'.join(path)!r} changed after its header was read"
                )
            if expected_size is not None and size != expected_size:
                raise IntegrityError(
                    f"Remote Safetensors shard {'/'.join(path)!r} does not match its expected size"
                )
            file.seek(0)
            yield file, actual, size

    def _expected_header_digest(self, path):
        identity = (self._expected_shards or {}).get(path)
        header_pin = identity.header_sha256 if identity is not None else None
        if self._expected_headers is not None:
            provided = _required_shard_header(path, self._expected_headers)
            if header_pin is not None and provided != header_pin:
                raise IntegrityError(
                    f"Conflicting Safetensors header digests for {'/'.join(path)!r}"
                )
            header_pin = provided
        return header_pin

    def _admit(self, path):
        if path in self._shards:
            return
        expected = None
        if self._expected_shards is not None:
            expected = self._expected_shards.get(path)
            if expected is None:
                raise IntegrityError(
                    f"Expected Safetensors identity is missing for {'/'.join(path)!r}"
                )
        header_pin = self._expected_header_digest(path)
        with self._open_shard(
            path, expected, self._expected_sizes.get(path)
        ) as (file, identity, size):
            records, strings, start, header_sha256 = _read_header(
                file,
                size,
                remaining_header_bytes=min(
                    self._header_limit, self._headers_remaining
                ),
                expected_header_sha256=header_pin,
                include_sha256=True,
            )
        if records.keys() != self._sources[path]:
            raise ArchiveError(
                f"Safetensors weight_map disagrees with {'/'.join(path)!r}"
            )
        if self._shards and strings != self._shard_strings:
            raise ArchiveError(
                "Safetensors shard string metadata differs between files"
            )
        _combine_strings(self._index_strings, strings)
        total = self._admitted_payload + size - start
        complete = len(self._shards) + 1 == len(self._sources)
        if total > MAX_OFFSET or (
            self._total_size is not None
            and (
                total > self._total_size
                or (complete and total != self._total_size)
            )
        ):
            raise ArchiveError(
                "Safetensors index total size disagrees with the admitted shard payloads"
            )
        self._headers_remaining -= start
        self._admitted_payload = total
        self._shard_strings = strings
        self._shards[path] = _RemoteShard(
            records, start, size, identity, header_sha256
        )

    def _select(self, names):
        if self._resources is None:
            raise ValueError("Remote Safetensors index reader is closed")
        selected = tuple(_selected_names(self._weights, names))
        if self._digests is not None and any(
            name not in self._digests for name in selected
        ):
            raise IntegrityError(
                "Expected Safetensors digests must cover every selected tensor"
            )
        groups = {}
        for name in selected:
            groups.setdefault(self._weights[name], []).append(name)
        for path in groups:
            self._admit(path)
        return selected, groups

    def __iter__(self):
        return iter(sorted(self._weights))

    def __len__(self):
        return len(self._weights)

    def __getitem__(self, name):
        return self.read(name)

    def __contains__(self, name):
        return name in self._weights

    def read(self, name):
        """Materialize one tensor without fetching other tensor payloads."""
        return self.load_state_dict((name,))[name]

    def read_numpy_into(self, name, destination, *, allow_opaque=False):
        """Stream a pinned tensor into a writable C-contiguous NumPy array."""
        self.read_numpy_into_many(
            {name: destination}, allow_opaque=allow_opaque
        )
        return destination

    def read_numpy_into_many(self, destinations, *, allow_opaque=False):
        """Fill disjoint NumPy arrays and check any trusted per-tensor digests.

        All payload reads use the chosen shard revision. Discard or refill the
        destinations after a payload failure.
        """
        with self._lock:
            if self._resources is None:
                raise ValueError("Remote Safetensors index reader is closed")
            targets = _numpy_destinations(
                self, destinations, allow_opaque=allow_opaque
            )

            def fill(source, name):
                raw, swap_lane = targets[name]
                with closing(source.iter_bytes(name)) as chunks:
                    _copy_payload_bytes(raw, chunks)
                if swap_lane > 1:
                    raw.view(f"u{swap_lane}").byteswap(inplace=True)

            self._visit_tensor_payloads(targets, fill)
        return destinations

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
        """Read a selected Safetensors tensor into an existing CPU destination."""
        with self._lock:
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
        """Stage selected Safetensors ranges before filling existing CPU buffers."""
        with self._lock:
            if self._resources is None:
                raise ValueError("Remote Safetensors index reader is closed")
            return _read_into_many(
                self,
                destinations,
                transactional=transactional,
                dtype_policy=dtype_policy,
                journal_dir=journal_dir,
                max_journal_bytes=max_journal_bytes,
                stage_payloads=stage_payloads,
                visit_payloads=self._visit_tensor_payloads,
            )

    def iter_bytes(self, name, *, chunk_bytes=CHUNK_BYTES):
        """Yield bounded wire bytes. Exhaust the iterator to verify its digest."""
        chunk_bytes = _chunk_size(chunk_bytes)
        with ExitStack() as resources:
            with self._lock:
                self._select((name,))
                path = self._weights[name]
                shard = self._shards[path]
                file, _, _ = resources.enter_context(
                    self._open_shard(
                        path, shard.identity, shard.size, pinned=True
                    )
                )
                self._streams.add(resources)
            try:
                chunks = self._tensor_chunks(
                    file, shard, name, chunk_bytes=chunk_bytes
                )
                while True:
                    with self._lock:
                        if self._resources is None:
                            raise ValueError(
                                "Remote Safetensors index reader is closed"
                            )
                        chunk = next(chunks, None)
                    if chunk is None:
                        break
                    yield chunk
            finally:
                with self._lock:
                    self._streams.discard(resources)
                    resources.close()

    def info(self, name):
        """Return a chosen tensor's checked shape, dtype, byte count and optional digest."""
        with self._lock:
            if self._resources is None:
                raise ValueError("Remote Safetensors index reader is closed")
            path = self._weights[name]
            self._admit(path)
            record = self._shards[path].records[name]
            return _TensorInfo(
                name,
                record.dtype,
                record.shape,
                record.end - record.start,
                self._expected_tensor_digest(name),
            )

    def _expected_tensor_digest(self, name):
        return None if self._digests is None else self._digests.get(name)

    def _tensor_chunks(self, file, shard, name, *, chunk_bytes=CHUNK_BYTES):
        record = shard.records[name]
        expected = self._expected_tensor_digest(name)
        digest = hashlib.sha256() if expected is not None else None
        for data in _range_chunks(
            file,
            shard.start + record.start,
            record.end - record.start,
            chunk_bytes,
        ):
            if digest is not None:
                digest.update(data)
            yield data
        if digest is not None and digest.hexdigest() != expected:
            raise IntegrityError(
                f"Safetensors tensor {name!r} SHA-256 does not match the expected fingerprint"
            )

    def _read_tensor(self, file, shard, name, dtype):
        record = shard.records[name]
        try:
            tensor = torch.empty(record.shape, dtype=dtype, device="cpu")
        except (RuntimeError, OverflowError) as error:
            raise ArchiveError(
                f"Cannot allocate Safetensors tensor {name!r}"
            ) from error
        raw = tensor.reshape(-1).view(torch.uint8).numpy()
        with memoryview(raw) as target:
            offset = 0
            for data in self._tensor_chunks(file, shard, name):
                target[offset : offset + len(data)] = data
                offset += len(data)
        lane = DTYPES[record.dtype][1]
        if sys.byteorder != "little" and lane > 1:
            raw.view(f"u{lane}").byteswap(inplace=True)
        return tensor

    def _visit_tensors(self, groups, visit):
        for path, names in groups.items():
            shard = self._shards[path]
            with self._open_shard(
                path, shard.identity, shard.size, pinned=True
            ) as (
                file,
                _,
                _,
            ):
                for group, start, stop in _extent_groups(shard.records, names):
                    window = (
                        file.read_window(
                            shard.start + start, shard.start + stop
                        )
                        if len(group) > 1
                        and 0 < stop - start <= MAX_RANGE_BYTES
                        else nullcontext()
                    )
                    with window:
                        for name in group:
                            visit(file, shard, name)

    def _visit_tensor_payloads(
        self, names, visit, *, aliases=None, digests=None
    ):
        _, groups = self._select(names)

        def stream(file, shard, name):
            visit(_TensorPayload(self, file, shard, aliases, digests), name)

        self._visit_tensors(groups, stream)

    def load_state_dict(self, names=None):
        """Read selected CPU tensors in caller order, bounded before allocation."""
        with self._lock:
            selected, groups = self._select(names)
            dtypes, total = {}, 0
            for name in selected:
                record = self._shards[self._weights[name]].records[name]
                size = record.end - record.start
                total += size
                if (
                    size > self._max_tensor_bytes
                    or total > self._selection_limit
                ):
                    raise ArchiveError(
                        "Remote Safetensors selection exceeds its materialization byte limit"
                    )
                dtype = getattr(torch, record.dtype, None)
                if not isinstance(dtype, torch.dtype):
                    raise ArchiveError(
                        f"This PyTorch build does not support dtype {record.dtype!r}"
                    )
                dtypes[name] = dtype
            values = {}

            def materialize(file, shard, name):
                values[name] = self._read_tensor(
                    file, shard, name, dtypes[name]
                )

            self._visit_tensors(groups, materialize)
            return OrderedDict((name, values[name]) for name in selected)

    def load_into_module(
        self,
        module,
        *,
        names=None,
        prefixes=None,
        dtype_policy="exact",
        device=None,
        device_map=None,
        allow_missing_tied=True,
        cuda_staging_buffers=0,
        journal_dir=None,
        max_journal_bytes=None,
    ):
        """Stream selected pinned tensors into registered state and publish atomically."""
        if type(allow_missing_tied) is not bool:
            raise TypeError("allow_missing_tied must be a boolean")
        aliases, digests = {}, {}

        def configure_payloads(groups):
            if self._digests is None:
                for group in groups.values():
                    if len(group.names) > 1:
                        aliases.update(
                            (name, group.names[0]) for name in group.names
                        )

        with self._lock:
            if self._resources is None:
                raise ValueError("Remote Safetensors index reader is closed")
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
                allow_missing_tied=allow_missing_tied,
                max_selection_bytes=self._selection_limit,
                configure_payloads=configure_payloads,
                visit_payloads=partial(
                    self._visit_tensor_payloads,
                    aliases=aliases,
                    digests=digests,
                ),
            )

    def write_archive(
        self,
        destination,
        *,
        names=None,
        compression="raw",
        encryption_key=None,
        chunk_bytes=CHUNK_BYTES,
    ):
        """Stream selected tensors into a native archive without materializing them."""
        chunk_bytes = _chunk_size(chunk_bytes)
        destination = Path(destination)
        with self._lock:
            selected, _ = self._select(names)
            strings = _combine_strings(self._index_strings, self._shard_strings)
            with ArchiveWriter(
                destination,
                compression=compression,
                encryption_key=encryption_key,
                state_metadata=_native_metadata(strings),
            ) as writer:
                for path, group in groupby(
                    selected, key=self._weights.__getitem__
                ):
                    shard = self._shards[path]
                    with self._open_shard(
                        path, shard.identity, shard.size, pinned=True
                    ) as (
                        file,
                        _,
                        _,
                    ):
                        for name in group:
                            _append_range(
                                writer,
                                name,
                                shard.records[name],
                                file,
                                shard.start,
                                chunk_bytes,
                                expected_sha256=self._expected_tensor_digest(
                                    name
                                ),
                            )
        return destination

    def close(self):
        with self._lock:
            if self._resources is not None:
                resources = self._resources
                self._resources = None
                for stream in self._streams:
                    resources.callback(stream.close)
                self._streams.clear()
                resources.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
