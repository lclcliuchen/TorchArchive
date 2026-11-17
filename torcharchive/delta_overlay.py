"""Read selected tensors from a checked base and ordered native deltas."""

import copy
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from itertools import chain, groupby, islice
from pathlib import Path
from urllib.parse import urlsplit

from ._http import DEFAULT_HTTP_TIMEOUT
from ._module_select import load_into_module as _load_into_module
from ._tensor_out import read_into as _read_into
from ._tensor_out import read_into_many as _read_into_many
from .archive import (
    CHUNK_BYTES,
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveReader,
    ArchiveWriter,
    _archive_read_limits,
    _numpy_destinations,
    _positive_integer,
    _restore_targets,
    _restore_values,
    _separate_paths,
    _state_dict_selection,
)
from .delta import (
    _SHA256,
    _check_transition,
    _checkpoint,
    _chunk_size,
    _copy,
    _options,
    _snapshot,
)
from .format import (
    KEY_BYTES,
    MAX_INDEX_BYTES,
    ArchiveError,
    IntegrityError,
    check_name,
)

_MAX_DELTAS = 8


def _delta_sources(deltas, key, keys):
    if isinstance(deltas, (str, os.PathLike)):
        deltas = (deltas,)
    else:
        deltas = tuple(islice(deltas, _MAX_DELTAS + 1))
    if not 1 <= len(deltas) <= _MAX_DELTAS:
        raise ValueError(
            f"Delta overlays require between 1 and {_MAX_DELTAS} ordered deltas"
        )
    if keys is None:
        keys = (key,) * len(deltas)
    elif key is not None:
        raise ValueError("Use a shared delta key or per-delta keys")
    else:
        keys = tuple(islice(keys, len(deltas) + 1))
        if len(keys) != len(deltas):
            raise ValueError("Provide one key option for each ordered delta")
    return deltas, keys


def _selection(reader, names):
    names = (
        reader
        if names is None
        else (names,) if isinstance(names, str) else names
    )
    selected = {}
    for name in names:
        check_name(name)
        if name in selected:
            raise ArchiveError(
                f"Duplicate target tensor {name!r} in delta selection"
            )
        selected[name] = reader.info(name)
    return selected


def _transport(location):
    location = os.fspath(location)
    if isinstance(location, str) and "://" in location:
        scheme = urlsplit(location).scheme
        if scheme not in ("http", "https", "s3"):
            raise ValueError(
                "Delta overlay sources support local paths, HTTP(S), and S3"
            )
        return scheme
    return None


@contextmanager
def _source(
    location,
    transport,
    key,
    max_tensor_bytes,
    max_index_bytes,
    timeout,
    s3_client,
):
    if transport is None:
        with _snapshot(
            Path(location), key, max_index_bytes=max_index_bytes
        ) as snapshot:
            snapshot.reader._max_tensor_bytes = max_tensor_bytes
            yield snapshot.reader, snapshot.verify_revision
    else:
        with ArchiveReader(
            location,
            http=transport in ("http", "https"),
            s3=transport == "s3",
            encryption_key=key,
            max_tensor_bytes=max_tensor_bytes,
            max_index_bytes=max_index_bytes,
            timeout=timeout,
            s3_client=s3_client if transport == "s3" else None,
        ) as reader:
            yield reader, None


class DeltaArchiveReader(Mapping):
    """Expose the target state without rewriting inherited tensor payloads."""

    def __init__(
        self,
        base,
        deltas,
        *,
        base_encryption_key=None,
        delta_encryption_key=None,
        delta_encryption_keys=None,
        expected_target_sha256=None,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_index_bytes=MAX_INDEX_BYTES,
        timeout=DEFAULT_HTTP_TIMEOUT,
        s3_client=None,
    ):
        deltas, keys = _delta_sources(
            deltas, delta_encryption_key, delta_encryption_keys
        )
        locations, keys = (base, *deltas), (base_encryption_key, *keys)
        if any(
            key is not None
            and (not isinstance(key, bytes) or len(key) != KEY_BYTES)
            for key in keys
        ):
            raise ValueError(
                "Delta encryption keys must be exactly 32 raw bytes"
            )
        self._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        transports = tuple(_transport(location) for location in locations)
        if s3_client is not None and "s3" not in transports:
            raise ValueError(
                "An S3 client requires at least one S3 delta overlay source"
            )
        if expected_target_sha256 is not None:
            if not isinstance(
                expected_target_sha256, str
            ) or not _SHA256.fullmatch(expected_target_sha256.lower()):
                raise ValueError(
                    "Expected target SHA-256 must contain 64 hexadecimal digits"
                )
            expected_target_sha256 = expected_target_sha256.lower()

        self._lock = threading.RLock()
        self._encrypted = any(key is not None for key in keys)
        self._revisions = []
        with ExitStack() as resources:
            layers = zip(locations, transports, keys)

            def open_layer(layer):
                reader, revision = resources.enter_context(
                    _source(
                        *layer,
                        self._max_tensor_bytes,
                        max_index_bytes,
                        timeout,
                        s3_client,
                    )
                )
                if revision is not None:
                    self._revisions.append(revision)
                return reader

            base_reader = open_layer(next(layers))
            checkpoint = _checkpoint(base_reader)
            sources = {name: base_reader for name in base_reader}
            for layer in layers:
                update = open_layer(layer)
                checkpoint, changed = _check_transition(checkpoint, update)
                changed_names = {entry.name for entry in changed}
                sources = {
                    entry.name: (
                        update
                        if entry.name in changed_names
                        else sources[entry.name]
                    )
                    for entry in checkpoint.tensors
                }
            self._verify_revisions()
            self._target_sha256 = checkpoint.identity()
            if (
                expected_target_sha256 is not None
                and self._target_sha256 != expected_target_sha256
            ):
                raise IntegrityError(
                    "Delta overlay does not match the supplied target SHA-256"
                )
            self._metadata = checkpoint.metadata
            self._sources = sources
            self._resources = resources.pop_all()
        self._closed = False

    def _verify_revisions(self):
        for verify in self._revisions:
            verify()

    @contextmanager
    def _access(self):
        with self._lock:
            if self._closed:
                raise ValueError("Delta overlay reader is closed")
            self._verify_revisions()
            yield
            self._verify_revisions()

    def __iter__(self):
        return iter(self._sources)

    def __len__(self):
        return len(self._sources)

    def __contains__(self, name):
        return name in self._sources

    def __getitem__(self, name):
        return self.read(name)

    @property
    def target_sha256(self):
        """The validated logical fingerprint of the final checkpoint."""
        return self._target_sha256

    @property
    def state_metadata(self):
        return copy.deepcopy(self._metadata)

    def info(self, name):
        """Return the selected source record, including its source-relative offset."""
        return self._native_tensor_source(name).info(name)

    def _native_tensor_source(self, name):
        return self._sources[name]

    def read(self, name):
        with self._access():
            return self._sources[name].read(name)

    def read_numpy_into(self, name, destination, *, allow_opaque=False):
        """Read verified final-state bytes into a writable NumPy destination."""
        with self._access():
            return self._sources[name].read_numpy_into(
                name, destination, allow_opaque=allow_opaque
            )

    def read_numpy_into_many(self, destinations, *, allow_opaque=False):
        """Verify final-state tensor groups into disjoint writable NumPy arrays."""
        with self._lock:
            if self._closed:
                raise ValueError("Delta overlay reader is closed")
            targets = _numpy_destinations(
                self, destinations, allow_opaque=allow_opaque
            )

            def fill(source, name):
                source._read_numpy_data(source.info(name), *targets[name])

            self._visit_ordered(targets, fill)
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
        """Fill caller-owned CPU storage from a verified overlay tensor."""
        with self._lock:
            if self._closed:
                raise ValueError("Delta overlay reader is closed")
            self._verify_revisions()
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
        """Stage final-state payloads across delta layers before filling buffers."""
        with self._lock:
            if self._closed:
                raise ValueError("Delta overlay reader is closed")
            self._verify_revisions()
            return _read_into_many(
                self,
                destinations,
                transactional=transactional,
                dtype_policy=dtype_policy,
                journal_dir=journal_dir,
                max_journal_bytes=max_journal_bytes,
                stage_payloads=stage_payloads,
                visit_payloads=self._visit_ordered,
                allow_raw=True,
            )

    def iter_bytes(self, name, *, chunk_bytes=CHUNK_BYTES, verify=True):
        """Yield a tensor's logical bytes; exhaust the iterator to verify its digest."""
        chunk_bytes = _chunk_size(chunk_bytes)
        with self._access():
            yield from self._sources[name].iter_bytes(
                name, chunk_bytes=chunk_bytes, verify=verify
            )

    def iter_tensors(self, names=None, *, prefetch_workers=1):
        """Yield verified PyTorch tensors from base and delta archives in order."""
        return self._iter_selected(
            names, prefetch_workers, ArchiveReader.iter_tensors
        )

    def iter_numpy_arrays(
        self, names=None, *, prefetch_workers=1, allow_opaque=False
    ):
        """Yield verified NumPy arrays directly from base and delta archives."""
        if not isinstance(allow_opaque, bool):
            raise TypeError("allow_opaque must be a boolean")
        return self._iter_selected(
            names,
            prefetch_workers,
            partial(ArchiveReader.iter_numpy_arrays, allow_opaque=allow_opaque),
        )

    def _iter_selected(self, names, prefetch_workers, read):
        workers, _ = _archive_read_limits(prefetch_workers, MAX_INDEX_BYTES)
        with self._access():
            selected = _selection(self, names)
        for source, group in self._groups(selected):
            with closing(
                read(source, group, prefetch_workers=workers)
            ) as entries:
                while True:
                    with self._access():
                        entry = next(entries, None)
                    if entry is None:
                        break
                    yield entry
                    del entry

    def _groups(self, names):
        for _, group in groupby(
            names, key=lambda name: id(self._sources[name])
        ):
            first = next(group)
            yield self._sources[first], chain((first,), group)

    def _visit(self, names, visit, *, decode_workers=1):
        names = (
            self
            if names is None
            else (names,) if isinstance(names, str) else names
        )
        with self._access():
            for source, group in self._groups(names):
                source._visit_module_payloads(
                    group, visit, decode_workers=decode_workers
                )

    def _visit_ordered(self, names, visit):
        groups = {}
        for name in names:
            groups.setdefault(id(self._sources[name]), []).append(name)
        ordered = chain.from_iterable(
            sorted(group, key=lambda name: self.info(name).offset)
            for group in groups.values()
        )
        self._visit(ordered, visit)

    def verify(self, names=None):
        """Verify the target's selected payloads from their original sources."""
        self._visit(names, lambda source, name: source._verify_tensor(name))

    def restore_module(self, module, *, streaming=False):
        """Verify the final checkpoint, then restore its initialized CPU state."""
        with self._access():
            targets = _restore_targets(self, module, streaming=streaming)
            self.verify()
            for source, group in self._groups(self):
                _restore_values(source, targets, group, streaming=streaming)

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
        """Load final-state tensors with an optional total CPU byte limit."""
        selected = _state_dict_selection(self, names, max_selection_bytes)
        state = OrderedDict()

        def read(source, name):
            state[name] = source.read(name)

        self._visit(selected, read)
        if self._metadata is not None:
            state._metadata = self.state_metadata
        return state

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
        """Transactionally load selected final-state tensors directly into a module."""
        with self._lock:
            if self._closed:
                raise ValueError("Delta overlay reader is closed")
            self._verify_revisions()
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
                visit_payloads=self._visit,
            )

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def extract_delta(
    base,
    deltas,
    destination,
    *,
    names=None,
    compression="raw",
    base_encryption_key=None,
    delta_encryption_key=None,
    delta_encryption_keys=None,
    destination_encryption_key=None,
    plaintext_output=False,
    expected_target_sha256=None,
    chunk_bytes=CHUNK_BYTES,
    max_index_bytes=MAX_INDEX_BYTES,
    timeout=DEFAULT_HTTP_TIMEOUT,
    s3_client=None,
):
    """Write selected final-state tensors without reading discarded payloads."""
    deltas, keys = _delta_sources(
        deltas, delta_encryption_key, delta_encryption_keys
    )
    key, chunk_bytes = _options(
        (base_encryption_key, *keys),
        destination_encryption_key,
        plaintext_output,
        chunk_bytes,
        compression,
    )
    destination = Path(destination)
    sources = [
        Path(source) for source in (base, *deltas) if _transport(source) is None
    ]
    for source in sources:
        _separate_paths(source, destination)

    with DeltaArchiveReader(
        base,
        deltas,
        base_encryption_key=base_encryption_key,
        delta_encryption_keys=keys,
        expected_target_sha256=expected_target_sha256,
        max_index_bytes=max_index_bytes,
        timeout=timeout,
        s3_client=s3_client,
    ) as reader:
        selected = _selection(reader, names)
        with ArchiveWriter(
            destination,
            compression=compression,
            state_metadata=reader.state_metadata,
            encryption_key=key,
        ) as writer:
            reader._visit(
                selected,
                lambda source, name: _copy(
                    writer, source, selected[name], chunk_bytes
                ),
            )
            for source in sources:
                _separate_paths(source, destination)
            reader._verify_revisions()
            reader.close()
    return destination
