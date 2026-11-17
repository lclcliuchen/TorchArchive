"""Verify selected first-axis ranges from indexed Safetensors checkpoints."""

import hashlib
import json
import math
import os
import struct
import sys
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch

from ._mapped_numpy import _array_view, _mapping_budget, _open_mapping
from ._prefetch import coalesce_ranges, sequential_ranges
from ._ranges import MAX_RANGE_BYTES
from ._stream_region import BlockingInput
from .archive import (
    ArchiveWriter,
    _AtomicFile,
    _check_output_file,
    _copy_payload_bytes,
    _numpy_destination,
    _numpy_format,
    _numpy_output_header,
    _separate_paths,
    _write,
)
from .format import (
    DTYPES,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    _no_duplicate_fields,
)
from .rows import (
    _copy_sparse_rows,
    _DigestWriter,
    _gather_indices,
    _page_byte_ranges,
    _page_bytes,
    _row_index,
    _sparse_byte_ranges,
)
from .safetensors_index import (
    _check_fstat,
    _check_selected_snapshots,
    _CheckpointDirectory,
    _fingerprint,
    _group_selected_weights,
    _plan_import,
    _read_index,
    _require_member,
    _required_shard_header,
    _shard_header_pins,
    _shard_path,
)
from .safetensors_io import (
    _header_integer,
    _name,
    _noninteger_number,
    _open_local,
    _range_chunks,
    _read_exact,
    _selected_names,
    _selected_tensor_digests,
    _tensor_digest_map,
    _verify_source,
)
from .safetensors_remote import RemoteSafetensorsIndexReader, _TensorInfo

_MAGIC = b"TZSFROW\x01"
_HEADER = struct.Struct("<8sI")
_DIGEST_BYTES = hashlib.sha256().digest_size


@dataclass(frozen=True, slots=True)
class _Location:
    member: str
    header_sha256: str
    offset: int
    nbytes: int


def _require_reader(reader):
    if not isinstance(reader, RemoteSafetensorsIndexReader):
        raise TypeError("Expected a remote Safetensors index reader")


def _block_count(nbytes, block_bytes):
    return (nbytes + block_bytes - 1) // block_bytes


def _wire_location(path, shard, name):
    record = shard.records[name]
    if not record.shape:
        raise ArchiveError(f"Safetensors tensor {name!r} has no row axis")
    return _Location(
        "/".join(path),
        shard.header_sha256,
        shard.start + record.start,
        record.end - record.start,
    )


def build_safetensors_row_catalog(
    reader, destination, *, names, block_bytes=MAX_RANGE_BYTES
):
    """Build an anchored catalog from fully verified remote tensor payloads."""
    _require_reader(reader)
    block_bytes = _page_bytes(block_bytes)
    with reader._lock:
        if not reader._index_pinned:
            raise IntegrityError(
                "Catalog construction needs a trusted Safetensors index digest"
            )
        selected, groups = reader._select(names)
        if not selected:
            raise ArchiveError(
                "A Safetensors row catalog needs at least one tensor"
            )
        if any(
            reader._expected_header_digest(path) is None for path in groups
        ) or any(
            reader._expected_tensor_digest(name) is None for name in selected
        ):
            raise IntegrityError(
                "Catalog construction needs trusted shard-header and tensor digests"
            )

        locations = {}
        for name in sorted(selected):
            path = reader._weights[name]
            locations[name] = _wire_location(path, reader._shards[path], name)
        return _write_row_catalog(
            destination,
            reader._index_sha256,
            block_bytes,
            locations,
            partial(_catalog_tensor_blocks, reader, block_bytes),
        )


def _catalog_tensor_blocks(reader, block_bytes, name):
    chunk_bytes = MAX_RANGE_BYTES // block_bytes * block_bytes
    with closing(reader.iter_bytes(name, chunk_bytes=chunk_bytes)) as chunks:
        for chunk in chunks:
            with memoryview(chunk) as data:
                for offset in range(0, len(data), block_bytes):
                    with data[offset : offset + block_bytes] as block:
                        yield block


def _write_row_catalog(
    destination,
    index_digest,
    block_bytes,
    locations,
    tensor_blocks,
    *,
    check_source=None,
):
    manifest = {
        "index_sha256": index_digest,
        "block_bytes": block_bytes,
        "tensors": {
            name: [obj.member, obj.header_sha256, obj.offset, obj.nbytes]
            for name, obj in locations.items()
        },
    }
    document = json.dumps(
        manifest, ensure_ascii=True, separators=(",", ":")
    ).encode("ascii")
    count = sum(
        _block_count(item.nbytes, block_bytes) for item in locations.values()
    )
    if _HEADER.size + len(document) + count * _DIGEST_BYTES > MAX_INDEX_BYTES:
        raise ArchiveError("Safetensors row catalog exceeds the size limit")

    with _AtomicFile(destination) as output:
        writer = _DigestWriter(output.file)
        _write(writer, _HEADER.pack(_MAGIC, len(document)))
        _write(writer, document)
        for name, location in locations.items():
            size = 0
            with closing(tensor_blocks(name)) as blocks:
                for block in blocks:
                    if len(block) != min(block_bytes, location.nbytes - size):
                        raise IntegrityError(
                            f"Unexpected Safetensors block width for {name!r}"
                        )
                    _write(writer, hashlib.sha256(block).digest())
                    size += len(block)
            if size != location.nbytes:
                raise IntegrityError(f"Truncated Safetensors tensor {name!r}")
        if check_source is not None:
            check_source()
        output.commit()
    return writer.digest.hexdigest()


def build_local_safetensors_row_catalog(
    index,
    destination,
    *,
    names,
    block_bytes=MAX_RANGE_BYTES,
    expected_index_sha256=None,
    shard_header_sha256=None,
    tensor_sha256=None,
):
    """Fingerprint a trusted local Safetensors checkpoint for verified row access."""
    block_bytes = _page_bytes(block_bytes)
    index, destination = Path(index), Path(destination)
    _separate_paths(index, destination)
    directory = _CheckpointDirectory(index.parent.resolve(strict=True))
    index_member = (index.name,)
    file, initial = directory.open(index_member)
    with file:
        weights, sources, strings, total, index_digest = _read_index(
            file, initial, expected_index_sha256, include_sha256=True
        )
    selected = tuple(sorted(_selected_names(weights, names)))
    if not selected:
        raise ArchiveError(
            "A Safetensors row catalog needs at least one tensor"
        )
    groups = _group_selected_weights(weights, selected)
    digests = _selected_tensor_digests(
        selected, _tensor_digest_map(tensor_sha256)
    )
    headers = _shard_header_pins(shard_header_sha256)
    for path in groups:
        _separate_paths(directory.path.joinpath(*path), destination)
        if headers is not None:
            _required_shard_header(path, headers)
    shards, _ = _plan_import(
        directory,
        {path: sources[path] for path in groups},
        strings,
        total,
        complete=len(groups) == len(sources),
        header_digests=headers,
        include_header_sha256=True,
    )
    locations = {
        name: _wire_location(weights[name], shards[weights[name]], name)
        for name in selected
    }

    def tensor_blocks(name):
        path = weights[name]
        location = locations[name]
        shard = shards[path]
        expected = digests.get(name)
        digest = hashlib.sha256() if expected is not None else None
        with _require_member(directory, path, shard.snapshot) as file:
            for chunk in _range_chunks(
                file, location.offset, location.nbytes, block_bytes
            ):
                if digest is not None:
                    digest.update(chunk)
                yield chunk
            _check_fstat(file, shard.snapshot)
        if digest is not None and digest.hexdigest() != expected:
            raise IntegrityError(
                f"Safetensors tensor {name!r} failed SHA-256 verification"
            )

    def check_source():
        _check_selected_snapshots(
            directory, index, index_member, initial, shards
        )
        _separate_paths(index, destination)
        for path in groups:
            _separate_paths(directory.path.joinpath(*path), destination)

    return _write_row_catalog(
        destination,
        index_digest,
        block_bytes,
        locations,
        tensor_blocks,
        check_source=check_source,
    )


def _read_catalog(path, expected_sha256):
    expected_sha256 = _fingerprint(expected_sha256)
    file, initial = _open_local(path)
    with file:
        if not _HEADER.size < initial.st_size <= MAX_INDEX_BYTES:
            raise ArchiveError(
                "Safetensors row catalog is outside the size limit"
            )
        data = _read_exact(file, initial.st_size, "row catalog")
        _verify_source(file, path, initial)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise IntegrityError(
            "Safetensors row catalog SHA-256 does not match the trusted fingerprint"
        )

    magic, length = _HEADER.unpack_from(data)
    tables = _HEADER.size + length
    if magic != _MAGIC or not _HEADER.size < tables <= len(data):
        raise ArchiveError("Invalid Safetensors row catalog format")
    try:
        manifest = json.loads(
            data[_HEADER.size : tables].decode("utf-8"),
            object_pairs_hook=_no_duplicate_fields,
            parse_int=_header_integer,
            parse_float=_noninteger_number,
            parse_constant=_noninteger_number,
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ArchiveError(
            "Invalid Safetensors row catalog metadata"
        ) from error
    if not isinstance(manifest, dict) or manifest.keys() != {
        "index_sha256",
        "block_bytes",
        "tensors",
    }:
        raise ArchiveError("Invalid Safetensors row catalog fields")
    fingerprint = _fingerprint(manifest["index_sha256"])
    block_bytes = _page_bytes(manifest["block_bytes"])
    members = manifest["tensors"]
    if not isinstance(members, dict) or not members:
        raise ArchiveError(
            "A Safetensors row catalog needs at least one tensor"
        )

    locations = {}
    for name, item in members.items():
        _name(name)
        if not isinstance(item, list) or len(item) != 4:
            raise ArchiveError(
                "Invalid Safetensors row catalog tensor descriptor"
            )
        member, header, offset, nbytes = item
        _shard_path(member)
        if (
            type(offset) is not int
            or type(nbytes) is not int
            or not 8 <= offset <= MAX_OFFSET
            or not 0 <= nbytes <= MAX_OFFSET - offset
        ):
            raise ArchiveError("Invalid Safetensors row catalog tensor extent")
        locations[name] = (
            _Location(member, _fingerprint(header), offset, nbytes),
            tables,
        )
        tables += _block_count(nbytes, block_bytes) * _DIGEST_BYTES
        if tables > len(data):
            raise ArchiveError("Truncated Safetensors row catalog block table")
    if tables != len(data):
        raise ArchiveError("Safetensors row catalog has trailing data")
    return fingerprint, block_bytes, locations, data


def _row_bounds(height, nbytes, start, stop):
    first, last = _row_index(start), _row_index(stop)
    if not 0 <= first <= last <= height:
        raise ValueError(
            f"Safetensors row bounds must be between 0 and {height} in order"
        )
    return first, last, nbytes // height if height else 0


def _verify_row_block(name, block, table, data, expected):
    digest = table + block * _DIGEST_BYTES
    if (
        hashlib.sha256(data).digest()
        != expected[digest : digest + _DIGEST_BYTES]
    ):
        raise IntegrityError(
            f"Safetensors tensor {name!r} row block {block} failed SHA-256 verification"
        )


def _check_catalog_location(location, path, shard, name):
    if location != _wire_location(path, shard, name):
        raise IntegrityError(
            f"Safetensors row catalog header or extent mismatch for {name!r}"
        )


def map_safetensors_numpy_rows(
    index,
    catalog,
    name,
    start,
    stop,
    *,
    expected_sha256,
    allow_opaque=False,
    max_mapping_bytes=None,
):
    """Return a read-only NumPy map of verified contiguous local rows.

    The checkpoint files must stay immutable while the result is in use.
    Only the intersecting digest blocks are checked and mapped.
    """
    if not isinstance(allow_opaque, bool):
        raise TypeError("allow_opaque must be a boolean")

    def make_view(info, shape):
        dtype, _ = _numpy_format(info, allow_opaque=allow_opaque)
        dtype = dtype.newbyteorder("<")

        def view(mapping, offset):
            return _array_view(mapping, dtype, shape, offset)

        return view

    return _map_safetensors_rows(
        index,
        catalog,
        name,
        start,
        stop,
        expected_sha256=expected_sha256,
        max_mapping_bytes=max_mapping_bytes,
        make_view=make_view,
        copy_on_write=False,
    )


def map_safetensors_tensor_rows(
    index,
    catalog,
    name,
    start,
    stop,
    *,
    expected_sha256,
    max_mapping_bytes=None,
):
    """Return verified local rows as a copy-on-write CPU tensor.

    Keep the backing checkpoint files immutable throughout the view's lifetime.
    Edits to the returned tensor use private pages.
    """
    if sys.byteorder != "little":
        raise ArchiveError("PyTorch row mapping requires a little-endian CPU")

    def make_view(info, shape):
        dtype = getattr(torch, info.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ArchiveError(
                f"This PyTorch build does not support dtype {info.dtype!r}"
            )

        def view(mapping, offset):
            if mapping is None:
                return torch.empty(shape, dtype=dtype, device="cpu")
            return torch.frombuffer(
                mapping, dtype=dtype, count=math.prod(shape), offset=offset
            ).reshape(shape)

        return view

    return _map_safetensors_rows(
        index,
        catalog,
        name,
        start,
        stop,
        expected_sha256=expected_sha256,
        max_mapping_bytes=max_mapping_bytes,
        make_view=make_view,
        copy_on_write=True,
    )


@contextmanager
def _open_local_row_tensor(index, catalog, name, expected_sha256):
    index = Path(index)
    expected_index, block_bytes, locations, checksums = _read_catalog(
        Path(catalog), expected_sha256
    )
    location, table = locations[name]
    directory = _CheckpointDirectory(index.parent.resolve(strict=True))
    index_member = (index.name,)
    file, initial = directory.open(index_member)
    with file:
        weights, sources, strings, total = _read_index(
            file, initial, expected_index
        )
    path = weights[name]
    if path != _shard_path(location.member):
        raise IntegrityError(
            f"Safetensors row catalog member mismatch for {name!r}"
        )
    shards, _ = _plan_import(
        directory,
        {path: sources[path]},
        strings,
        total,
        complete=len(sources) == 1,
        header_digests={path: location.header_sha256},
        include_header_sha256=True,
    )
    shard = shards[path]
    _check_catalog_location(location, path, shard, name)
    record = shard.records[name]
    info = _TensorInfo(name, record.dtype, record.shape, location.nbytes, None)

    def verify(block, data):
        _verify_row_block(name, block, table, data, checksums)

    with _require_member(directory, path, shard.snapshot) as member:
        yield member, info, location.offset, block_bytes, verify
        _check_fstat(member, shard.snapshot)
    _check_selected_snapshots(directory, index, index_member, initial, shards)


def _map_safetensors_rows(
    index,
    catalog,
    name,
    start,
    stop,
    *,
    expected_sha256,
    max_mapping_bytes,
    make_view,
    copy_on_write,
):
    budget = _mapping_budget(max_mapping_bytes)
    with ExitStack() as mapping_scope:
        with _open_local_row_tensor(index, catalog, name, expected_sha256) as (
            member,
            info,
            offset,
            block_bytes,
            verify,
        ):
            first, last, row_bytes = _row_bounds(
                info.shape[0], info.nbytes, start, stop
            )
            shape = (last - first, *info.shape[1:])
            view = make_view(info, shape)
            if first == last or not row_bytes:
                return view(None, 0)
            first_block = first * row_bytes // block_bytes
            last_block = (last * row_bytes - 1) // block_bytes
            beginning = offset + first_block * block_bytes
            ending = offset + min(info.nbytes, (last_block + 1) * block_bytes)
            mapping, base = _open_mapping(
                member.fileno(),
                beginning,
                ending,
                budget,
                copy_on_write=copy_on_write,
            )
            mapping_scope.callback(mapping.close)
            with memoryview(mapping) as raw:
                for block in range(first_block, last_block + 1):
                    left = offset + block * block_bytes
                    right = min(left + block_bytes, ending)
                    with raw[left - base : right - base] as data:
                        verify(block, data)
        result = view(mapping, offset + first * row_bytes - base)
        mapping_scope.pop_all()
        return result


def _check_numpy_row_source(member, index, catalog, destination):
    import numpy as np

    array = destination
    while isinstance(array, np.ndarray):
        if isinstance(array, np.memmap) and array.filename is not None:
            with suppress(FileNotFoundError):
                target = Path(array.filename).stat()
                protected = (
                    (os.fstat(member.fileno()), "member"),
                    (Path(index).stat(), "index"),
                    (Path(catalog).stat(), "row catalog"),
                )
                for source, label in protected:
                    if os.path.samestat(source, target):
                        raise ArchiveError(
                            f"Row destination must be separate from the Safetensors {label}"
                        )
        array = array.base


def gather_safetensors_numpy_rows_into(
    index,
    catalog,
    name,
    indices,
    destination,
    *,
    expected_sha256,
    allow_opaque=False,
):
    """Verify sparse local rows into NumPy storage in requested order.

    Use a destination independent of the checkpoint. Discard or refill it
    after a payload error. Duplicate row IDs share the same block reads.
    """
    with _open_local_row_tensor(
        index, catalog, name, expected_sha256
    ) as source:
        member, info, *_ = source
        count = len(indices)
        raw, lane = _numpy_destination(
            info,
            destination,
            allow_opaque=allow_opaque,
            shape=(count, *info.shape[1:]),
        )
        _check_numpy_row_source(member, index, catalog, destination)
        height = info.shape[0]
        chosen = _gather_indices(
            indices, count, height, materialize=bool(raw.nbytes)
        )
        if raw.nbytes:
            with memoryview(raw) as target:
                _copy_local_sparse_rows(source, chosen, target)
    if lane > 1:
        raw.view(f"u{lane}").byteswap(inplace=True)
    return destination


def _copy_local_sparse_rows(source, indices, target):
    member, info, offset, block_bytes, verify = source
    payload = BlockingInput(member, block_bytes, "Safetensors")

    def read_block(block):
        start = block * block_bytes
        size = min(block_bytes, info.nbytes - start)
        member.seek(offset + start)
        data = payload.read_block(size, full=True)
        if len(data) != size:
            raise IntegrityError(
                f"Safetensors tensor {info.name!r} row block {block} is truncated"
            )
        verify(block, data)
        return data

    _copy_sparse_rows(
        info.nbytes // info.shape[0], indices, block_bytes, read_block, target
    )


class _NumpyPayloadFile:
    """Write selected row parts at their final offsets in a staged array."""

    def __init__(self, file, offset):
        self.file = file
        self.offset = offset

    def __setitem__(self, span, data):
        self.file.seek(self.offset + span.start)
        _write(self.file, data)


def _write_sparse_numpy_output(file, header, nbytes, fill):
    _write(file, header)
    if nbytes:
        fill(_NumpyPayloadFile(file, len(header)))
    if file.seek(0, os.SEEK_END) != len(header) + nbytes:
        raise IntegrityError(
            "NumPy row output does not match the selected size"
        )


def export_safetensors_numpy_rows(
    index,
    catalog,
    destination,
    name,
    indices,
    *,
    expected_sha256,
    allow_opaque=False,
):
    """Atomically export verified local sparse rows to a NumPy file."""
    index, catalog, destination = Path(index), Path(catalog), Path(destination)
    _separate_paths(index, destination)
    _separate_paths(catalog, destination)
    with ExitStack() as resources:
        with _open_local_row_tensor(
            index, catalog, name, expected_sha256
        ) as source:
            member, info, *_ = source
            _check_output_file(member, destination)
            count = len(indices)
            height = info.shape[0]
            row_bytes = info.nbytes // height if height else 0
            shape, nbytes = (count, *info.shape[1:]), count * row_bytes
            header = _numpy_output_header(
                info, shape, nbytes, allow_opaque=allow_opaque
            )
            chosen = _gather_indices(
                indices, count, height, materialize=bool(nbytes)
            )
            output = resources.enter_context(_AtomicFile(destination))
            _write_sparse_numpy_output(
                output.file,
                header,
                nbytes,
                partial(_copy_local_sparse_rows, source, chosen),
            )
            _check_output_file(member, destination)
        _separate_paths(index, destination)
        _separate_paths(catalog, destination)
        output.commit()
    return destination


class SafetensorsRowReader:
    """Borrow a remote reader and verify only the blocks used by a row slice."""

    def __init__(self, reader, catalog, *, expected_sha256):
        _require_reader(reader)
        self._catalog = Path(catalog)
        fingerprint, self._block_bytes, self._locations, self._data = (
            _read_catalog(self._catalog, expected_sha256)
        )
        with reader._lock:
            if reader._resources is None:
                raise ValueError("Remote Safetensors index reader is closed")
            if fingerprint != reader._index_sha256:
                raise IntegrityError(
                    "Safetensors row catalog belongs to a different index"
                )
            if self._locations.keys() - reader._weights.keys():
                raise IntegrityError(
                    "Safetensors row catalog names disagree with the index"
                )
        self._reader = reader

    def _bound_tensor(self, name):
        location, table = self._locations[name]
        reader = self._reader
        reader._select((name,))
        path = reader._weights[name]
        shard = reader._shards[path]
        record = shard.records[name]
        _check_catalog_location(location, path, shard, name)
        return path, shard, record, location, table

    def _selection(self, name, start, stop):
        path, shard, record, location, table = self._bound_tensor(name)
        first, last, row_bytes = _row_bounds(
            record.shape[0], location.nbytes, start, stop
        )
        shape = (last - first, *record.shape[1:])
        return (
            record.dtype,
            shape,
            (last - first) * row_bytes,
            self._blocks(
                name,
                path,
                shard,
                location,
                table,
                first * row_bytes,
                last * row_bytes,
            ),
        )

    def _read_block(self, name, location, table, block, *, read_at):
        offset = block * self._block_bytes
        size = min(self._block_bytes, location.nbytes - offset)
        data = read_at(location.offset + offset, size)
        _verify_row_block(name, block, table, data, self._data)
        return memoryview(data)

    def _blocks(self, name, path, shard, location, table, start, stop):
        if start == stop:
            return
        width = self._block_bytes
        blocks = range(start // width, (stop - 1) // width + 1)
        spans = _page_byte_ranges(
            blocks, width, location.offset, location.nbytes
        )
        with self._reader._open_shard(
            path, shard.identity, shard.size, pinned=True
        ) as (file, _, _):
            with sequential_ranges(coalesce_ranges(spans), file) as read:
                for block in blocks:
                    offset = block * width
                    data = self._read_block(
                        name, location, table, block, read_at=read
                    )
                    left = max(offset, start)
                    right = min(offset + len(data), stop)
                    yield data[left - offset : right - offset]

    def _check_selection_size(self, nbytes):
        if nbytes > min(
            self._reader._max_tensor_bytes, self._reader._selection_limit
        ):
            raise ArchiveError(
                "Safetensors row selection exceeds the materialization byte limit"
            )

    def _materialize(self, dtype, shape, nbytes, fill):
        torch_dtype = getattr(torch, dtype, None)
        if not isinstance(torch_dtype, torch.dtype):
            raise ArchiveError(
                f"This PyTorch build does not support dtype {dtype!r}"
            )
        try:
            result = torch.empty(shape, dtype=torch_dtype, device="cpu")
        except (RuntimeError, OverflowError) as error:
            raise ArchiveError(
                f"Cannot allocate Safetensors rows with shape {shape}"
            ) from error
        if nbytes:
            raw = result.reshape(-1).view(torch.uint8).numpy()
            with memoryview(raw) as target:
                fill(target)
            lane = DTYPES[dtype][1]
            if sys.byteorder != "little" and lane > 1:
                raw.view(f"u{lane}").byteswap(inplace=True)
        return result

    def read_rows(self, name, start, stop):
        """Return verified rows in a contiguous CPU tensor."""
        with self._reader._lock:
            dtype, shape, nbytes, blocks = self._selection(name, start, stop)
            self._check_selection_size(nbytes)

            def fill(target):
                with closing(blocks):
                    _copy_payload_bytes(target, blocks)

            return self._materialize(dtype, shape, nbytes, fill)

    def read_numpy_rows_into(
        self, name, start, stop, destination, *, allow_opaque=False
    ):
        """Verify a row range into caller-owned, writable NumPy storage.

        Discard or refill the destination if a payload read or verification fails.
        """
        with self._reader._lock:
            _, shape, _, blocks = self._selection(name, start, stop)
            raw, swap_lane = _numpy_destination(
                self._reader.info(name),
                destination,
                allow_opaque=allow_opaque,
                shape=shape,
            )
            with closing(blocks):
                _copy_payload_bytes(raw, blocks)
            if swap_lane > 1:
                raw.view(f"u{swap_lane}").byteswap(inplace=True)
        return destination

    def gather_rows(self, name, indices):
        """Return rows in request order, checking each selected block once."""
        return self._gather_rows(name, indices)

    def gather_numpy_rows_into(
        self, name, indices, destination, *, allow_opaque=False
    ):
        """Fill caller-owned NumPy rows in request order from verified blocks.

        Discard or refill the destination after any payload verification failure.
        """
        if destination is None:
            raise TypeError("Tensor destination must be a NumPy array")
        return self._gather_rows(
            name, indices, destination=destination, allow_opaque=allow_opaque
        )

    def export_numpy_rows(
        self, destination, name, indices, *, allow_opaque=False
    ):
        """Publish verified sparse remote rows as a standard NumPy file."""
        destination = Path(destination)
        _separate_paths(self._catalog, destination)
        return self._gather_rows(
            name, indices, output_path=destination, allow_opaque=allow_opaque
        )

    def _gather_rows(
        self,
        name,
        indices,
        *,
        destination=None,
        output_path=None,
        allow_opaque=False,
    ):
        with self._reader._lock:
            path, shard, record, location, table = self._bound_tensor(name)
            count = len(indices)
            height = record.shape[0]
            row_bytes = location.nbytes // height if height else 0
            nbytes = count * row_bytes
            shape = (count, *record.shape[1:])
            if output_path is not None:
                header = _numpy_output_header(
                    self._reader.info(name),
                    shape,
                    nbytes,
                    allow_opaque=allow_opaque,
                )
            elif destination is not None:
                raw, swap_lane = _numpy_destination(
                    self._reader.info(name),
                    destination,
                    allow_opaque=allow_opaque,
                    shape=shape,
                )
            else:
                self._check_selection_size(nbytes)
            chosen = _gather_indices(
                indices, count, height, materialize=bool(nbytes)
            )

            def fill(target):
                with self._reader._open_shard(
                    path, shard.identity, shard.size, pinned=True
                ) as (file, _, _):
                    order = chosen.argsort()
                    ranges = _sparse_byte_ranges(
                        chosen,
                        order,
                        row_bytes,
                        self._block_bytes,
                        location.offset,
                        location.nbytes,
                    )
                    with sequential_ranges(
                        coalesce_ranges(ranges), file
                    ) as read:
                        _copy_sparse_rows(
                            row_bytes,
                            chosen,
                            self._block_bytes,
                            partial(
                                self._read_block,
                                name,
                                location,
                                table,
                                read_at=read,
                            ),
                            target,
                            order=order,
                        )

            if output_path is not None:
                with _AtomicFile(output_path) as output:
                    _write_sparse_numpy_output(
                        output.file, header, nbytes, fill
                    )
                    _separate_paths(self._catalog, output_path)
                    output.commit()
                return output_path
            if destination is None:
                return self._materialize(record.dtype, shape, nbytes, fill)
            if nbytes:
                with memoryview(raw) as target:
                    fill(target)
                if swap_lane > 1:
                    raw.view(f"u{swap_lane}").byteswap(inplace=True)
            return destination

    def export_numpy_array(
        self, destination, name, start, stop, *, allow_opaque=False
    ):
        """Publish a NumPy row slice after verifying all selected remote blocks."""
        destination = Path(destination)
        _separate_paths(self._catalog, destination)
        with self._reader._lock:
            _, shape, nbytes, blocks = self._selection(name, start, stop)
            header = _numpy_output_header(
                self._reader.info(name),
                shape,
                nbytes,
                allow_opaque=allow_opaque,
            )
            with closing(blocks), _AtomicFile(destination) as output:
                _write(output.file, header)
                for block in blocks:
                    _write(output.file, block)
                _separate_paths(self._catalog, destination)
                output.commit()
        return destination

    def write_archive(
        self,
        destination,
        name,
        start,
        stop,
        *,
        compression="raw",
        encryption_key=None,
    ):
        """Stream verified rows to a standalone native archive and publish atomically."""
        destination = Path(destination)
        _separate_paths(self._catalog, destination)
        with self._reader._lock:
            dtype, shape, nbytes, blocks = self._selection(name, start, stop)
            with (
                closing(blocks),
                ArchiveWriter(
                    destination,
                    compression=compression,
                    encryption_key=encryption_key,
                ) as output,
            ):
                output._check_entry(name)
                output._append(name, dtype, shape, nbytes, blocks)
        return destination
