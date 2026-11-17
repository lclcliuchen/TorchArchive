"""Stream NumPy arrays and files into native tensor encoding."""

import copy
import io
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .archive import (
    CHUNK_BYTES,
    ArchiveWriter,
    _hex_digest,
    _separate_paths,
    _state_tensor_codecs,
)
from .format import (
    CODECS,
    DTYPES,
    ArchiveError,
    IntegrityError,
    check_name,
    encode_index,
    tensor_nbytes,
)
from .shards import (
    _assert_unchanged,
    _cancel_if_requested,
    _check_split_options,
    _filename,
    _pack_records,
    _publish_shard_generation,
    _regular_file,
    _revision,
    _verify_written_shard,
)

_MAX_HEADER_BYTES = 10_000


def _read_header(file):
    from numpy.lib import format as npy

    try:
        version = npy.read_magic(file)
        if version == (1, 0):
            width, parse = 2, npy.read_array_header_1_0
        elif version == (2, 0):
            width, parse = 4, npy.read_array_header_2_0
        else:
            raise ArchiveError(
                "NumPy import requires a version 1.0 or 2.0 .npy file"
            )
        length = file.read(width)
        size = int.from_bytes(length, "little")
        if len(length) != width or not 1 <= size <= _MAX_HEADER_BYTES:
            raise ArchiveError(
                "NumPy header exceeds its byte limit or is truncated"
            )
        header = file.read(size)
        if len(header) != size:
            raise ArchiveError("Truncated NumPy array header")
        return parse(io.BytesIO(length + header))
    except ArchiveError:
        raise
    except (
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        SyntaxError,
    ) as error:
        raise ArchiveError(f"Invalid NumPy array header: {error}") from error


def _payload(file, size, swap_lane, *, cancel=None):
    import numpy as np

    if not size:
        return
    with memoryview(bytearray(min(CHUNK_BYTES, size))) as buffer:
        while size:
            _cancel_if_requested(cancel)
            count = min(size, len(buffer))
            with buffer[:count] as block:
                received = 0
                while received < count:
                    with block[received:] as remainder:
                        got = file.readinto(remainder)
                    if not got:
                        raise IntegrityError("Truncated NumPy array payload")
                    received += got
                if swap_lane > 1:
                    np.frombuffer(block, dtype=f"u{swap_lane}").byteswap(
                        inplace=True
                    )
                yield block
            size -= count


def _native_dtype(dtype, opaque_dtype):
    if dtype.fields is not None or dtype.subdtype is not None:
        raise ArchiveError("NumPy import requires a plain scalar dtype")
    if opaque_dtype is None:
        if dtype.kind not in "biufc" or dtype.name not in DTYPES:
            raise ArchiveError(f"Unsupported NumPy dtype {dtype!s}")
        width, lane = DTYPES[dtype.name]
        if dtype.itemsize != width:
            raise ArchiveError(f"Unsupported NumPy dtype {dtype!s}")
        return dtype.name, lane if dtype.newbyteorder(">") == dtype else 1
    if (
        dtype.kind != "V"
        or not isinstance(opaque_dtype, str)
        or opaque_dtype not in DTYPES
        or DTYPES[opaque_dtype][0] != dtype.itemsize
    ):
        raise ArchiveError("Opaque NumPy items require a matching native dtype")
    return opaque_dtype, 1


def _numpy_array(array, opaque_dtype):
    import numpy as np

    if not isinstance(array, np.ndarray):
        raise TypeError("Archive input must be a NumPy array")
    array = np.asarray(array)
    dtype, swap_lane = _native_dtype(array.dtype, opaque_dtype)
    wire_dtype = array.dtype.newbyteorder("<") if swap_lane > 1 else array.dtype
    return array, dtype, wire_dtype


def _numpy_array_chunks(array, wire_dtype):
    import numpy as np

    if array.flags.c_contiguous and array.dtype == wire_dtype:
        yield array.reshape(-1).view(np.uint8)
        return

    count = CHUNK_BYTES // wire_dtype.itemsize
    with np.nditer(
        array,
        flags=("buffered", "external_loop", "zerosize_ok"),
        op_flags=("readonly",),
        op_dtypes=(wire_dtype,),
        buffersize=count,
        order="C",
        casting="equiv",
    ) as ordered:
        for block in ordered:
            for start in range(0, block.size, count):
                values = block[start : start + count]
                if values.flags.c_contiguous:
                    yield values.view(np.uint8)
                else:
                    yield values.tobytes()


def _numpy_file_layout(file, initial, opaque_dtype, *, allow_fortran=False):
    shape, fortran, dtype = _read_header(file)
    if fortran and not allow_fortran:
        raise ArchiveError("NumPy import requires a C-order array")
    archive_dtype, swap_lane = _native_dtype(dtype, opaque_dtype)
    size = tensor_nbytes(archive_dtype, shape)
    if file.tell() + size != initial.st_size:
        raise IntegrityError(
            "NumPy file size does not match its declared payload"
        )
    return shape, archive_dtype, swap_lane, size, dtype, fortran


def _check_numpy_input(file, source, initial):
    message = "NumPy input changed during conversion"
    _assert_unchanged(file, initial, message)
    try:
        at_path = source.lstat()
    except FileNotFoundError:
        raise IntegrityError(message) from None
    if _revision(at_path) != _revision(initial):
        raise IntegrityError(message)


def import_numpy_array(
    source,
    destination,
    name,
    *,
    compression="raw",
    encryption_key=None,
    opaque_dtype=None,
    expected_sha256=None,
):
    """Stream one NumPy C-order array into an atomically published archive.

    The optional digest identifies the canonical little-endian tensor payload.
    Plain void items require the intended native dtype to be specified.
    """
    check_name(name)
    source, destination = Path(source), Path(destination)
    _separate_paths(source, destination)
    file, initial = _regular_file(source)
    with file:
        shape, archive_dtype, swap_lane, size, _, _ = _numpy_file_layout(
            file, initial, opaque_dtype
        )
        with ArchiveWriter(
            destination, compression=compression, encryption_key=encryption_key
        ) as writer:
            with closing(_payload(file, size, swap_lane)) as chunks:
                writer.add_bytes(
                    name,
                    archive_dtype,
                    shape,
                    chunks,
                    expected_sha256=expected_sha256,
                )
            _check_numpy_input(file, source, initial)
            _separate_paths(source, destination)
    return destination


@dataclass(frozen=True, slots=True)
class _NumpyShardInput:
    name: str
    path: Path
    shape: tuple[int, ...]
    dtype: str
    swap_lane: int
    nbytes: int
    payload_offset: int
    revision: tuple
    numpy_dtype: object
    fortran: bool


def _shard_numpy_payload(file, source, cancel):
    if not source.fortran:
        yield from _payload(
            file, source.nbytes, source.swap_lane, cancel=cancel
        )
        return
    if not source.nbytes:
        return

    import numpy as np

    values = np.memmap(
        file,
        dtype=source.numpy_dtype,
        mode="r",
        offset=source.payload_offset,
        shape=source.shape,
        order="F",
    )
    wire_dtype = values.dtype
    if source.swap_lane > 1:
        wire_dtype = wire_dtype.newbyteorder("<")
    with closing(_numpy_array_chunks(values, wire_dtype)) as chunks:
        for chunk in chunks:
            _cancel_if_requested(cancel)
            yield chunk


def import_numpy_shards(
    sources,
    manifest,
    *,
    max_shard_bytes,
    compression="raw",
    tensor_compression=None,
    encryption_key=None,
    opaque_dtypes=None,
    expected_sha256=None,
    state_metadata=None,
    cancel=None,
):
    """Stream named local NumPy files directly into verified native shards.

    The source mapping determines tensor order. Optional digests identify
    canonical little-endian C-order values, including for Fortran-order files.
    """
    if not isinstance(sources, Mapping):
        raise TypeError(
            "Expected a mapping from tensor names to NumPy file paths"
        )
    if compression not in CODECS:
        raise ValueError(f"Compression must be one of {CODECS}")
    manifest, budget = _check_split_options(
        manifest, max_shard_bytes, compression, encryption_key, False, cancel
    )
    codecs = _state_tensor_codecs(sources, tensor_compression)
    for mapping, label in (
        (opaque_dtypes, "Opaque dtypes"),
        (expected_sha256, "Expected SHA-256 digests"),
    ):
        if mapping is not None and (
            not isinstance(mapping, Mapping)
            or any(name not in sources for name in mapping)
        ):
            raise ValueError(f"{label} must map known NumPy tensor names")
    opaque_dtypes = dict(opaque_dtypes or {})
    digests = {
        name: _hex_digest(digest, "NumPy tensor")
        for name, digest in (expected_sha256 or {}).items()
    }
    metadata = copy.deepcopy(state_metadata)
    encode_index((), metadata)

    def records():
        for name, source in sources.items():
            _cancel_if_requested(cancel)
            check_name(name)
            path = Path(source)
            _separate_paths(path, manifest)
            file, initial = _regular_file(path)
            with file:
                shape, dtype, swap_lane, size, numpy_dtype, fortran = (
                    _numpy_file_layout(
                        file,
                        initial,
                        opaque_dtypes.get(name),
                        allow_fortran=True,
                    )
                )
                payload_offset = file.tell()
                _check_numpy_input(file, path, initial)
            yield _NumpyShardInput(
                name,
                path,
                shape,
                dtype,
                swap_lane,
                size,
                payload_offset,
                _revision(initial),
                numpy_dtype,
                fortran,
            )

    groups = _pack_records(records(), budget, cancel)

    def check_revision(file, source, initial):
        if _revision(initial) != source.revision:
            raise IntegrityError(
                f"NumPy input {source.name!r} changed before publication"
            )
        _check_numpy_input(file, source.path, initial)

    def write_shards(directory):
        verified = []
        for number, group in enumerate(groups, start=1):
            path = directory / _filename(number, encryption_key is not None)
            with ArchiveWriter(
                path, compression=compression, encryption_key=encryption_key
            ) as writer:
                entries = []
                for source in group:
                    _cancel_if_requested(cancel)
                    file, initial = _regular_file(source.path)
                    with file:
                        check_revision(file, source, initial)
                        file.seek(source.payload_offset)
                        with closing(
                            _shard_numpy_payload(file, source, cancel)
                        ) as blocks:
                            digest = digests.get(source.name)
                            entries.append(
                                writer.add_bytes(
                                    source.name,
                                    source.dtype,
                                    source.shape,
                                    blocks,
                                    compression=codecs.get(source.name),
                                    expected_sha256=(
                                        digest.hex() if digest else None
                                    ),
                                )
                            )
                        check_revision(file, source, initial)
            verified.append(
                _verify_written_shard(path, entries, encryption_key, cancel)
            )
        return verified

    def finish_sources():
        for group in groups:
            for source in group:
                _cancel_if_requested(cancel)
                file, initial = _regular_file(source.path)
                with file:
                    check_revision(file, source, initial)
                _separate_paths(source.path, manifest)

    return _publish_shard_generation(
        manifest,
        budget,
        metadata,
        encryption_key,
        write_shards,
        finish_sources,
        cancel,
    )


def _import_numpy_manifest(
    source, manifest, *, max_shard_bytes, compression, encryption_key
):
    from .raw import _read_tensor_entries

    source, manifest = Path(source), Path(manifest)
    _separate_paths(source, manifest)
    entries, metadata = _read_tensor_entries(source, "NumPy shard input")
    directory = source.parent.resolve(strict=True)
    paths, opaque, digests, codecs = {}, {}, {}, {}
    required = {"name", "file"}
    allowed = required | {"opaque_dtype", "sha256", "compression"}
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not required <= entry.keys() <= allowed
        ):
            raise ArchiveError("Invalid NumPy shard input descriptor")
        name = check_name(entry["name"])
        if name in paths:
            raise ArchiveError(f"Duplicate tensor name {name!r}")
        filename = entry["file"]
        if (
            not isinstance(filename, str)
            or "\0" in filename
            or "\\" in filename
        ):
            raise ArchiveError("NumPy shard inputs require relative file paths")
        relative = Path(filename)
        if (
            relative.is_absolute()
            or relative.drive
            or not relative.parts
            or ".." in relative.parts
        ):
            raise ArchiveError("NumPy shard inputs require relative file paths")
        path = directory / relative
        try:
            resolved = path.resolve(strict=True)
        except RuntimeError as error:
            raise ArchiveError(
                "Could not resolve the NumPy shard input path"
            ) from error
        if not resolved.is_relative_to(directory):
            raise ArchiveError(
                "NumPy shard input escapes its manifest directory"
            )
        paths[name] = path
        if "opaque_dtype" in entry:
            opaque[name] = entry["opaque_dtype"]
        if "sha256" in entry:
            digests[name] = entry["sha256"]
        if "compression" in entry:
            codecs[name] = entry["compression"]
    return import_numpy_shards(
        paths,
        manifest,
        max_shard_bytes=max_shard_bytes,
        compression=compression,
        encryption_key=encryption_key,
        tensor_compression=codecs,
        opaque_dtypes=opaque,
        expected_sha256=digests,
        state_metadata=metadata,
    )
