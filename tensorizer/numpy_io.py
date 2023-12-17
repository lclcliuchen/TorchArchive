"""Import contiguous NumPy tensor files without materializing their arrays."""

import io
from contextlib import closing
from pathlib import Path

from .archive import CHUNK_BYTES, ArchiveWriter, _separate_paths
from .format import (
    DTYPES,
    ArchiveError,
    IntegrityError,
    check_name,
    tensor_nbytes,
)
from .shards import _assert_unchanged, _regular_file, _revision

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


def _payload(file, size, swap_lane):
    import numpy as np

    if not size:
        return
    with memoryview(bytearray(min(CHUNK_BYTES, size))) as buffer:
        while size:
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
        shape, fortran, dtype = _read_header(file)
        if fortran:
            raise ArchiveError("NumPy import requires a C-order array")
        archive_dtype, swap_lane = _native_dtype(dtype, opaque_dtype)
        size = tensor_nbytes(archive_dtype, shape)
        if file.tell() + size != initial.st_size:
            raise IntegrityError(
                "NumPy file size does not match its declared payload"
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
            message = "NumPy input changed during conversion"
            _assert_unchanged(file, initial, message)
            try:
                at_path = source.lstat()
            except FileNotFoundError:
                raise IntegrityError(message) from None
            if _revision(at_path) != _revision(initial):
                raise IntegrityError(message)
            _separate_paths(source, destination)
    return destination
