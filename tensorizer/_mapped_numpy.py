"""Expose verified raw tensor storage as a read-only NumPy view."""

import hashlib
import mmap
import os
import stat
from contextlib import ExitStack

from ._prefetch import _file_revision
from .format import ArchiveError, IntegrityError


def map_raw_numpy(file, info, dtype, *, archive_offset=0):
    import numpy as np

    descriptor = file.fileno()
    initial = os.fstat(descriptor)
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError(
            "NumPy mapping requires a local regular archive file"
        )
    start = archive_offset + info.offset
    length = info.nbytes
    if start + length > initial.st_size:
        raise IntegrityError("Tensor extent exceeds the opened archive file")

    if not length:
        if hashlib.sha256().hexdigest() != info.sha256:
            raise IntegrityError(
                f"Tensor {info.name!r} SHA-256 verification failed"
            )
        return np.frombuffer(b"", dtype=dtype).reshape(info.shape)

    displacement = start % mmap.ALLOCATIONGRANULARITY
    with ExitStack() as resources:
        mapping = mmap.mmap(
            descriptor,
            displacement + length,
            access=mmap.ACCESS_READ,
            offset=start - displacement,
        )
        resources.callback(mapping.close)
        with memoryview(mapping)[displacement:] as data:
            if hashlib.sha256(data).hexdigest() != info.sha256:
                raise IntegrityError(
                    f"Tensor {info.name!r} SHA-256 verification failed"
                )
        current = os.fstat(descriptor)
        if (
            _file_revision(initial) != _file_revision(current)
            or initial.st_ctime_ns != current.st_ctime_ns
        ):
            raise IntegrityError("Archive changed while mapping its tensor")
        array = np.frombuffer(
            mapping,
            dtype=dtype,
            offset=displacement,
            count=length // dtype.itemsize,
        )
        resources.pop_all()
    return array.reshape(info.shape)
