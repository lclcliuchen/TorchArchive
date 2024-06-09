"""Expose verified raw tensor storage as read-only NumPy views."""

import hashlib
import mmap
import os
import stat
from contextlib import ExitStack

from ._prefetch import _file_revision
from .format import ArchiveError, IntegrityError, _integer, check_name


def mapping_selection(reader, names):
    if isinstance(names, str):
        names = (names,)
    selected = {}
    for name in reader if names is None else names:
        check_name(name)
        if name in selected:
            raise ArchiveError(f"Tensor {name!r} was selected more than once")
        selected[name] = reader.info(name)
    return selected


def _verify_mapping(mapping, records, base, initial, descriptor):
    with memoryview(mapping) as view:
        for info, _, start in records:
            if info.nbytes:
                offset = start - base
                with view[offset : offset + info.nbytes] as data:
                    _check_digest(info, data)
            else:
                _check_digest(info, b"")
    current = os.fstat(descriptor)
    if (
        _file_revision(initial) != _file_revision(current)
        or initial.st_ctime_ns != current.st_ctime_ns
    ):
        raise IntegrityError("Archive changed while mapping selected tensors")


def _check_digest(info, data):
    if hashlib.sha256(data).hexdigest() != info.sha256:
        raise IntegrityError(
            f"Tensor {info.name!r} SHA-256 verification failed"
        )


def _array(mapping, info, dtype, offset):
    import numpy as np

    count = info.nbytes // dtype.itemsize
    if not count:
        return np.frombuffer(b"", dtype=dtype).reshape(info.shape)
    return np.frombuffer(
        mapping, dtype=dtype, offset=offset, count=count
    ).reshape(info.shape)


def map_raw_numpy(file, tensors, *, archive_offset, max_mapping_bytes):
    budget = (
        None
        if max_mapping_bytes is None
        else _integer(max_mapping_bytes, "NumPy mapping byte limit")
    )
    descriptor = file.fileno()
    initial = os.fstat(descriptor)
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError(
            "NumPy mapping requires a local regular archive file"
        )
    records = tuple(
        (info, dtype, archive_offset + info.offset) for info, dtype in tensors
    )
    if any(start + info.nbytes > initial.st_size for info, _, start in records):
        raise IntegrityError("Tensor extent exceeds the opened archive file")
    payloads = tuple(record for record in records if record[0].nbytes)
    if not payloads:
        for info, _, _ in records:
            _check_digest(info, b"")
        return {
            info.name: _array(None, info, dtype, 0)
            for info, dtype, _ in records
        }

    beginning = min(start for _, _, start in payloads)
    ending = max(start + info.nbytes for info, _, start in payloads)
    base = beginning - beginning % mmap.ALLOCATIONGRANULARITY
    length = ending - base
    if budget is not None and length > budget:
        raise ArchiveError(
            f"Selected tensors require a {length}-byte mapping, exceeding the limit of {budget}"
        )

    with ExitStack() as resources:
        mapping = mmap.mmap(
            descriptor, length, access=mmap.ACCESS_READ, offset=base
        )
        resources.callback(mapping.close)
        _verify_mapping(mapping, records, base, initial, descriptor)
        resources.pop_all()
    return {
        info.name: _array(mapping, info, dtype, start - base)
        for info, dtype, start in records
    }
