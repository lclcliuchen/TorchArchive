"""Verify and map shared byte ranges for local tensor views."""

import hashlib
import math
import mmap
import os
import stat
import sys
from collections import OrderedDict
from contextlib import ExitStack

from ._prefetch import _file_revision
from .format import DTYPES, ArchiveError, IntegrityError, _integer, check_name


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
        for info, start in records:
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


def _array_view(mapping, dtype, shape, offset=0):
    import numpy as np

    count = math.prod(shape)
    if not count:
        return np.frombuffer(b"", dtype=dtype).reshape(shape)
    return np.frombuffer(
        mapping, dtype=dtype, offset=offset, count=count
    ).reshape(shape)


def _mapping_budget(value):
    return (
        None if value is None else _integer(value, "Tensor mapping byte limit")
    )


def _aligned_start(offset):
    return offset - offset % mmap.ALLOCATIONGRANULARITY


def _payload_bounds(records):
    payloads = [
        (start, start + info.nbytes) for info, start in records if info.nbytes
    ]
    if not payloads:
        return None
    return min(start for start, _ in payloads), max(
        stop for _, stop in payloads
    )


def _reserve_mapping_bytes(remaining, tensors):
    if remaining is None:
        return None
    bounds = _payload_bounds((info, info.offset) for info in tensors)
    if bounds is None:
        return remaining
    beginning, ending = bounds
    required = ending - _aligned_start(beginning)
    if required > remaining:
        raise ArchiveError(
            f"Shard mapping requires {required} bytes with {remaining} left in the total mapping limit"
        )
    return remaining - required


def _open_mapping(
    descriptor, beginning, ending, budget, *, copy_on_write=False
):
    base = _aligned_start(beginning)
    length = ending - base
    if budget is not None and length > budget:
        raise ArchiveError(
            f"Selected tensors require a {length}-byte mapping, exceeding the limit of {budget}"
        )
    access = mmap.ACCESS_COPY if copy_on_write else mmap.ACCESS_READ
    return (
        mmap.mmap(descriptor, length, access=access, offset=base),
        base,
    )


def _map_verified_storage(
    file, tensors, *, archive_offset, max_mapping_bytes, copy_on_write=False
):
    budget = _mapping_budget(max_mapping_bytes)
    descriptor = file.fileno()
    initial = os.fstat(descriptor)
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError(
            "Tensor mapping requires a local regular archive file"
        )
    records = tuple((info, archive_offset + info.offset) for info in tensors)
    if any(start + info.nbytes > initial.st_size for info, start in records):
        raise IntegrityError("Tensor extent exceeds the opened archive file")
    bounds = _payload_bounds(records)
    if bounds is None:
        for info, _ in records:
            _check_digest(info, b"")
        return None, 0

    beginning, ending = bounds
    with ExitStack() as resources:
        mapping, base = _open_mapping(
            descriptor, beginning, ending, budget, copy_on_write=copy_on_write
        )
        resources.callback(mapping.close)
        _verify_mapping(mapping, records, base, initial, descriptor)
        resources.pop_all()
    return mapping, archive_offset - base


def map_raw_numpy(file, tensors, *, archive_offset, max_mapping_bytes):
    mapping, bias = _map_verified_storage(
        file,
        (info for info, _ in tensors),
        archive_offset=archive_offset,
        max_mapping_bytes=max_mapping_bytes,
    )
    return {
        info.name: _array_view(mapping, dtype, info.shape, info.offset + bias)
        for info, dtype in tensors
    }


def map_raw_torch(file, tensors, *, archive_offset, max_mapping_bytes):
    import torch

    if sys.byteorder != "little":
        raise ArchiveError("PyTorch mapping requires a little-endian CPU")
    selected = {}
    for info in tensors:
        dtype = getattr(torch, info.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ArchiveError(
                f"This PyTorch build does not support dtype {info.dtype!r}"
            )
        selected[info.name] = info, dtype
    mapping, bias = _map_verified_storage(
        file,
        (info for info, _ in selected.values()),
        archive_offset=archive_offset,
        max_mapping_bytes=max_mapping_bytes,
        copy_on_write=True,
    )
    result = OrderedDict()
    for name, (info, dtype) in selected.items():
        if info.nbytes:
            count = info.nbytes // DTYPES[info.dtype][0]
            result[name] = torch.frombuffer(
                mapping, dtype=dtype, count=count, offset=info.offset + bias
            ).reshape(info.shape)
        else:
            result[name] = torch.empty(info.shape, dtype=dtype, device="cpu")
    return result
