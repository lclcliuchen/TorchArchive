"""Verify an indexed tensor before publishing into caller-owned storage."""

import os
import tempfile
from contextlib import closing

import torch

from ._module_select import (
    _channel_last_format,
    _check_journal_budget,
    _copy_cpu_blocks,
    _dtype_matches,
    _Journal,
    _original_chunks,
    _raw_view,
    _signature,
    _value_chunks,
)
from .format import DTYPES, ArchiveError


def _check_destination(destination, info, dtype_policy):
    if (
        type(destination) not in (torch.Tensor, torch.nn.Parameter)
        or torch.nn.parameter.is_lazy(destination)
        or destination.device.type != "cpu"
        or destination.layout != torch.strided
        or destination.is_quantized
        or destination.is_nested
        or destination.is_conj()
        or destination.is_neg()
        or destination.is_inference()
        or (
            not destination.is_contiguous()
            and _channel_last_format(destination) is None
        )
        or any(name is not None for name in getattr(destination, "names", ()))
    ):
        raise ArchiveError(
            "Tensor destination must be a writable CPU tensor in a supported contiguous memory format"
        )
    archived_dtype = getattr(torch, info.dtype, None)
    if (
        tuple(destination.shape) != info.shape
        or not isinstance(archived_dtype, torch.dtype)
        or str(destination.dtype).removeprefix("torch.") not in DTYPES
        or not _dtype_matches(archived_dtype, destination.dtype, dtype_policy)
    ):
        raise ArchiveError(
            f"Tensor destination shape or dtype differs from {info.name!r}"
        )


def _destination_chunks(reader, name, destination):
    with closing(reader.iter_bytes(name)) as payload:
        yield from _value_chunks(reader, name, destination.dtype, payload)


def read_into(
    reader,
    name,
    destination,
    *,
    transactional=True,
    dtype_policy="exact",
    journal_dir=None,
    max_journal_bytes=None,
    read_raw=None,
):
    if type(transactional) is not bool:
        raise TypeError("transactional must be a boolean")
    if dtype_policy not in ("exact", "floating"):
        raise ValueError("Tensor dtype policy must be 'exact' or 'floating'")
    info = reader.info(name)
    _check_destination(destination, info, dtype_policy)
    nbytes = destination.numel() * destination.element_size()
    _check_journal_budget(
        max_journal_bytes,
        nbytes if transactional else 0,
        transactional and reader._encrypted,
        operation="Tensor read",
    )
    with torch.inference_mode(False), torch.no_grad():
        if transactional:
            _write_with_rollback(reader, name, destination, nbytes, journal_dir)
        elif (
            read_raw is not None
            and destination.is_contiguous()
            and destination.dtype == getattr(torch, info.dtype)
        ):
            target = _raw_view(destination)
            try:
                read_raw(target.numpy())
            finally:
                if target.numel():
                    _increment_version(destination, target)
        else:
            with closing(
                _destination_chunks(reader, name, destination)
            ) as chunks:
                _copy_cpu_blocks(destination, chunks)
    return destination


def _increment_version(destination, raw):
    # The file wrote through a NumPy buffer outside PyTorch dispatch.
    increment = getattr(torch.autograd.graph, "increment_version", None)
    if increment is None:
        raw[:1].add_(0)
    else:
        increment(destination)


def _write_with_rollback(reader, name, destination, nbytes, journal_dir):
    signature = _signature(destination)
    key = os.urandom(32) if reader._encrypted else None
    with (
        tempfile.TemporaryFile(dir=journal_dir) as prepared_file,
        tempfile.TemporaryFile(dir=journal_dir) as undo_file,
    ):
        prepared, undo = _Journal(prepared_file, key), _Journal(undo_file, key)
        with closing(_destination_chunks(reader, name, destination)) as chunks:
            candidate = prepared.put(chunks, nbytes)
        prepared.seal()
        if _signature(destination) != signature:
            raise ArchiveError("Tensor destination changed during archive read")
        original = undo.put(_original_chunks(destination), nbytes)
        undo.seal()
        if _signature(destination) != signature:
            raise ArchiveError("Tensor destination changed during archive read")
        try:
            _copy_cpu_blocks(destination, prepared.chunks(candidate))
        except BaseException as error:
            try:
                _copy_cpu_blocks(destination, undo.chunks(original))
            except Exception:
                raise ArchiveError(
                    "Tensor read failed and the destination could not be rolled back"
                ) from error
            raise
