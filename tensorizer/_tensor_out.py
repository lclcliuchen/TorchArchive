"""Verify an indexed tensor before publishing into caller-owned storage."""

import operator
import os
import tempfile
from contextlib import closing

import torch

from ._module_select import (
    _copy_into,
    _Journal,
    _original_chunks,
    _raw_view,
    _signature,
    _value_chunks,
)
from .format import ArchiveError


def _check_destination(destination, info):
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
        or not destination.is_contiguous()
        or any(name is not None for name in getattr(destination, "names", ()))
    ):
        raise ArchiveError(
            "Tensor destination must be a writable contiguous CPU tensor"
        )
    if (
        tuple(destination.shape) != info.shape
        or str(destination.dtype).removeprefix("torch.") != info.dtype
    ):
        raise ArchiveError(
            f"Tensor destination shape or dtype differs from {info.name!r}"
        )


def _destination_chunks(reader, name, destination):
    with closing(reader.iter_bytes(name)) as payload:
        yield from _value_chunks(reader, name, destination.dtype, payload)


def _check_journal_budget(limit, nbytes, encrypted):
    if limit is None:
        return
    if isinstance(limit, bool):
        raise ValueError(
            "Tensor journal byte limit must be a nonnegative integer"
        )
    limit = operator.index(limit)
    if limit < 0:
        raise ValueError(
            "Tensor journal byte limit must be a nonnegative integer"
        )
    if encrypted:
        from ._aead import _physical_size

        nbytes = _physical_size(nbytes)
    required = 2 * nbytes
    if required > limit:
        raise ArchiveError(
            f"Tensor read requires {required} journal bytes, exceeding the limit of {limit}"
        )


def read_into(
    reader,
    name,
    destination,
    *,
    transactional=True,
    journal_dir=None,
    max_journal_bytes=None,
    read_raw=None,
):
    if type(transactional) is not bool:
        raise TypeError("transactional must be a boolean")
    info = reader.info(name)
    _check_destination(destination, info)
    _check_journal_budget(
        max_journal_bytes,
        info.nbytes if transactional else 0,
        transactional and reader._encrypted,
    )
    with torch.inference_mode(False), torch.no_grad():
        if transactional:
            _write_with_rollback(
                reader, name, destination, info.nbytes, journal_dir
            )
        elif read_raw is not None:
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
                _copy_into(destination, chunks)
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
            _copy_into(destination, prepared.chunks(candidate))
        except BaseException as error:
            try:
                _copy_into(destination, undo.chunks(original))
            except Exception:
                raise ArchiveError(
                    "Tensor read failed and the destination could not be rolled back"
                ) from error
            raise
