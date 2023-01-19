"""Verify an indexed tensor before publishing into caller-owned storage."""

import os
import tempfile
from contextlib import closing

import torch

from ._module_select import (
    _copy_into,
    _Journal,
    _original_chunks,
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


def read_into(reader, name, destination):
    info = reader.info(name)
    _check_destination(destination, info)
    signature = _signature(destination)
    key = os.urandom(32) if reader._encrypted else None
    with (
        tempfile.TemporaryFile() as prepared_file,
        tempfile.TemporaryFile() as undo_file,
        torch.inference_mode(False),
        torch.no_grad(),
    ):
        prepared, undo = _Journal(prepared_file, key), _Journal(undo_file, key)
        with (
            closing(reader.iter_bytes(name)) as payload,
            closing(
                _value_chunks(reader, name, destination.dtype, payload)
            ) as chunks,
        ):
            candidate = prepared.put(chunks, info.nbytes)
        prepared.seal()
        if _signature(destination) != signature:
            raise ArchiveError("Tensor destination changed during archive read")
        original = undo.put(_original_chunks(destination), info.nbytes)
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
    return destination
