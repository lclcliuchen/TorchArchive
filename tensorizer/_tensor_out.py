"""Verify an indexed tensor before publishing into caller-owned storage."""

import os
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack, closing
from itertools import pairwise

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
    _check_dtype_policy(dtype_policy)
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
            _write_with_rollback(
                reader, [(name, destination, nbytes)], journal_dir
            )
        else:
            _fill_direct(reader, name, destination, info, read_raw)
    return destination


def _fill_direct(reader, name, destination, info, read_raw):
    if (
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
        with closing(_destination_chunks(reader, name, destination)) as chunks:
            _copy_cpu_blocks(destination, chunks)


def _increment_version(destination, raw):
    # The file wrote through a NumPy buffer outside PyTorch dispatch.
    increment = getattr(torch.autograd.graph, "increment_version", None)
    if increment is None:
        raw[:1].add_(0)
    else:
        increment(destination)


def _check_dtype_policy(dtype_policy):
    if dtype_policy not in ("exact", "floating"):
        raise ValueError("Tensor dtype policy must be 'exact' or 'floating'")


def read_into_many(
    reader,
    destinations,
    *,
    transactional=True,
    dtype_policy="exact",
    journal_dir=None,
    max_journal_bytes=None,
    stage_payloads=True,
    visit_payloads=None,
    allow_raw=False,
):
    if not isinstance(destinations, Mapping):
        raise TypeError("Tensor destinations must map names to CPU tensors")
    if type(transactional) is not bool:
        raise TypeError("transactional must be a boolean")
    if type(stage_payloads) is not bool:
        raise TypeError("stage_payloads must be a boolean")
    _check_dtype_policy(dtype_policy)
    targets, ranges = [], []
    for name, destination in destinations.items():
        _check_destination(destination, reader.info(name), dtype_policy)
        nbytes = destination.numel() * destination.element_size()
        targets.append((name, destination, nbytes))
        if nbytes:
            start = destination.data_ptr()
            ranges.append((start, start + nbytes, name))
    ranges.sort(key=lambda span: span[0])
    for (_, end, left), (start, _, right) in pairwise(ranges):
        if start < end:
            raise ArchiveError(
                f"Tensor destinations {left!r} and {right!r} overlap"
            )
    _check_journal_budget(
        max_journal_bytes,
        sum(nbytes for _, _, nbytes in targets) if transactional else 0,
        transactional and bool(targets) and reader._encrypted,
        operation="Batch tensor read",
        files=2 if stage_payloads else 1,
    )
    if targets:
        with torch.inference_mode(False), torch.no_grad():
            if transactional:
                _write_with_rollback(
                    reader,
                    targets,
                    journal_dir,
                    stage_payloads=stage_payloads,
                    visit_payloads=visit_payloads,
                )
            else:
                outputs = {
                    name: destination for name, destination, _ in targets
                }

                def fill(source, name):
                    info = source.info(name)
                    read_raw = (
                        source._local_raw_reader(info, native_order=True)
                        if allow_raw
                        else None
                    )
                    _fill_direct(source, name, outputs[name], info, read_raw)

                _visit_batch(reader, outputs, fill, visit_payloads)
    return destinations


def _visit_batch(reader, outputs, visit, visit_payloads):
    if visit_payloads is None:
        for name in outputs:
            visit(reader, name)
    else:
        visit_payloads(tuple(outputs), visit)


def _write_with_rollback(
    reader,
    targets,
    journal_dir,
    *,
    stage_payloads=True,
    visit_payloads=None,
):
    signatures = [_signature(destination) for _, destination, _ in targets]
    outputs = {
        name: (destination, nbytes) for name, destination, nbytes in targets
    }

    def check_destinations():
        for (_, destination, _), signature in zip(targets, signatures):
            if _signature(destination) != signature:
                raise ArchiveError(
                    "Tensor destination changed during archive read"
                )

    def visit_all(visit):
        _visit_batch(reader, outputs, visit, visit_payloads)

    key = os.urandom(32) if reader._encrypted else None
    with ExitStack() as resources:

        def open_journal():
            file = resources.enter_context(
                tempfile.TemporaryFile(dir=journal_dir)
            )
            return _Journal(file, key)

        candidates = {}
        if stage_payloads:
            prepared = open_journal()

            def stage(source, name):
                destination, nbytes = outputs[name]
                with closing(
                    _destination_chunks(source, name, destination)
                ) as chunks:
                    candidates[name] = prepared.put(chunks, nbytes)

            visit_all(stage)
            prepared.seal()
        else:
            visit_all(lambda source, name: source._verify_tensor(name))
        check_destinations()
        undo = open_journal()
        originals = {
            name: undo.put(_original_chunks(destination), nbytes)
            for name, destination, nbytes in targets
        }
        undo.seal()
        check_destinations()
        touched = []

        def write(name, chunks):
            destination, _ = outputs[name]
            touched.append((destination, originals[name]))
            _copy_cpu_blocks(destination, chunks)

        def replay(source, name):
            destination, _ = outputs[name]
            with closing(
                _destination_chunks(source, name, destination)
            ) as chunks:
                write(name, chunks)

        try:
            if stage_payloads:
                for name in outputs:
                    write(name, prepared.chunks(candidates[name]))
            else:
                visit_all(replay)
        except BaseException as error:
            rollback_failed = False
            for destination, original in reversed(touched):
                try:
                    _copy_cpu_blocks(destination, undo.chunks(original))
                except Exception:
                    rollback_failed = True
            if rollback_failed:
                raise ArchiveError(
                    "Tensor read failed and a destination could not be rolled back"
                ) from error
            raise
