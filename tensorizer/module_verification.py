"""Compare registered model values with an indexed checkpoint without restoring it."""

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

import torch

from ._module import _registrations, _unchanged
from ._module_select import _matches, _metadata_matches, _paths, _signature
from .archive import CHUNK_BYTES, ArchiveReader, _little_endian_chunks
from .format import DTYPES, ArchiveError

_Status = Literal[
    "match",
    "missing_model",
    "missing_archive",
    "unsupported",
    "shape",
    "dtype",
    "value",
]


@dataclass(frozen=True, slots=True)
class ModuleTensorVerification:
    """Result for one selected state name."""

    name: str
    status: _Status


@dataclass(frozen=True, slots=True)
class ModuleVerification:
    """Read-only comparison result for selected model state."""

    tensors: tuple[ModuleTensorVerification, ...]
    metadata_matches: bool | None
    payloads_verified: bool

    @property
    def matches(self):
        """Whether all selected tensor values and recorded metadata matched."""
        return self.metadata_matches is not False and all(
            entry.status == "match" for entry in self.tensors
        )


def _selected(reader, state, names, prefixes):
    if names is not None and prefixes is not None:
        raise ValueError("Choose tensor names or module prefixes for selection")
    if names is not None:
        return _paths(names, "tensor names")
    combined = dict.fromkeys((*reader, *state))
    if prefixes is None:
        return tuple(combined)
    prefixes = _paths(prefixes, "prefixes")
    found = set()
    selected = []
    for name in combined:
        matches = [prefix for prefix in prefixes if _matches(name, prefix)]
        if matches:
            selected.append(name)
            found.update(matches)
    missing = set(prefixes) - found
    if missing:
        raise ArchiveError(
            f"Unknown module state prefixes: {sorted(missing)!r}"
        )
    return tuple(selected)


def _blocks(tensor, max_elements):
    if tensor.numel() <= max_elements:
        yield tensor
        return
    elements_per_row = math.prod(tensor.shape[1:])
    if elements_per_row > max_elements:
        for row in range(tensor.shape[0]):
            yield from _blocks(tensor[row], max_elements)
    else:
        step = max_elements // elements_per_row
        for row in range(0, tensor.shape[0], step):
            yield tensor.narrow(0, row, min(step, tensor.shape[0] - row))


def _value_digest(tensor, dtype):
    width, lane = DTYPES[dtype]
    digest = hashlib.sha256()
    for block in _blocks(tensor.detach(), max(1, CHUNK_BYTES // width)):
        contiguous = block.resolve_conj().resolve_neg().contiguous()
        for chunk in _little_endian_chunks(contiguous, lane):
            digest.update(chunk)
    return digest.hexdigest()


def _supported(tensor, slot):
    return (
        slot is not None
        and slot.tensor is tensor
        and type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and not torch.nn.parameter.is_lazy(tensor)
        and tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and not tensor.is_quantized
        and not tensor.is_nested
        and not tensor.is_inference()
    )


def verify_module(
    reader, module, *, names=None, prefixes=None, verify_payloads=True
):
    """Check registered CPU module state against an open indexed reader.

    By default, verify selected stored payloads before comparing registered
    values and metadata. Pass verify_payloads=False to compare against only
    the reader's loaded index. Model values are hashed in bounded blocks.
    """
    from .delta_overlay import DeltaArchiveReader
    from .shards import ShardedArchiveReader

    if isinstance(reader, ArchiveReader):
        closed = reader._file.closed
    elif isinstance(reader, (ShardedArchiveReader, DeltaArchiveReader)):
        closed = reader._closed
    else:
        raise TypeError(
            "Module verification requires a native checkpoint reader"
        )
    if closed:
        raise ValueError("Checkpoint reader is closed")
    if not isinstance(module, torch.nn.Module):
        raise TypeError("Module verification requires a torch.nn.Module")
    if not isinstance(verify_payloads, bool):
        raise TypeError("verify_payloads must be a boolean")

    slots = _registrations(module)
    state = module.state_dict(keep_vars=True)
    selected = _selected(reader, state, names, prefixes)
    present = tuple(name for name in selected if name in reader)
    signatures = {}
    for name in present:
        tensor = state.get(name)
        if _supported(tensor, slots.get(name)):
            signatures[name] = _signature(tensor)
    if verify_payloads:
        reader.verify(present)

    results, digests = [], {}
    with torch.no_grad():
        for name in selected:
            if name not in state:
                status = "missing_model"
            elif name not in reader:
                status = "missing_archive"
            elif name not in signatures:
                status = "unsupported"
            else:
                info = reader.info(name)
                tensor = state[name]
                dtype = str(tensor.dtype).removeprefix("torch.")
                if tuple(tensor.shape) != info.shape:
                    status = "shape"
                elif dtype != info.dtype:
                    status = "dtype"
                else:
                    identifier = id(tensor)
                    if identifier not in digests:
                        digests[identifier] = _value_digest(tensor, dtype)
                    status = (
                        "match"
                        if digests[identifier] == info.sha256
                        else "value"
                    )
            results.append(ModuleTensorVerification(name, status))

    if not _unchanged(module, slots) or any(
        _signature(state[name]) != signature
        for name, signature in signatures.items()
    ):
        raise ArchiveError("Module state changed during verification")
    metadata = reader.state_metadata
    metadata_matches = (
        _metadata_matches(
            reader, state, selected, names is None and prefixes is None
        )
        if metadata is not None
        else None
    )
    return ModuleVerification(tuple(results), metadata_matches, verify_payloads)
