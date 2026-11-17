"""Prepare verified archive weights before filling registered meta state."""

import sys
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from ._cuda_staging import _CudaStaging
from ._decode_prefetch import check_decode_workers
from .format import ArchiveError


@dataclass(frozen=True, slots=True)
class _Registration:
    owner: torch.nn.Module
    kind: str
    registry: dict
    key: str
    tensor: torch.Tensor


@dataclass(slots=True)
class _TiedState:
    original: torch.Tensor
    names: list[str] = field(default_factory=list)
    registrations: dict[tuple[int, str], _Registration] = field(
        default_factory=dict
    )
    device: torch.device | None = None


def _registrations(module):
    slots = {}
    for prefix, owner in module.named_modules(remove_duplicate=False):
        prefix = f"{prefix}." if prefix else ""
        for kind in ("_parameters", "_buffers"):
            registry = getattr(owner, kind)
            for key, tensor in registry.items():
                if tensor is not None:
                    slots[prefix + key] = _Registration(
                        owner, kind, registry, key, tensor
                    )
    return slots


def _destination(device):
    if not isinstance(device, (str, torch.device)):
        raise ValueError(
            "Hydration devices must be strings or torch.device values"
        )
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError("Invalid module hydration device") from error
    if device.type == "cpu" and device.index in (None, 0):
        return torch.device("cpu")
    if device.type == "cuda":
        if sys.byteorder != "little" or not torch.cuda.is_available():
            raise ArchiveError("CUDA is unavailable for archive hydration")
        index = (
            torch.cuda.current_device()
            if device.index is None
            else device.index
        )
        if not 0 <= index < torch.cuda.device_count():
            raise ArchiveError(
                f"CUDA device {index} is unavailable for archive hydration"
            )
        return torch.device("cuda", index)
    raise ValueError("Hydration requires a CPU or CUDA destination")


def _check_target(tensor, info):
    if (
        type(tensor) not in (torch.Tensor, torch.nn.Parameter)
        or torch.nn.parameter.is_lazy(tensor)
        or not tensor.is_meta
        or tensor.layout != torch.strided
        or tensor.is_quantized
        or tensor.is_nested
        or tensor.is_neg()
        or tensor.is_conj()
        or not tensor.is_contiguous()
    ):
        raise ArchiveError(
            f"Module tensor {info.name!r} must be a contiguous registered meta tensor"
        )
    dtype = str(tensor.dtype).removeprefix("torch.")
    if tuple(tensor.shape) != info.shape or dtype != info.dtype:
        raise ArchiveError(
            f"Module tensor {info.name!r} has shape {tuple(tensor.shape)} and dtype {dtype}, "
            f"expected shape {info.shape} and dtype {info.dtype}"
        )


def _check_storage_aliases(slots, groups):
    seen = {}
    checked = set()
    for name, slot in slots.items():
        tensor = slot.tensor
        identifier = id(tensor)
        if identifier in checked:
            continue
        checked.add(identifier)
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or torch.nn.parameter.is_lazy(tensor)
            or not tensor.is_meta
            or tensor.layout != torch.strided
        ):
            continue
        storage = tensor.untyped_storage()
        first_name, first_identifier = seen.setdefault(
            storage, (name, identifier)
        )
        if first_identifier != identifier and (
            first_identifier in groups or identifier in groups
        ):
            raise ArchiveError(
                f"Module tensors {first_name!r} and {name!r} share storage through distinct meta tensors"
            )


def _plan(reader, module, device, device_map, *, materializing=True):
    if not isinstance(module, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module initialized on meta")
    default_device = _destination(device)
    if device_map is None:
        device_map = {}
    if not isinstance(device_map, Mapping) or any(
        not isinstance(name, str) for name in device_map
    ):
        raise TypeError("Device map must map archive tensor names to devices")
    unknown = sorted(device_map.keys() - reader.keys())
    if unknown:
        raise ArchiveError(
            f"Device map contains unknown archive tensor names: {unknown!r}"
        )
    placement = {
        name: _destination(value) for name, value in device_map.items()
    }
    state = module.state_dict(keep_vars=True)
    missing, unexpected = sorted(state.keys() - reader.keys()), sorted(
        reader.keys() - state.keys()
    )
    if missing or unexpected:
        raise ArchiveError(
            f"Module state keys differ: missing {missing!r}, unexpected {unexpected!r}"
        )
    if reader._metadata is not None and reader._metadata != getattr(
        state, "_metadata", None
    ):
        raise ArchiveError(
            "Archive metadata differs from the module state metadata"
        )

    slots = _registrations(module)
    groups = {}
    for name in reader:
        slot = slots.get(name)
        if slot is None or slot.tensor is not state[name]:
            raise ArchiveError(
                f"Module tensor {name!r} must reference registered state"
            )
        info = reader.info(name)
        _check_target(slot.tensor, info)
        if materializing:
            reader._check_materialization_limit(info)
        groups.setdefault(
            id(slot.tensor), _TiedState(slot.tensor)
        ).names.append(name)

    _check_storage_aliases(slots, groups)
    for slot in slots.values():
        group = groups.get(id(slot.tensor))
        if group is not None:
            group.registrations[id(slot.registry), slot.key] = slot

    for group in groups.values():
        first, *aliases = group.names
        kinds = {slot.kind for slot in group.registrations.values()}
        if len(kinds) != 1 or ("_parameters" in kinds) != (
            type(group.original) is torch.nn.Parameter
        ):
            raise ArchiveError(
                f"Module state {first!r} has incompatible parameter and buffer registrations"
            )
        for slot in group.registrations.values():
            if type(slot.registry) not in (dict, OrderedDict):
                raise ArchiveError(
                    f"Module state {first!r} has a custom registration dictionary"
                )
        if any(
            reader.info(name).sha256 != reader.info(first).sha256
            for name in aliases
        ):
            raise ArchiveError(
                f"Archive tensors tied to {first!r} have conflicting payloads"
            )
        choices = {placement[name] for name in group.names if name in placement}
        if len(choices) > 1:
            raise ArchiveError(
                f"Tied module tensors {group.names!r} map to different devices"
            )
        group.device = next(iter(choices), default_device)
    return slots, groups


def _copy_to_device(reader, name, original, device, staging, chunks):
    if device.type == "cpu":
        tensor = (
            reader.read(name)
            if chunks is None
            else reader._read_tensor(name, chunks)
        )
    else:
        try:
            tensor = torch.empty(
                original.shape, dtype=original.dtype, device=device
            )
        except (RuntimeError, OverflowError) as error:
            raise ArchiveError(
                f"Cannot allocate module tensor {name!r} on {device}"
            ) from error
        destination = tensor.reshape(-1).view(torch.uint8)
        if chunks is None:
            chunks = reader.iter_bytes(name)
        if staging.enabled_for(device):
            staging.copy(destination, chunks)
        else:
            offset = 0
            for data in chunks:
                chunk = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                destination[offset : offset + chunk.numel()].copy_(chunk)
                offset += chunk.numel()

    return _replacement(original, tensor)


def _replacement(original, tensor):
    if tensor.stride() != original.stride():
        tensor = tensor.as_strided(original.shape, original.stride())
    if type(original) is torch.nn.Parameter:
        return torch.nn.Parameter(tensor, requires_grad=original.requires_grad)
    tensor.requires_grad_(original.requires_grad)
    if isinstance(original, getattr(torch.nn, "Buffer", ())):
        return torch.nn.Buffer(tensor, persistent=original.persistent)
    return tensor


def _unchanged(module, previous):
    current = _registrations(module)
    return current.keys() == previous.keys() and all(
        current[name].owner is slot.owner
        and current[name].registry is slot.registry
        and current[name].tensor is slot.tensor
        for name, slot in previous.items()
    )


def _publish_module(module, slots, groups, staged):
    if not _unchanged(module, slots):
        raise ArchiveError(
            "Module registrations changed during archive hydration"
        )
    for identifier, group in groups.items():
        for slot in group.registrations.values():
            slot.registry[slot.key] = staged[identifier]
    return module


def hydrate_mapped_module(reader, module, map_state):
    slots, groups = _plan(reader, module, "cpu", None, materializing=False)
    mapped = {}
    staged = {}
    try:
        with torch.inference_mode(False), torch.no_grad():
            mapped = map_state()
            for identifier, group in groups.items():
                staged[identifier] = _replacement(
                    group.original, mapped[group.names[0]]
                )
        return _publish_module(module, slots, groups, staged)
    except BaseException:
        mapped.clear()
        staged.clear()
        raise


def hydrate_module(
    reader, module, *, device, device_map, cuda_staging_buffers, decode_workers
):
    decode_workers = check_decode_workers(decode_workers)
    staging = _CudaStaging(cuda_staging_buffers)
    slots, groups = _plan(reader, module, device, device_map)
    staged = {}

    def stage(source, name, chunks=None):
        identifier = id(slots[name].tensor)
        if identifier in staged:
            if chunks is None:
                source.verify(name)
            else:
                for _ in chunks:
                    pass
        else:
            group = groups[identifier]
            staged[identifier] = _copy_to_device(
                source, name, group.original, group.device, staging, chunks
            )

    try:
        with torch.inference_mode(False), torch.no_grad(), staging:
            reader._visit_module_payloads(
                reader, stage, decode_workers=decode_workers
            )
        return _publish_module(module, slots, groups, staged)
    except BaseException:
        staged.clear()
        raise
