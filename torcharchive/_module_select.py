"""Selective module loading with verified preparation and in-place rollback."""

import math
import operator
import os
import sys
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack

import torch

from ._cuda_staging import _CudaStaging
from ._decode_prefetch import check_decode_workers
from ._module import (
    _destination,
    _registrations,
    _replacement,
    _TiedState,
    _unchanged,
)
from ._ranges import MAX_RANGE_BYTES
from .format import DTYPES, ArchiveError


def _paths(value, label):
    if isinstance(value, str):
        value = (value,)
    paths = tuple(value)
    if any(not isinstance(path, str) or not path for path in paths):
        raise ValueError(f"Module {label} require nonempty string paths")
    if len(set(paths)) != len(paths):
        raise ValueError(f"Module {label} contain duplicate paths")
    return paths


def _matches(name, path):
    return name == path or name.startswith(f"{path}.")


def _selection(reader, state, slots, names, prefixes, allow_missing_tied):
    if names is not None and prefixes is not None:
        raise ValueError("Choose tensor names or module prefixes for selection")
    if names is not None:
        selected = set(_paths(names, "tensor names"))
        expected = selected
        actual = selected & reader.keys()
        unavailable = selected - state.keys()
    else:
        if prefixes is None:
            expected, actual = set(state), set(reader)
        else:
            prefixes = _paths(prefixes, "prefixes")
            all_names = state.keys() | reader.keys()
            for prefix in prefixes:
                if not any(_matches(name, prefix) for name in all_names):
                    raise ArchiveError(
                        f"Unknown module state prefix {prefix!r}"
                    )
            expected = {
                name
                for name in state
                if any(_matches(name, p) for p in prefixes)
            }
            actual = {
                name
                for name in reader
                if any(_matches(name, p) for p in prefixes)
            }
        unavailable = actual - expected
    missing = expected - actual
    if missing and allow_missing_tied:
        stored = {}
        for name in reader:
            slot = slots.get(name)
            if slot is not None and state.get(name) is slot.tensor:
                stored.setdefault(id(slot.tensor), name)
        for name in tuple(missing):
            slot = slots.get(name)
            if slot is not None and state.get(name) is slot.tensor:
                representative = stored.get(id(slot.tensor))
                if representative is not None:
                    actual.add(representative)
                    missing.remove(name)
    if missing or unavailable:
        raise ArchiveError(
            f"Module state keys differ: missing {sorted(missing)!r}, "
            f"unexpected {sorted(unavailable)!r}"
        )
    return actual


def _placement_rules(state, device_map):
    if device_map is None:
        return {}
    if not isinstance(device_map, Mapping) or any(
        not isinstance(path, str) or not path for path in device_map
    ):
        raise TypeError(
            "Module device map requires named tensor or prefix rules"
        )
    for path in device_map:
        if not any(_matches(name, path) for name in state):
            raise ArchiveError(
                f"Device map contains an unknown module state path {path!r}"
            )
    return {path: _destination(device) for path, device in device_map.items()}


def _device_for_group(group, names, rules, default_device):
    choices = set()
    for name in names:
        rule = max(
            (path for path in rules if _matches(name, path)),
            key=len,
            default=None,
        )
        if rule is not None:
            choices.add(rules[rule])
    if len(choices) > 1:
        raise ArchiveError(
            f"Tied module tensors {group.names!r} map to different devices"
        )
    if choices:
        return next(iter(choices))
    if default_device is not None:
        return default_device
    return (
        torch.device("cpu")
        if group.original.is_meta
        else _destination(group.original.device)
    )


def _channel_last_format(tensor):
    if tensor.ndim == 4 and tensor.is_contiguous(
        memory_format=torch.channels_last
    ):
        return torch.channels_last
    if tensor.ndim == 5 and tensor.is_contiguous(
        memory_format=torch.channels_last_3d
    ):
        return torch.channels_last_3d
    return None


def _dtype_matches(archived, destination, policy):
    return archived == destination or (
        policy == "floating"
        and archived.is_floating_point
        and destination.is_floating_point
    )


def _validate_tensor(reader, slot, name, dtype_policy):
    tensor = slot.tensor
    if (
        type(tensor) not in (torch.Tensor, torch.nn.Parameter)
        or torch.nn.parameter.is_lazy(tensor)
        or tensor.layout != torch.strided
        or tensor.is_quantized
        or tensor.is_nested
        or tensor.is_conj()
        or tensor.is_neg()
        or (
            not tensor.is_contiguous()
            and (
                tensor.device.type not in ("cpu", "meta")
                or _channel_last_format(tensor) is None
            )
        )
        or (tensor.is_inference() and not tensor.is_meta)
    ):
        raise ArchiveError(
            f"Module tensor {name!r} requires writable registered state in a supported contiguous memory format"
        )
    info = reader.info(name)
    if tuple(tensor.shape) != info.shape:
        raise ArchiveError(
            f"Module tensor {name!r} shape differs from archive shape {info.shape}"
        )
    archived_dtype = getattr(torch, info.dtype, None)
    if not isinstance(archived_dtype, torch.dtype):
        raise ArchiveError(
            f"This PyTorch build does not support dtype {info.dtype!r}"
        )
    if not _dtype_matches(archived_dtype, tensor.dtype, dtype_policy):
        raise ArchiveError(
            f"Module tensor {name!r} dtype differs under the {dtype_policy!r} policy"
        )
    if str(tensor.dtype).removeprefix("torch.") not in DTYPES:
        raise ArchiveError(f"Unsupported module tensor dtype {tensor.dtype}")
    limit = reader._max_tensor_bytes
    if info.nbytes > limit:
        raise ArchiveError(
            f"Tensor {name!r} exceeds the materialization limit of {limit} bytes"
        )
    if tensor.numel() * tensor.element_size() > limit:
        raise ArchiveError(
            f"Target tensor {name!r} exceeds the materialization limit"
        )


def _metadata_matches(reader, state, names, complete):
    if reader._metadata is None:
        return True
    local = getattr(state, "_metadata", None) or {}
    if complete:
        return reader._metadata == local
    relevant = set()
    for name in names:
        components = name.split(".")
        relevant.update(
            ".".join(components[:n]) for n in range(len(components))
        )
    return all(
        reader._metadata[path] == local.get(path)
        for path in relevant
        if path in reader._metadata
    )


def _check_overlapping_storage(storage_ranges):
    for ranges in storage_ranges.values():
        furthest_end, furthest_name = 0, None
        selected_end, selected_name = 0, None
        for start, end, name, selected in sorted(ranges):
            previous_end, previous_name = (
                (furthest_end, furthest_name)
                if selected
                else (selected_end, selected_name)
            )
            if start < previous_end:
                raise ArchiveError(
                    f"Module tensors {previous_name!r} and {name!r} share storage through overlapping allocations"
                )
            if end > furthest_end:
                furthest_end, furthest_name = end, name
            if selected and end > selected_end:
                selected_end, selected_name = end, name


def _byte_span(tensor):
    width = tensor.element_size()
    first = tensor.storage_offset() * width
    span = (
        1
        + sum(
            (size - 1) * step
            for size, step in zip(tensor.shape, tensor.stride())
        )
        if tensor.numel()
        else 0
    )
    return first, first + span * width


def _check_registered_storage(slots, groups):
    seen = set()
    views, ranges, shared_meta = {}, {}, {}
    for name, slot in slots.items():
        tensor = slot.tensor
        identifier = id(tensor)
        if (
            identifier in seen
            or torch.nn.parameter.is_lazy(tensor)
            or tensor.layout != torch.strided
            or tensor.is_nested
        ):
            continue
        seen.add(identifier)
        storage = tensor.untyped_storage()
        group = groups.get(identifier)
        views.setdefault(storage, []).append((name, tensor, group))
        if not tensor.is_meta and tensor.numel():
            start, stop = _byte_span(tensor)
            address = storage.data_ptr()
            ranges.setdefault(tensor.device, []).append(
                (address + start, address + stop, name, group is not None)
            )
    for storage, members in views.items():
        if len(members) == 1:
            continue
        if all(
            group is not None and tensor.is_meta and group.device.type == "cpu"
            for _, tensor, group in members
        ):
            spans = []
            for name, tensor, _ in members:
                start, stop = _byte_span(tensor)
                if not 0 <= start <= stop <= storage.nbytes():
                    raise ArchiveError(
                        f"Module tensor {name!r} extends beyond its shared meta storage"
                    )
                if start < stop:
                    spans.append((start, stop, name, True))
                shared_meta[id(tensor)] = storage
            _check_overlapping_storage({storage: spans})
            continue
        for name, _, group in members:
            if group is not None and (
                not _in_place(group) or group.original.device.type != "cpu"
            ):
                raise ArchiveError(
                    f"Module tensor {name!r} shares storage through distinct tensors and requires in-place CPU loading or complete CPU materialization of the meta storage"
                )
    _check_overlapping_storage(ranges)
    return shared_meta


def _plan(
    reader,
    module,
    names,
    prefixes,
    dtype_policy,
    device,
    device_map,
    *,
    allow_missing_tied=False,
    max_selection_bytes=None,
    configure_payloads=None,
):
    if not isinstance(module, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    if dtype_policy not in ("exact", "floating"):
        raise ValueError("Module dtype policy must be 'exact' or 'floating'")
    state = module.state_dict(keep_vars=True)
    slots = _registrations(module)
    selected = _selection(
        reader, state, slots, names, prefixes, allow_missing_tied
    )
    place = _placement_rules(state, device_map)
    default_device = None if device is None else _destination(device)
    groups = {}
    for name in selected:
        slot = slots.get(name)
        if slot is None or slot.tensor is not state[name]:
            raise ArchiveError(
                f"Module tensor {name!r} must reference registered state"
            )
        groups.setdefault(id(slot.tensor), _TiedState(slot.tensor))

    payload_names = []
    module_names = {identifier: [] for identifier in groups}
    for name, tensor in state.items():
        if id(tensor) in groups:
            module_names[id(tensor)].append(name)
    for name, slot in slots.items():
        identifier = id(slot.tensor)
        group = groups.get(identifier)
        if group is not None:
            if type(slot.registry) not in (dict, OrderedDict):
                raise ArchiveError(
                    f"Module state {name!r} has a custom registration dictionary"
                )
            group.registrations[id(slot.registry), slot.key] = slot
    for name in reader:
        slot = slots.get(name)
        if slot is None or name not in state or id(slot.tensor) not in groups:
            continue
        if slot.tensor is not state[name]:
            raise ArchiveError(
                f"Module tensor {name!r} must reference registered state"
            )
        _validate_tensor(reader, slot, name, dtype_policy)
        groups[id(slot.tensor)].names.append(name)
        payload_names.append(name)
    if not _metadata_matches(
        reader, state, payload_names, names is None and prefixes is None
    ):
        raise ArchiveError(
            "Archive metadata differs from the selected module state metadata"
        )
    for identifier, group in groups.items():
        first, *aliases = group.names
        kinds = {slot.kind for slot in group.registrations.values()}
        if len(kinds) != 1 or ("_parameters" in kinds) != (
            type(group.original) is torch.nn.Parameter
        ):
            raise ArchiveError(
                f"Module state {first!r} has incompatible parameter and buffer registrations"
            )
        if aliases:
            infos = [reader.info(name) for name in group.names]
            digests = {info.sha256 for info in infos}
            if (
                any(info.dtype != infos[0].dtype for info in infos)
                or len(digests - {None}) > 1
            ):
                raise ArchiveError(
                    f"Archive tensors tied to {first!r} have conflicting payloads"
                )
            if None in digests and configure_payloads is None:
                raise ArchiveError(
                    f"Archive tensors tied to {first!r} require a payload equality check"
                )
        group.device = _device_for_group(
            group, module_names[identifier], place, default_device
        )
        if not group.original.is_contiguous() and group.device.type != "cpu":
            raise ArchiveError(
                "Channels-last module state requires a CPU destination"
            )
    shared_meta = _check_registered_storage(slots, groups)
    backing_sizes = [storage.nbytes() for storage in set(shared_meta.values())]
    if any(size > reader._max_tensor_bytes for size in backing_sizes):
        raise ArchiveError(
            "Shared meta storage exceeds the materialization limit"
        )
    if max_selection_bytes is not None:
        source_bytes = sum(reader.info(name).nbytes for name in payload_names)
        target_bytes = sum(backing_sizes) + sum(
            group.original.numel() * group.original.element_size()
            for identifier, group in groups.items()
            if identifier not in shared_meta
        )
        if max(source_bytes, target_bytes) > max_selection_bytes:
            raise ArchiveError(
                "Module selection exceeds its combined byte limit"
            )
    if configure_payloads is not None:
        configure_payloads(groups)
    return slots, groups, payload_names, shared_meta


def _value_chunks(reader, name, target_dtype, payload=None):
    info = reader.info(name)
    source_dtype = getattr(torch, info.dtype)
    width, lane = DTYPES[info.dtype]
    target_width = DTYPES[str(target_dtype).removeprefix("torch.")][0]
    if payload is None:
        payload = reader.iter_bytes(name)
    if source_dtype == target_dtype and (
        sys.byteorder == "little" or lane == 1
    ):
        yield from payload
        return
    piece_bytes = (MAX_RANGE_BYTES // max(width, target_width)) * width
    tail = b""
    for data in payload:
        data = tail + data
        usable = len(data) - len(data) % width
        for start in range(0, usable, piece_bytes):
            block = bytearray(data[start : min(start + piece_bytes, usable)])
            if sys.byteorder != "little" and lane > 1:
                import numpy as np

                np.frombuffer(block, dtype=f"u{lane}").byteswap(inplace=True)
            tensor = torch.frombuffer(block, dtype=source_dtype).to(
                dtype=target_dtype
            )
            yield tensor.view(torch.uint8).numpy().tobytes()
        tail = data[usable:]
    if tail:
        raise ArchiveError(
            f"Archive tensor {name!r} ended inside a dtype element"
        )


def _raw_view(tensor):
    return tensor.detach().as_strided((tensor.numel(),), (1,)).view(torch.uint8)


def _copy_into(tensor, chunks):
    target = _raw_view(tensor)
    offset = 0
    for data in chunks:
        chunk = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        end = offset + chunk.numel()
        target[offset:end].copy_(chunk)
        offset = end
    if offset != target.numel():
        raise ArchiveError(
            "Temporary tensor bytes do not match the target size"
        )


def _tensor_blocks(tensor, max_elements):
    if tensor.numel() <= max_elements:
        yield tensor
        return
    elements_per_row = math.prod(tensor.shape[1:])
    if elements_per_row > max_elements:
        for row in range(tensor.shape[0]):
            yield from _tensor_blocks(tensor[row], max_elements)
    else:
        step = max_elements // elements_per_row
        for row in range(0, tensor.shape[0], step):
            yield tensor.narrow(0, row, min(step, tensor.shape[0] - row))


def _copy_cpu_blocks(target, chunks):
    if any(name is not None for name in getattr(target, "names", ())):
        target = target.rename(None)
    if target.is_contiguous():
        _copy_into(target, chunks)
        return

    elements = MAX_RANGE_BYTES // target.element_size()
    scratch = torch.empty(
        min(elements, target.numel()), dtype=target.dtype, device="cpu"
    )
    remaining = memoryview(b"")
    for block in _tensor_blocks(target, elements):
        candidate = scratch[: block.numel()].reshape(block.shape)
        raw = candidate.reshape(-1).view(torch.uint8).numpy()
        with memoryview(raw) as destination:
            offset = 0
            while offset < len(destination):
                if not remaining:
                    data = next(chunks, None)
                    if data is None:
                        raise ArchiveError(
                            "Tensor bytes ended before the target was filled"
                        )
                    remaining = memoryview(data)
                width = min(len(remaining), len(destination) - offset)
                with remaining[:width] as part:
                    destination[offset : offset + width] = part
                remaining = remaining[width:]
                offset += width
        block.copy_(candidate)
    if remaining or next(chunks, None) is not None:
        raise ArchiveError("Tensor bytes exceed the target size")


def _original_chunks(tensor):
    if tensor.is_contiguous():
        raw = _raw_view(tensor)
        for offset in range(0, raw.numel(), MAX_RANGE_BYTES):
            yield raw[offset : offset + MAX_RANGE_BYTES].cpu().numpy().tobytes()
        return
    elements = MAX_RANGE_BYTES // tensor.element_size()
    for block in _tensor_blocks(tensor.detach(), elements):
        dense = block.contiguous()
        yield dense.reshape(-1).view(torch.uint8).numpy().tobytes()


def _check_journal_budget(limit, nbytes, encrypted, *, operation, files=2):
    if limit is None:
        return
    if isinstance(limit, bool):
        raise ValueError("Journal byte limit must be a nonnegative integer")
    limit = operator.index(limit)
    if limit < 0:
        raise ValueError("Journal byte limit must be a nonnegative integer")
    if encrypted:
        from ._aead import _physical_size

        nbytes = _physical_size(nbytes)
    required = files * nbytes
    if required > limit:
        raise ArchiveError(
            f"{operation} requires {required} journal bytes, exceeding the limit of {limit}"
        )


class _Journal:
    """Temporary bounded tensor storage, encrypted when the archive is encrypted."""

    def __init__(self, file, key):
        self.file = file
        self.key = key
        if key is not None:
            from ._aead import EncryptedWriter

            self.stream = EncryptedWriter(file, key)
        else:
            self.stream = file

    def put(self, chunks, size):
        offset = self.stream.tell()
        for data in chunks:
            if self.stream.write(data) != len(data):
                raise OSError("Short write in module load journal")
        if self.stream.tell() != offset + size:
            raise ArchiveError("Prepared tensor byte length is incorrect")
        return offset, size

    def seal(self):
        if self.key is not None:
            from ._aead import EncryptedReader

            self.stream.finish()
            self.file.flush()
            self.stream = EncryptedReader(self.file, self.key)
        else:
            self.file.flush()

    def chunks(self, span):
        offset, remaining = span
        self.stream.seek(offset)
        while remaining:
            width = min(remaining, MAX_RANGE_BYTES)
            data = self.stream.read(width)
            if len(data) != width:
                raise ArchiveError("Truncated module load journal")
            remaining -= width
            yield data


def _in_place(group):
    return not group.original.is_meta and group.original.device == group.device


def _signature(tensor):
    """Catch ordinary in-place updates and storage reassignment while staging."""
    return (
        None if tensor.is_inference() else tensor._version,
        tensor.untyped_storage(),
        tuple(tensor.shape),
        tensor.stride(),
        tensor.storage_offset(),
        tensor.dtype,
        tensor.device,
        tensor.requires_grad,
    )


def _prepare(
    names,
    slots,
    groups,
    journal,
    visit_payloads,
    staging,
    decode_workers,
    shared_meta,
):
    pending, replacements, backings = {}, {}, {}

    def visit(source, name, payload=None):
        identifier = id(slots[name].tensor)
        if identifier in pending or identifier in replacements:
            if payload is None:
                source._verify_tensor(name)
            else:
                for _ in payload:
                    pass
            return
        group = groups[identifier]
        original = group.original
        chunks = _value_chunks(source, name, original.dtype, payload)
        if _in_place(group):
            size = original.numel() * original.element_size()
            pending[identifier] = journal.put(chunks, size)
        else:
            storage = shared_meta.get(identifier)
            if storage is None:
                memory_format = (
                    torch.contiguous_format
                    if original.is_contiguous()
                    else _channel_last_format(original)
                )
                data = torch.empty(
                    original.shape,
                    dtype=original.dtype,
                    device=group.device,
                    memory_format=memory_format,
                )
            else:
                if storage not in backings:
                    backings[storage] = torch.zeros(
                        storage.nbytes(), dtype=torch.uint8, device="cpu"
                    )
                data = torch.empty(0, dtype=original.dtype, device="cpu").set_(
                    backings[storage].untyped_storage(),
                    original.storage_offset(),
                    original.shape,
                    original.stride(),
                )
            if staging.enabled_for(group.device):
                staging.copy(_raw_view(data), chunks)
            else:
                _copy_cpu_blocks(data, chunks)
            replacements[identifier] = _replacement(original, data)

    if decode_workers == 1:
        visit_payloads(names, visit)
    else:
        visit_payloads(names, visit, decode_workers=decode_workers)
    if journal is not None:
        journal.seal()
    return pending, replacements


def _publish(groups, pending, replacements, prepared, undo, originals):
    touched, registered = [], []
    try:
        for identifier, span in pending.items():
            touched.append(identifier)
            _copy_cpu_blocks(groups[identifier].original, prepared.chunks(span))
        for identifier, value in replacements.items():
            for slot in groups[identifier].registrations.values():
                registered.append(slot)
                slot.registry[slot.key] = value
    except BaseException as error:
        rollback_failed = False
        for slot in reversed(registered):
            slot.registry[slot.key] = slot.tensor
        for identifier in reversed(touched):
            try:
                _copy_cpu_blocks(
                    groups[identifier].original,
                    undo.chunks(originals[identifier]),
                )
            except Exception:
                rollback_failed = True
        if rollback_failed:
            raise ArchiveError(
                "Module load failed and one or more tensors could not be rolled back"
            ) from error
        raise


def load_into_module(
    reader,
    module,
    *,
    names,
    prefixes,
    dtype_policy,
    device,
    device_map,
    cuda_staging_buffers,
    decode_workers=1,
    visit_payloads=None,
    allow_missing_tied=False,
    max_selection_bytes=None,
    configure_payloads=None,
    journal_dir=None,
    max_journal_bytes=None,
):
    decode_workers = check_decode_workers(decode_workers)
    staging = _CudaStaging(cuda_staging_buffers)
    slots, groups, payload_names, shared_meta = _plan(
        reader,
        module,
        names,
        prefixes,
        dtype_policy,
        device,
        device_map,
        allow_missing_tied=allow_missing_tied,
        max_selection_bytes=max_selection_bytes,
        configure_payloads=configure_payloads,
    )
    in_place = [group.original for group in groups.values() if _in_place(group)]
    journal_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in in_place
    )
    _check_journal_budget(
        max_journal_bytes,
        journal_bytes,
        bool(in_place) and reader._encrypted,
        operation="Module load",
    )
    if visit_payloads is None:
        visit_payloads = reader._visit_module_payloads
    signatures = {
        identifier: _signature(group.original)
        for identifier, group in groups.items()
    }

    def check_unchanged():
        if not _unchanged(module, slots) or any(
            _signature(groups[identifier].original) != signature
            for identifier, signature in signatures.items()
        ):
            raise ArchiveError(
                "Module state changed during selective archive loading"
            )
        _check_registered_storage(slots, groups)

    with ExitStack() as resources, torch.inference_mode(False), torch.no_grad():
        prepared = undo = None
        if in_place:
            key = os.urandom(32) if reader._encrypted else None
            prepared = _Journal(
                resources.enter_context(
                    tempfile.TemporaryFile(dir=journal_dir)
                ),
                key,
            )
            undo = _Journal(
                resources.enter_context(
                    tempfile.TemporaryFile(dir=journal_dir)
                ),
                key,
            )
        with staging:
            pending, replacements = _prepare(
                payload_names,
                slots,
                groups,
                prepared,
                visit_payloads,
                staging,
                decode_workers,
                shared_meta,
            )
        check_unchanged()
        originals = {
            identifier: undo.put(
                _original_chunks(groups[identifier].original), size
            )
            for identifier, (_, size) in pending.items()
        }
        if undo is not None:
            undo.seal()
        check_unchanged()
        _publish(groups, pending, replacements, prepared, undo, originals)
    return module
