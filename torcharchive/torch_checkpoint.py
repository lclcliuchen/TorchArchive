"""Explicit interoperability for structured PyTorch training checkpoints."""

import base64
import binascii
import json
import os
import pickle
import pickletools
import re
import stat
import struct
import threading
import zipfile
from collections import OrderedDict
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from ._http import DEFAULT_HTTP_TIMEOUT
from .archive import (
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveReader,
    ArchiveWriter,
    _AtomicFile,
    _positive_integer,
    _separate_paths,
)
from .format import (
    DTYPES,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    tensor_nbytes,
)

_MARKER = "__torcharchive_torch_checkpoint__"
_VERSION = 1
_MAX_DEPTH = 64
_MAX_NODES = 250_000
_FLOAT = struct.Struct(">d")


@dataclass(frozen=True, slots=True)
class TorchCheckpointPlan:
    """Storage and object counts from the validated checkpoint index."""

    path_count: int
    object_count: int
    storage_count: int
    storage_bytes: int
    stored_payload_bytes: int
    fits_storage_limit: bool


@dataclass(frozen=True, slots=True)
class TorchCheckpointTensorInfo:
    """The shape, layout and backing storage of a checkpoint tensor."""

    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    storage_name: str
    storage_bytes: int
    requires_grad: bool
    parameter: bool


@dataclass(frozen=True, slots=True)
class TorchCheckpointNode:
    """Index-only description of a checkpoint object at a typed path."""

    kind: str
    keys: tuple[str | int | bool | None, ...] | None = None
    length: int | None = None
    tensor: TorchCheckpointTensorInfo | None = None
    value_type: str | None = None


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value <= MAX_OFFSET


def _primitive(value):
    return (
        value is None
        or type(value) in (str, bool)
        or _integer(value, -MAX_OFFSET - 1)
    )


def _mapping_items(entries):
    if not isinstance(entries, (list, tuple)):
        raise ArchiveError("Checkpoint mapping must contain a list of pairs")
    keys = set()
    for pair in entries:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ArchiveError("Invalid pair in checkpoint mapping")
        key, value = pair
        if not _primitive(key) or key in keys:
            raise ArchiveError(
                "Checkpoint mapping keys must be distinct strings, signed 64-bit integers, booleans or None"
            )
        keys.add(key)
        yield key, value


def _geometry(dtype, shape, stride, offset, storage_count):
    tensor_nbytes(dtype, shape)
    if (
        not isinstance(stride, (tuple, list))
        or len(stride) != len(shape)
        or any(not _integer(step) for step in stride)
        or not _integer(offset)
        or offset > storage_count
    ):
        raise ArchiveError("Invalid checkpoint tensor stride or storage offset")
    if (
        all(shape)
        and offset
        + sum((length - 1) * step for length, step in zip(shape, stride))
        >= storage_count
    ):
        raise ArchiveError("Checkpoint tensor view exceeds its storage")


def _tensor_geometry(tensor):
    if (
        torch.nn.parameter.is_lazy(tensor)
        or tensor.device.type != "cpu"
        or tensor.layout != torch.strided
        or tensor.is_quantized
        or tensor.is_nested
        or tensor.is_conj()
        or tensor.is_neg()
        or any(name is not None for name in getattr(tensor, "names", ()))
    ):
        raise ArchiveError(
            "Checkpoint tensors must be unnamed dense CPU tensors with ordinary strides"
        )
    if vars(tensor):
        raise ArchiveError(
            "Checkpoint tensors cannot carry custom Python attributes"
        )
    dtype = str(tensor.dtype).removeprefix("torch.")
    if dtype not in DTYPES:
        raise ArchiveError(
            f"Unsupported checkpoint tensor dtype {tensor.dtype}"
        )
    storage = tensor.untyped_storage()
    elements, remainder = divmod(storage.nbytes(), tensor.element_size())
    if remainder:
        raise ArchiveError("Checkpoint storage has a partial dtype element")
    shape, stride, offset = (
        tuple(tensor.shape),
        tensor.stride(),
        tensor.storage_offset(),
    )
    _geometry(dtype, shape, stride, offset, elements)
    return storage, elements, shape, stride, offset


class _Encoder:
    def __init__(self, limit):
        self.nodes = []
        self.storages = {}
        self.memo = {}
        self.active = set()
        self.limit = limit
        self.total_bytes = 0
        self.metadata_bytes = 0

    def _add(self, node):
        if len(self.nodes) >= _MAX_NODES:
            raise ArchiveError("Checkpoint exceeds the object count limit")
        self.metadata_bytes += (
            len(json.dumps(node, ensure_ascii=True, separators=(",", ":"))) + 1
        )
        if self.metadata_bytes > MAX_INDEX_BYTES:
            raise ArchiveError(
                "Checkpoint exceeds the graph metadata byte limit"
            )
        self.nodes.append(node)
        return len(self.nodes) - 1

    def encode(self, value, depth=0):
        if depth > _MAX_DEPTH:
            raise ArchiveError("Checkpoint exceeds the nesting limit")
        kind = type(value)
        if _primitive(value):
            if kind is str and len(value) > MAX_INDEX_BYTES:
                raise ArchiveError(
                    "Checkpoint exceeds the graph metadata byte limit"
                )
            return self._add(("value", value))
        if kind is float:
            return self._add(("float", _FLOAT.pack(value).hex()))
        if kind is bytes:
            if len(value) > 3 * MAX_INDEX_BYTES // 4:
                raise ArchiveError(
                    "Checkpoint exceeds the graph metadata byte limit"
                )
            return self._add(("bytes", base64.b64encode(value).decode("ascii")))
        identity = id(value)
        if identity in self.active:
            raise ArchiveError("Cyclic checkpoint objects are unsupported")
        if identity not in self.memo:
            self.active.add(identity)
            node = self._compound(value, kind, depth + 1)
            self.active.remove(identity)
            self.memo[identity] = self._add(node)
        return self.memo[identity]

    def _compound(self, value, kind, depth):
        if kind in (torch.Tensor, torch.nn.Parameter):
            return self._tensor(value, kind is torch.nn.Parameter)
        if kind in (list, tuple):
            return (kind.__name__, [self.encode(item, depth) for item in value])
        if kind is torch.Size:
            if any(not _integer(item) for item in value):
                raise ArchiveError(
                    "Checkpoint torch.Size values must be nonnegative"
                )
            return ("size", list(value))
        if kind in (dict, OrderedDict):
            pairs = []
            for key, item in value.items():
                if not _primitive(key):
                    raise ArchiveError(
                        "Checkpoint mapping keys must be strings, signed 64-bit integers, booleans or None"
                    )
                pairs.append((key, self.encode(item, depth)))
            if kind is dict:
                return ("dict", pairs)
            if set(vars(value)) - {"_metadata"}:
                raise ArchiveError(
                    "Unsupported custom attributes on checkpoint OrderedDict"
                )
            if "_metadata" not in vars(value):
                return ("ordered", pairs, None)
            metadata = value._metadata
            if metadata is not None and type(metadata) not in (
                dict,
                OrderedDict,
            ):
                raise ArchiveError(
                    "OrderedDict checkpoint metadata must be a mapping or None"
                )
            return ("ordered", pairs, self.encode(metadata, depth))
        raise ArchiveError(
            f"Unsupported checkpoint object type {kind.__name__!r}"
        )

    def _tensor(self, tensor, parameter):
        storage, elements, shape, stride, offset = _tensor_geometry(tensor)
        entry = self.storages.get(storage)
        if entry is None:
            self.total_bytes += storage.nbytes()
            if self.total_bytes > self.limit:
                raise ArchiveError(
                    "Checkpoint exceeds the combined storage byte limit"
                )
            entry = len(self.storages), tensor.dtype, elements
            self.storages[storage] = entry
        elif entry[1] != tensor.dtype:
            raise ArchiveError(
                "Checkpoint tensors sharing storage must have the same dtype"
            )
        return (
            "tensor",
            entry[0],
            shape,
            stride,
            offset,
            tensor.requires_grad,
            parameter,
        )


def _storage_name(number):
    return f"storage/{number}"


def _save_native(
    state, destination, compression, encryption_key, limit, check_source=None
):
    codec = _Encoder(limit)
    root = codec.encode(state)
    metadata = {
        _MARKER: {"version": _VERSION, "root": root, "nodes": codec.nodes}
    }
    with ArchiveWriter(
        destination,
        compression=compression,
        encryption_key=encryption_key,
        state_metadata=metadata,
    ) as writer:
        for storage, (number, dtype, elements) in codec.storages.items():
            raw = torch.empty(0, dtype=dtype, device="cpu").set_(
                storage, 0, (elements,), (1,)
            )
            writer.add(_storage_name(number), raw)
        if check_source is not None:
            check_source()
    return destination


def save_torch_checkpoint(
    state,
    destination,
    *,
    compression="raw",
    encryption_key=None,
    max_storage_bytes=DEFAULT_MAX_TENSOR_BYTES,
):
    """Store data-only nested CPU checkpoint state and shared real tensor storages."""
    limit = _positive_integer(
        max_storage_bytes, "Checkpoint storage byte limit"
    )
    return _save_native(
        state, Path(destination), compression, encryption_key, limit
    )


def _decode_inline(tag, value):
    if tag == "value" and _primitive(value):
        return value
    if (
        tag == "size"
        and isinstance(value, list)
        and all(_integer(item) for item in value)
    ):
        return torch.Size(value)
    if tag == "float" and isinstance(value, str) and len(value) == 16:
        try:
            return _FLOAT.unpack(bytes.fromhex(value))[0]
        except (ValueError, struct.error):
            pass
    if tag == "bytes" and isinstance(value, str):
        try:
            return base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error):
            pass
    raise ArchiveError(f"Invalid {tag!r} checkpoint metadata value")


class _Decoder:
    def __init__(self, archive):
        self.infos = []
        for position, name in enumerate(archive):
            info = archive.info(name)
            if info.name != _storage_name(position) or len(info.shape) != 1:
                raise ArchiveError("Invalid native checkpoint storage index")
            dtype = getattr(torch, info.dtype, None)
            if not isinstance(dtype, torch.dtype):
                raise ArchiveError(
                    f"This PyTorch build does not support dtype {info.dtype!r}"
                )
            self.infos.append((info, dtype))
        self.plan = []
        self.depths = []
        self.referenced = set()
        self.storage_refs = set()
        self._parse(archive._metadata)

    def _reference(self, ref):
        if not _integer(ref) or ref >= len(self.plan):
            raise ArchiveError("Invalid or forward checkpoint object reference")
        self.referenced.add(ref)
        return self.depths[ref]

    def _parse(self, metadata):
        if metadata is None or metadata.keys() != {_MARKER}:
            raise ArchiveError(
                "Expected a structured native PyTorch checkpoint"
            )
        graph = metadata[_MARKER]
        if (
            graph.keys() != {"version", "nodes", "root"}
            or not _integer(graph["version"])
            or graph["version"] != _VERSION
        ):
            raise ArchiveError(
                "Unsupported structured PyTorch checkpoint manifest"
            )
        nodes, root = graph["nodes"], graph["root"]
        if (
            not isinstance(nodes, list)
            or not 1 <= len(nodes) <= _MAX_NODES
            or not _integer(root)
            or root != len(nodes) - 1
        ):
            raise ArchiveError(
                "Invalid checkpoint object table or root reference"
            )
        for node in nodes:
            if (
                not isinstance(node, list)
                or not node
                or not isinstance(node[0], str)
            ):
                raise ArchiveError("Invalid checkpoint object node")
            item, depth = self._node(node)
            if depth > _MAX_DEPTH:
                raise ArchiveError("Checkpoint exceeds the nesting limit")
            self.depths.append(depth)
            self.plan.append(item)
        if len(self.referenced) != len(nodes) - 1 or len(
            self.storage_refs
        ) != len(self.infos):
            raise ArchiveError(
                "Checkpoint contains unreachable objects or tensor storages"
            )

    def _node(self, node):
        tag, *args = node
        if tag == "tensor" and len(args) == 6:
            return (tag, self._tensor(*args)), 0
        if (
            tag in ("list", "tuple")
            and len(args) == 1
            and isinstance(args[0], list)
        ):
            depth = max(
                (self._reference(ref) + 1 for ref in args[0]), default=0
            )
            return (tag, args[0]), depth
        if tag in ("dict", "ordered") and len(args) == (
            1 if tag == "dict" else 2
        ):
            pairs = list(_mapping_items(args[0]))
            depth = max(
                (self._reference(ref) + 1 for _, ref in pairs), default=0
            )
            if tag == "dict":
                return (tag, pairs), depth
            metadata = args[1]
            if metadata is not None:
                depth = max(depth, self._reference(metadata) + 1)
                meta_node = self.plan[metadata]
                if meta_node[0] not in ("dict", "ordered") and meta_node != (
                    "literal",
                    None,
                ):
                    raise ArchiveError(
                        "OrderedDict checkpoint metadata must be a mapping or None"
                    )
            return (tag, (pairs, metadata)), depth
        if len(args) == 1:
            return ("literal", _decode_inline(tag, args[0])), 0
        raise ArchiveError(f"Invalid {tag!r} checkpoint object node")

    def _tensor(self, storage, shape, stride, offset, requires_grad, parameter):
        if not _integer(storage) or storage >= len(self.infos):
            raise ArchiveError("Invalid checkpoint storage reference")
        info, dtype = self.infos[storage]
        _geometry(info.dtype, shape, stride, offset, info.shape[0])
        if (
            type(requires_grad) is not bool
            or type(parameter) is not bool
            or (
                requires_grad
                and not (dtype.is_floating_point or dtype.is_complex)
            )
        ):
            raise ArchiveError("Invalid checkpoint tensor flags")
        self.storage_refs.add(storage)
        return storage, shape, stride, offset, requires_grad, parameter

    def _path_node(self, path):
        if not isinstance(path, (tuple, list)) or len(path) > _MAX_DEPTH:
            raise ValueError(
                "Checkpoint paths must be lists or tuples within the nesting limit"
            )
        node = len(self.plan) - 1
        for index, key in enumerate(path):
            if not _primitive(key):
                raise TypeError(
                    "Checkpoint path components must be strings, signed 64-bit integers, booleans or None"
                )
            tag, data = self.plan[node]
            if tag in ("dict", "ordered"):
                pairs = data[0] if tag == "ordered" else data
                for candidate, ref in pairs:
                    if type(candidate) is type(key) and candidate == key:
                        node = ref
                        break
                else:
                    raise KeyError(
                        f"Checkpoint path {tuple(path[: index + 1])!r} does not exist"
                    )
            elif tag in ("list", "tuple"):
                if not _integer(key) or key >= len(data):
                    raise KeyError(
                        f"Checkpoint path {tuple(path[: index + 1])!r} is not a valid sequence index"
                    )
                node = data[key]
            else:
                raise KeyError(
                    f"Checkpoint path {tuple(path[: index + 1])!r} traverses a leaf"
                )
        return node

    def _describe(self, path):
        tag, data = self.plan[self._path_node(path)]
        if tag == "tensor":
            storage, shape, stride, offset, requires_grad, parameter = data
            info, _ = self.infos[storage]
            return TorchCheckpointNode(
                tag,
                tensor=TorchCheckpointTensorInfo(
                    dtype=info.dtype,
                    shape=tuple(shape),
                    stride=tuple(stride),
                    storage_offset=offset,
                    storage_name=info.name,
                    storage_bytes=info.nbytes,
                    requires_grad=requires_grad,
                    parameter=parameter,
                ),
            )
        if tag in ("dict", "ordered"):
            pairs = data[0] if tag == "ordered" else data
            return TorchCheckpointNode(tag, keys=tuple(key for key, _ in pairs))
        if tag in ("list", "tuple"):
            return TorchCheckpointNode(tag, length=len(data))
        return TorchCheckpointNode(tag, value_type=type(data).__name__)

    def _selection(self, paths):
        roots = tuple(self._path_node(path) for path in paths)
        nodes, storages = set(), set()
        pending = list(roots)
        while pending:
            node = pending.pop()
            if node in nodes:
                continue
            nodes.add(node)
            tag, data = self.plan[node]
            if tag == "tensor":
                storages.add(data[0])
            elif tag in ("list", "tuple"):
                pending.extend(data)
            elif tag == "dict":
                pending.extend(ref for _, ref in data)
            elif tag == "ordered":
                pairs, metadata = data
                pending.extend(ref for _, ref in pairs)
                if metadata is not None:
                    pending.append(metadata)
        return roots, sorted(nodes), sorted(storages)

    def _project(self, graph, paths):
        roots, nodes, selected = self._selection(paths)
        translated_nodes = {source: index for index, source in enumerate(nodes)}
        translated_storages = {
            source: index for index, source in enumerate(selected)
        }
        projected = []
        for source in nodes:
            tag, *args = graph["nodes"][source]
            if tag == "tensor":
                node = [tag, translated_storages[args[0]], *args[1:]]
            elif tag in ("list", "tuple"):
                node = [tag, [translated_nodes[ref] for ref in args[0]]]
            elif tag in ("dict", "ordered"):
                node = [
                    tag,
                    [[key, translated_nodes[ref]] for key, ref in args[0]],
                ]
                if tag == "ordered":
                    metadata = args[1]
                    node.append(
                        None if metadata is None else translated_nodes[metadata]
                    )
            else:
                node = [tag, *args]
            projected.append(node)

        if len(roots) != 1:
            if len(projected) == _MAX_NODES or any(
                self.depths[root] >= _MAX_DEPTH for root in roots
            ):
                raise ArchiveError(
                    "Projected checkpoint tuple exceeds the object or nesting limit"
                )
            projected.append(
                ["tuple", [translated_nodes[root] for root in roots]]
            )
        metadata = {
            _MARKER: {
                "version": _VERSION,
                "nodes": projected,
                "root": len(projected) - 1,
            }
        }
        return metadata, tuple(self.infos[index][0] for index in selected)

    def _storage_bytes(self, selected):
        return sum(self.infos[index][0].nbytes for index in selected)

    def _summarize(self, roots, nodes, selected, limit):
        storage_bytes = self._storage_bytes(selected)
        return TorchCheckpointPlan(
            path_count=len(roots),
            object_count=len(nodes),
            storage_count=len(selected),
            storage_bytes=storage_bytes,
            stored_payload_bytes=sum(
                self.infos[index][0].stored_nbytes for index in selected
            ),
            fits_storage_limit=storage_bytes <= limit,
        )

    def restore(self, archive, paths, limit):
        roots, nodes, selected = self._selection(paths)
        if self._storage_bytes(selected) > limit:
            raise ArchiveError(
                "Checkpoint selection exceeds the combined storage byte limit"
            )
        storages, objects = {}, {}
        available = {self.infos[index][0].name: index for index in selected}

        def read_storage(name):
            storages[available[name]] = archive.read(name)

        with torch.inference_mode(False), torch.no_grad():
            if available:
                archive._visit_payloads(available, read_storage)
            for node in nodes:
                tag, data = self.plan[node]
                if tag == "literal":
                    value = data
                elif tag == "tensor":
                    storage, shape, stride, offset, requires_grad, parameter = (
                        data
                    )
                    value = storages[storage].as_strided(shape, stride, offset)
                    if parameter:
                        value = torch.nn.Parameter(
                            value, requires_grad=requires_grad
                        )
                    else:
                        value.requires_grad_(requires_grad)
                elif tag == "list":
                    value = [objects[ref] for ref in data]
                elif tag == "tuple":
                    value = tuple(objects[ref] for ref in data)
                elif tag == "dict":
                    value = {key: objects[ref] for key, ref in data}
                else:
                    pairs, metadata = data
                    value = OrderedDict(
                        (key, objects[ref]) for key, ref in pairs
                    )
                    if metadata is not None:
                        value._metadata = objects[metadata]
                objects[node] = value
        return tuple(objects[root] for root in roots)


def _revision(stat_result):
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    )


@contextmanager
def _open_source(path):
    initial = path.stat()
    if not stat.S_ISREG(initial.st_mode):
        raise ArchiveError(
            "PyTorch checkpoint input must be a regular local file"
        )
    flags = (
        os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    descriptor = os.open(path, flags)
    try:
        source = os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise
    with source:
        current = os.fstat(source.fileno())
        revision = _revision(initial)
        if not stat.S_ISREG(current.st_mode) or _revision(current) != revision:
            raise IntegrityError(
                "PyTorch checkpoint input changed while opening"
            )
        yield source, revision


def _unchanged(file, revision):
    if _revision(os.fstat(file.fileno())) != revision:
        raise IntegrityError(
            "PyTorch checkpoint input changed during conversion"
        )


class TorchCheckpointReader:
    """Validate structured state and materialize only the selected storage graph."""

    def __init__(
        self,
        source,
        *,
        http=False,
        s3=False,
        s3_client=None,
        timeout=DEFAULT_HTTP_TIMEOUT,
        encryption_key=None,
        prefetch_workers=1,
        max_index_bytes=MAX_INDEX_BYTES,
        max_storage_bytes=DEFAULT_MAX_TENSOR_BYTES,
    ):
        self._limit = _positive_integer(
            max_storage_bytes, "Checkpoint storage byte limit"
        )
        if s3_client is not None and not s3:
            raise ValueError("An S3 client requires S3 checkpoint transport")
        self._lock = threading.RLock()
        self._file = self._revision = None
        with ExitStack() as inputs:
            if http or s3:
                self._archive = inputs.enter_context(
                    ArchiveReader(
                        source,
                        http=http,
                        s3=s3,
                        s3_client=s3_client,
                        timeout=timeout,
                        encryption_key=encryption_key,
                        prefetch_workers=prefetch_workers,
                        max_index_bytes=max_index_bytes,
                        max_tensor_bytes=self._limit,
                    )
                )
            else:
                self._file, self._revision = inputs.enter_context(
                    _open_source(Path(source))
                )
                self._archive = inputs.enter_context(
                    ArchiveReader._from_stream(
                        self._file,
                        encryption_key,
                        prefetch_workers=prefetch_workers,
                        max_index_bytes=max_index_bytes,
                    )
                )
                self._archive._max_tensor_bytes = self._limit
            self._decoder = _Decoder(self._archive)
            self._check_revision()
            self._inputs = inputs.pop_all()

    def _check_revision(self):
        if self._file is not None:
            _unchanged(self._file, self._revision)

    @contextmanager
    def _access(self):
        with self._lock:
            if self._inputs is None:
                raise ValueError("PyTorch checkpoint reader is closed")
            self._check_revision()
            yield
            self._check_revision()

    def describe(self, path=()):
        """Inspect container keys, sequence length, or tensor geometry from the index."""
        with self._access():
            return self._decoder._describe(path)

    def plan(self, paths=((),)):
        """Describe the combined selection using only the validated index."""
        with self._access():
            roots, nodes, selected = self._decoder._selection(paths)
            return self._decoder._summarize(roots, nodes, selected, self._limit)

    def verify(self, path=()):
        """Verify one subtree's backing storages without materializing them."""
        return self.verify_many((path,))

    def verify_many(self, paths):
        """Verify the distinct backing storages of all selected paths."""
        with self._access():
            roots, nodes, selected = self._decoder._selection(paths)
            self._archive.verify(
                self._decoder.infos[index][0].name for index in selected
            )
            return self._decoder._summarize(roots, nodes, selected, self._limit)

    def read(self, path=()):
        """Load a subtree at a typed path. The empty path selects all state."""
        return self.read_many((path,))[0]

    def read_many(self, paths):
        """Load paths in order, preserving aliases across results of this call."""
        with self._access():
            return self._decoder.restore(self._archive, paths, self._limit)

    def close(self):
        with self._lock:
            if self._inputs is not None:
                self._inputs.close()
                self._inputs = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def load_torch_checkpoint(
    source,
    *,
    encryption_key=None,
    max_storage_bytes=DEFAULT_MAX_TENSOR_BYTES,
    max_index_bytes=MAX_INDEX_BYTES,
):
    """Load nested state from a native structured checkpoint without unpickling."""
    with TorchCheckpointReader(
        source,
        encryption_key=encryption_key,
        max_storage_bytes=max_storage_bytes,
        max_index_bytes=max_index_bytes,
    ) as reader:
        return reader.read()


def extract_torch_checkpoint(
    source,
    destination,
    *,
    paths=None,
    compression="raw",
    source_encryption_key=None,
    destination_encryption_key=None,
    plaintext_output=False,
    http=False,
    s3=False,
    s3_client=None,
    timeout=DEFAULT_HTTP_TIMEOUT,
    max_index_bytes=MAX_INDEX_BYTES,
):
    """Publish a native structured selection without materializing its tensors."""
    if plaintext_output:
        if destination_encryption_key is not None:
            raise ValueError(
                "Plaintext output cannot also have an encryption key"
            )
    elif destination_encryption_key is None:
        destination_encryption_key = source_encryption_key

    destination = Path(destination)
    if not http and not s3:
        _separate_paths(Path(source), destination)
    with ExitStack() as publication:
        with (
            TorchCheckpointReader(
                source,
                encryption_key=source_encryption_key,
                http=http,
                s3=s3,
                s3_client=s3_client,
                timeout=timeout,
                max_index_bytes=max_index_bytes,
            ) as reader,
            reader._access(),
        ):
            archive = reader._archive
            metadata, selected = reader._decoder._project(
                archive._metadata[_MARKER], ((),) if paths is None else paths
            )
            writer = publication.enter_context(
                ArchiveWriter(
                    destination,
                    compression=compression,
                    encryption_key=destination_encryption_key,
                    state_metadata=metadata,
                )
            )
            copies = {
                info.name: (index, info) for index, info in enumerate(selected)
            }

            def copy_storage(name):
                index, info = copies[name]
                with closing(archive.iter_bytes(name, verify=False)) as chunks:
                    writer.add_bytes(
                        _storage_name(index),
                        info.dtype,
                        info.shape,
                        chunks,
                        expected_sha256=info.sha256,
                    )

            archive._visit_payloads(copies, copy_storage)
            if not http and not s3:
                _separate_paths(Path(source), destination)
    return destination


def _validate_zip(file, size, limit):
    if file.read(4) != b"PK\x03\x04":
        raise ArchiveError(
            "Import requires a current ZIP-format torch.save checkpoint"
        )
    if size > limit + MAX_INDEX_BYTES:
        raise ArchiveError(
            "PyTorch checkpoint file exceeds the storage and metadata byte limit"
        )
    file.seek(0)
    try:
        directory = zipfile._EndRecData(file)
        if directory is None:
            raise ArchiveError("Invalid ZIP-format torch.save checkpoint")
        if (
            directory[zipfile._ECD_SIZE] > MAX_INDEX_BYTES
            or directory[zipfile._ECD_ENTRIES_TOTAL] > _MAX_NODES
        ):
            raise ArchiveError(
                "PyTorch checkpoint exceeds the ZIP index size limit"
            )
        file.seek(0)
        with zipfile.ZipFile(file) as archive:
            roots, names = set(), set()
            payload_bytes = metadata_bytes = 0
            for record in archive.infolist():
                path = record.filename.split("/")
                if len(path) < 2 or any(
                    part in ("", ".", "..") for part in path
                ):
                    raise ArchiveError("Invalid path in PyTorch checkpoint ZIP")
                root, *parts = path
                name = "/".join(parts)
                if (
                    name in names
                    or record.compress_type != zipfile.ZIP_STORED
                    or record.flag_bits & 1
                ):
                    raise ArchiveError(
                        "Checkpoint ZIP requires unique, uncompressed and unencrypted records"
                    )
                roots.add(root)
                names.add(name)
                if (
                    len(parts) == 2
                    and parts[0] == "data"
                    and parts[1].isascii()
                    and parts[1].isdigit()
                ):
                    payload_bytes += record.file_size
                elif name in (
                    "data.pkl",
                    "version",
                    "byteorder",
                    ".format_version",
                    ".storage_alignment",
                    ".data/serialization_id",
                ):
                    metadata_bytes += record.file_size
                else:
                    raise ArchiveError(
                        f"Unsupported record in PyTorch checkpoint ZIP: {name!r}"
                    )
                if payload_bytes > limit or metadata_bytes > MAX_INDEX_BYTES:
                    raise ArchiveError(
                        "PyTorch checkpoint exceeds the storage or metadata byte limit"
                    )
            if len(roots) != 1 or not {"data.pkl", "version"} <= names:
                raise ArchiveError(
                    "Invalid layout for a ZIP-format torch.save checkpoint"
                )
            root = next(iter(roots))
            _check_pickle_globals(archive.read(f"{root}/data.pkl"))
    except zipfile.BadZipFile as error:
        raise ArchiveError(
            "Invalid ZIP-format torch.save checkpoint"
        ) from error
    file.seek(0)


def _check_pickle_globals(data):
    # Use PyTorch's built-in list independently of any allowlist added by the
    # application or libraries it imported. Inspection does not unpickle data.
    unpickler = torch._weights_only_unpickler
    allowed = unpickler._get_allowed_globals()
    dynamic_globals = {"STACK_GLOBAL", "EXT1", "EXT2", "EXT4", "INST", "OBJ"}
    try:
        for opcode, operand, _ in pickletools.genops(data):
            if opcode.name in dynamic_globals:
                raise ArchiveError(
                    "Checkpoint uses dynamic pickle globals; use the default torch.save protocol"
                )
            if (
                opcode.name == "GLOBAL"
                and operand.replace(" ", ".", 1) not in allowed
            ):
                raise ArchiveError(
                    "Checkpoint references objects outside the built-in PyTorch weights-only allowlist"
                )
    except ValueError as error:
        if isinstance(error, ArchiveError):
            raise
        raise ArchiveError("Invalid checkpoint pickle metadata") from error


def _require_weights_only():
    version = re.match(
        r"^(\d+)\.(\d+)\.(\d+)(?=$|\+|\.post)", torch.__version__
    )
    if version is None or tuple(map(int, version.groups())) < (2, 6, 0):
        raise ArchiveError(
            "Importing torch.save checkpoints requires PyTorch 2.6 or newer"
        )


def _weights_only(file):
    try:
        return torch.load(file, weights_only=True, map_location="cpu")
    except (
        pickle.UnpicklingError,
        EOFError,
        RuntimeError,
        ValueError,
    ) as error:
        raise ArchiveError(
            "PyTorch weights-only loading rejected the checkpoint"
        ) from error


def import_torch_checkpoint(
    source,
    destination,
    *,
    compression="raw",
    encryption_key=None,
    max_storage_bytes=DEFAULT_MAX_TENSOR_BYTES,
):
    """Convert a ZIP-format torch.save checkpoint using only the weights-only loader."""
    limit = _positive_integer(
        max_storage_bytes, "Checkpoint storage byte limit"
    )
    source, destination = Path(source), Path(destination)
    _separate_paths(source, destination)
    _require_weights_only()
    with _open_source(source) as (file, revision):
        _validate_zip(file, revision[2], limit)
        state = _weights_only(file)
        _unchanged(file, revision)
        return _save_native(
            state,
            destination,
            compression,
            encryption_key,
            limit,
            check_source=lambda: _unchanged(file, revision),
        )


def export_torch_checkpoint(
    source,
    destination,
    *,
    paths=None,
    encryption_key=None,
    plaintext_output=False,
    http=False,
    s3=False,
    s3_client=None,
    timeout=DEFAULT_HTTP_TIMEOUT,
    prefetch_workers=1,
    max_index_bytes=MAX_INDEX_BYTES,
    max_storage_bytes=DEFAULT_MAX_TENSOR_BYTES,
):
    """Export all state or selected subtrees as a standard torch.save ZIP."""
    if encryption_key is not None and not plaintext_output:
        raise ValueError(
            "Exporting a protected checkpoint to torch.save requires explicit plaintext output"
        )
    destination = Path(destination)
    if not (http or s3):
        source = Path(source)
        _separate_paths(source, destination)
    with TorchCheckpointReader(
        source,
        http=http,
        s3=s3,
        s3_client=s3_client,
        timeout=timeout,
        encryption_key=encryption_key,
        prefetch_workers=prefetch_workers,
        max_index_bytes=max_index_bytes,
        max_storage_bytes=max_storage_bytes,
    ) as reader:
        if paths is None:
            state = reader.read()
        else:
            selected = reader.read_many(paths)
            state = selected[0] if len(selected) == 1 else selected
    with _AtomicFile(destination) as output:
        torch.save(state, output.file)
        if not (http or s3):
            _separate_paths(source, destination)
        output.commit()
    return destination
