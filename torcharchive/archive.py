"""TorchArchive v2 archive ownership, streaming payload I/O, and PyTorch conversion."""

import contextlib
import copy
import hashlib
import heapq
import io
import operator
import os
import re
import sys
import tempfile
import threading
import warnings
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from functools import partial
from itertools import groupby, pairwise
from pathlib import Path

import torch

from ._archive_encode import _TensorEncoding
from ._decode_prefetch import visit_decoded_payloads
from ._http import DEFAULT_HTTP_TIMEOUT, HTTPRangeFile
from ._module import hydrate_module as _hydrate_module
from ._module_select import (
    _copy_cpu_blocks,
    _signature,
    _tensor_blocks,
    _value_chunks,
)
from ._module_select import load_into_module as _load_into_module
from ._ordered_payloads import check_worker_count, visit_ordered_payloads
from ._prefetch import (
    MAX_PREFETCH_WORKERS,
    LocalSnapshot,
    RangePrefetch,
    _LocalCursor,
    coalesce_ranges,
    sequential_ranges,
)
from ._ranges import MAX_RANGE_BYTES, RangeFile, _check_range_retries
from ._redis import (
    _RedisRangeFile,
    open_redis_archive,
    put_verified_redis_archive,
)
from ._s3 import S3RangeFile
from ._stream_region import (
    AppendedArchive,
    BlockingInput,
    ForwardArchive,
    StreamRegion,
)
from ._tensor_out import read_into as _read_into
from ._tensor_out import read_into_many as _read_into_many
from .format import (
    CODECS,
    DTYPES,
    FOOTER,
    HEADER,
    INDEX_MAGIC,
    MAGIC,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    TensorInfo,
    _read_index,
    check_name,
    encode_index,
    tensor_nbytes,
)

CHUNK_BYTES = 1 << 20
DEFAULT_MAX_TENSOR_BYTES = 8 << 30
_REMOTE_RANGE_FILES = (HTTPRangeFile, S3RangeFile, _RedisRangeFile)
_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{64}")


def _numpy_view_dtypes():
    supported = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in DTYPES:
            dtype = getattr(torch, name, None)
            if not isinstance(dtype, torch.dtype):
                continue
            try:
                torch.empty(0, dtype=dtype).numpy()
            except (RuntimeError, TypeError):
                continue
            supported.add(dtype)
    return frozenset(supported)


_NUMPY_VIEW_DTYPES = _numpy_view_dtypes()
_TORCH_DTYPES = {
    name: dtype
    for name in DTYPES
    if isinstance((dtype := getattr(torch, name, None)), torch.dtype)
}
_TORCH_LAYOUT_DTYPES = {
    dtype: (name, DTYPES[name][0])
    for name, dtype in _TORCH_DTYPES.items()
}
_LOCAL_INDEX_CACHE = {}
_LOCAL_INDEX_CACHE_LIMIT = 8
_LOCAL_INDEX_CACHE_LOCK = threading.Lock()


def _encrypted_archive():
    try:
        from . import _aead
    except ModuleNotFoundError as error:
        if error.name != "cryptography":
            raise
        raise ArchiveError(
            "Encrypted archives require the torcharchive[encryption] extra"
        ) from None
    return _aead


def _positive_integer(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    value = operator.index(value)
    if value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _hex_digest(value, label):
    if value is None:
        return None
    if not isinstance(value, str) or _HEX_DIGEST.fullmatch(value) is None:
        raise ValueError(
            f"Expected {label} SHA-256 must be a 64-digit hexadecimal string"
        )
    return bytes.fromhex(value)


def _index_digest(value):
    return _hex_digest(value, "archive index")


def _archive_read_limits(prefetch_workers, max_index_bytes):
    workers = _positive_integer(prefetch_workers, "Prefetch worker count")
    if workers > MAX_PREFETCH_WORKERS:
        raise ValueError(
            f"Prefetch supports at most {MAX_PREFETCH_WORKERS} workers"
        )
    index_bytes = _positive_integer(max_index_bytes, "Archive index byte limit")
    if index_bytes > MAX_INDEX_BYTES:
        raise ValueError(
            f"Archive index byte limit is at most {MAX_INDEX_BYTES} bytes"
        )
    return workers, index_bytes


def _snapshot_fork(file):
    if isinstance(file, _REMOTE_RANGE_FILES):
        return file.fork
    if isinstance(file, StreamRegion):
        return file.snapshot().fork
    return LocalSnapshot(file).fork


class _AtomicFile:
    def __init__(self, path):
        self.path = Path(path)
        handle, name = tempfile.mkstemp(
            prefix=".torcharchive-",
            dir=self.path.parent,
        )
        self.stage = Path(name)
        try:
            self.file = os.fdopen(handle, "w+b")
        except BaseException:
            os.close(handle)
            self.stage.unlink(missing_ok=True)
            raise
        self.committed = False

    def commit(self):
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        os.replace(self.stage, self.path)
        self.committed = True

    def close(self):
        try:
            self.file.close()
        finally:
            if not self.committed:
                self.stage.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is None:
            self.close()
        else:
            with contextlib.suppress(OSError):
                self.close()


def _decode_tensor_chunks(info, stored, size):
    if info.codec == "raw":
        yield from stored
        return
    decoder = zlib.decompressobj()
    try:
        for chunk in stored:
            while chunk:
                decoded = decoder.decompress(chunk, size)
                if decoded:
                    yield decoded
                if decoder.unused_data:
                    raise ArchiveError(
                        f"Trailing compressed data in tensor {info.name!r}"
                    )
                chunk = decoder.unconsumed_tail
        while not decoder.eof:
            decoded = decoder.decompress(b"", size)
            if not decoded:
                raise ArchiveError(
                    f"Truncated compressed data in tensor {info.name!r}"
                )
            yield decoded
    except zlib.error as error:
        raise ArchiveError(
            f"Invalid compressed data for tensor {info.name!r}: {error}"
        ) from error


def _checked_tensor_chunks(info, chunks, *, verify=True):
    digest = hashlib.sha256() if verify else None
    received = 0
    for chunk in chunks:
        received += len(chunk)
        if received > info.nbytes:
            raise ArchiveError(
                f"Decoded tensor {info.name!r} exceeds its declared length"
            )
        if digest is not None:
            digest.update(chunk)
        yield chunk
    if received != info.nbytes:
        raise ArchiveError(
            f"Decoded tensor {info.name!r} does not match its declared length"
        )
    if digest is not None and digest.hexdigest() != info.sha256:
        raise IntegrityError(
            f"Tensor {info.name!r} SHA-256 verification failed"
        )


def _raw_bytes_view(tensor):
    if tensor.dtype in _NUMPY_VIEW_DTYPES:
        try:
            array = tensor.numpy()
        except (RuntimeError, TypeError):
            pass
        else:
            return array.reshape(-1).view("B")
    return tensor.reshape(-1).view(torch.uint8).numpy()


def _write(file, data):
    if file.write(data) != len(data):
        raise OSError("Short write while saving TorchArchive archive")


def _spool_archive_stream(source, destination, limit, length, expected_digest):
    digest = hashlib.sha256() if expected_digest is not None else None
    remaining = limit if length is None else length
    while remaining or length is None:
        size = min(CHUNK_BYTES, remaining + (length is None))
        block = source.read_block(size)
        if not block:
            if length is not None:
                raise ArchiveError(
                    f"Truncated archive stream with {remaining} bytes left in the frame"
                )
            break
        if len(block) > remaining:
            raise ArchiveError(f"Archive stream exceeds its {limit}-byte limit")
        _write(destination, block)
        remaining -= len(block)
        if digest is not None:
            digest.update(block)
    if digest is not None and digest.digest() != expected_digest:
        raise IntegrityError(
            "Archive stream SHA-256 does not match the expected digest"
        )


def _separate_paths(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output must be separate files")
    if (
        source.exists()
        and destination.exists()
        and source.samefile(destination)
    ):
        raise ValueError("Input and output must be separate files")


def _binary_file_stat(file):
    if isinstance(file, (io.FileIO, io.BufferedIOBase)):
        with contextlib.suppress(io.UnsupportedOperation):
            return os.fstat(file.fileno())
    return None


def _check_output_file(source, destination):
    source_stat = _binary_file_stat(source)
    if source_stat is not None:
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(source_stat, destination.stat()):
                raise ValueError("Input and output must be separate files")


def _little_endian_chunks(tensor, lane_bytes):
    raw = _raw_bytes_view(tensor)
    with memoryview(raw) as data:
        for offset in range(0, len(data), CHUNK_BYTES):
            with data[offset : offset + CHUNK_BYTES] as chunk:
                if sys.byteorder == "little" or lane_bytes == 1:
                    yield chunk
                else:
                    import numpy as np

                    yield (
                        np.frombuffer(chunk, dtype=f"u{lane_bytes}")
                        .byteswap()
                        .tobytes()
                    )


def _logical_cpu_chunks(tensor, dtype, *, block_bytes=CHUNK_BYTES):
    """Yield row-major CPU bytes without a full-size dense copy of a view."""
    tensor = tensor.detach()
    width, lane = DTYPES[dtype]
    if tensor.is_contiguous() and not tensor.is_conj() and not tensor.is_neg():
        yield from _little_endian_chunks(tensor, lane)
        return
    for block in _tensor_blocks(tensor, max(1, block_bytes // width)):
        resolved = block.resolve_conj().resolve_neg().contiguous()
        yield from _little_endian_chunks(resolved, lane)


def _copy_payload_bytes(raw, chunks):
    with memoryview(raw) as target:
        offset = 0
        for chunk in chunks:
            target[offset : offset + len(chunk)] = chunk
            offset += len(chunk)


def _fill_cpu_bytes(raw, chunks, lane):
    _copy_payload_bytes(raw, chunks)
    _native_byte_order(raw, lane)


def _native_byte_order(raw, lane):
    if sys.byteorder != "little" and lane > 1:
        raw.view(f"u{lane}").byteswap(inplace=True)


def _numpy_format(info, *, allow_opaque):
    import numpy as np

    width, lane = DTYPES[info.dtype]
    try:
        dtype = np.dtype(info.dtype)
    except TypeError:
        dtype = None
    if dtype is not None and dtype.itemsize == width and dtype.kind in "biufc":
        return dtype, lane
    if not allow_opaque:
        raise ArchiveError(
            f"Tensor {info.name!r} dtype {info.dtype!r} requires allow_opaque"
        )
    # Opaque NumPy items retain the archive's little-endian bytes.
    return np.dtype(f"V{width}"), 1


def _numpy_output_header(info, shape, nbytes, *, allow_opaque):
    import numpy as np

    if not isinstance(allow_opaque, bool):
        raise TypeError("allow_opaque must be a boolean")
    dtype, _ = _numpy_format(info, allow_opaque=allow_opaque)
    try:
        np.broadcast_to(np.empty((), dtype=dtype), shape)
    except (ValueError, OverflowError) as error:
        raise ArchiveError(
            f"Tensor {info.name!r} shape cannot be represented by NumPy"
        ) from error
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header,
        {
            "descr": np.lib.format.dtype_to_descr(dtype.newbyteorder("<")),
            "fortran_order": False,
            "shape": shape,
        },
    )
    encoded = header.getvalue()
    if len(encoded) + nbytes > MAX_OFFSET:
        raise ArchiveError("NumPy output exceeds the signed file length limit")
    return encoded


def _numpy_destination(info, destination, *, allow_opaque, shape=None):
    import numpy as np

    if not isinstance(allow_opaque, bool):
        raise TypeError("allow_opaque must be a boolean")
    if not isinstance(destination, np.ndarray):
        raise TypeError("Tensor destination must be a NumPy array")
    array = np.asarray(destination)
    if not array.flags.writeable or not array.flags.c_contiguous:
        raise ArchiveError(
            "NumPy destination must be writable and C-contiguous"
        )
    dtype, lane = _numpy_format(info, allow_opaque=allow_opaque)
    if shape is None:
        shape = info.shape
    if array.shape != shape or array.dtype.newbyteorder("=") != dtype:
        raise ArchiveError(
            f"NumPy destination shape or dtype differs from {info.name!r}"
        )
    order = array.dtype.byteorder
    swap = order == ">" or (order == "=" and sys.byteorder == "big")
    return array.reshape(-1).view(np.uint8), lane if swap else 1


def _numpy_destinations(reader, destinations, *, allow_opaque):
    if not isinstance(destinations, Mapping):
        raise TypeError("Tensor destinations must map names to NumPy arrays")
    if not isinstance(allow_opaque, bool):
        raise TypeError("allow_opaque must be a boolean")
    targets, spans = {}, []
    for name, destination in destinations.items():
        info = reader.info(name)
        raw, lane = _numpy_destination(
            info, destination, allow_opaque=allow_opaque
        )
        targets[name] = (raw, lane)
        if raw.nbytes:
            start = raw.ctypes.data
            spans.append((start, start + raw.nbytes, name))
    spans.sort()
    for (_, end, left), (start, _, right) in pairwise(spans):
        if start < end:
            raise ArchiveError(
                f"NumPy destinations {left!r} and {right!r} overlap"
            )
    return targets


def _read_raw_output(file, info, target, *, verify, native_order=False, seek=True):
    if seek:
        file.seek(info.offset)
    length = len(target)
    if length <= CHUNK_BYTES:
        if length:
            received = file.readinto(target)
            if received is None or not 0 <= received <= length:
                raise ArchiveError("Unexpected end of archive tensor payload")
            while received < length:
                size = file.readinto(target[received:])
                if size is None or not 0 < size <= length - received:
                    raise ArchiveError("Unexpected end of archive tensor payload")
                received += size
        if verify and hashlib.sha256(target).hexdigest() != info.sha256:
            raise IntegrityError(
                f"Tensor {info.name!r} SHA-256 verification failed"
            )
    else:
        digest = hashlib.sha256() if verify else None
        with memoryview(target) as view:
            for offset in range(0, length, CHUNK_BYTES):
                stop = min(offset + CHUNK_BYTES, length)
                with view[offset:stop] as block:
                    received = 0
                    while received < len(block):
                        with block[received:] as destination:
                            size = file.readinto(destination)
                        if size is None or not 0 < size <= len(block) - received:
                            raise ArchiveError(
                                "Unexpected end of archive tensor payload"
                            )
                        received += size
                    if digest is not None:
                        digest.update(block)
        if digest is not None and digest.hexdigest() != info.sha256:
            raise IntegrityError(
                f"Tensor {info.name!r} SHA-256 verification failed"
            )

    if native_order:
        _native_byte_order(target, DTYPES[info.dtype][1])


def _byte_chunks(chunks):
    for chunk in chunks:
        with memoryview(chunk) as view, view.cast("B") as data:
            for offset in range(0, len(data), CHUNK_BYTES):
                with data[offset : offset + CHUNK_BYTES] as part:
                    yield part


def _trackable_cpu_tensor(tensor):
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and not tensor.is_quantized
        and not tensor.is_nested
        and not tensor.is_inference()
    )


def _tensor_layout(name, tensor):
    if (
        not isinstance(tensor, torch.Tensor)
        or torch.nn.parameter.is_lazy(tensor)
        or tensor.is_meta
        or tensor.is_quantized
        or tensor.is_nested
        or tensor.layout != torch.strided
    ):
        raise ArchiveError(
            f"{name!r} must be a materialized dense strided tensor"
        )
    layout = _TORCH_LAYOUT_DTYPES.get(tensor.dtype)
    if layout is None:
        dtype = str(tensor.dtype).removeprefix("torch.")
        width = DTYPES.get(dtype)
        if width is None:
            raise ArchiveError(f"Unsupported tensor dtype {dtype!r}")
        width = width[0]
    else:
        dtype, width = layout
    shape = tuple(tensor.shape)
    nbytes = tensor.numel() * width
    if not 0 <= nbytes <= MAX_OFFSET:
        raise ArchiveError(
            "Tensor byte length must be a nonnegative 64-bit file integer"
        )
    return dtype, shape, nbytes


def _check_restore_storage(targets, reader):
    spans = []
    for name, target in targets.items():
        info = reader.info(name)
        if info.nbytes:
            start = target.data_ptr()
            if not start:
                raise ArchiveError(
                    f"Module tensor {name!r} has no writable storage"
                )
            spans.append((start, start + info.nbytes, name))

    previous = None
    for span in sorted(spans):
        start, end, name = span
        if previous is not None and start < previous[1]:
            previous_start, previous_end, previous_name = previous
            info, previous_info = reader.info(name), reader.info(previous_name)
            if (
                start != previous_start
                or end != previous_end
                or info.dtype != previous_info.dtype
                or info.shape != previous_info.shape
                or targets[name].stride() != targets[previous_name].stride()
                or info.sha256 != previous_info.sha256
            ):
                raise ArchiveError(
                    f"Module tensors {previous_name!r} and {name!r} have conflicting shared storage"
                )
        previous = span


def _check_materialization_limit(info, limit):
    if info.nbytes > limit:
        raise ArchiveError(
            f"Tensor {info.name!r} exceeds the materialization limit of {limit} bytes"
        )


def _state_dict_selection(reader, names, max_selection_bytes):
    if isinstance(names, str):
        names = (names,)
    selected = reader if names is None else names
    if max_selection_bytes is None:
        return selected
    if isinstance(max_selection_bytes, bool):
        raise ValueError(
            "State dictionary byte limit must be a nonnegative integer"
        )
    limit = operator.index(max_selection_bytes)
    if limit < 0:
        raise ValueError(
            "State dictionary byte limit must be a nonnegative integer"
        )

    unique = dict.fromkeys(selected)
    total = 0
    for name in unique:
        info = reader.info(name)
        _check_materialization_limit(info, reader._max_tensor_bytes)
        total += info.nbytes
    if total > limit:
        raise ArchiveError(
            f"State dictionary selection requires {total} bytes, exceeding the limit of {limit}"
        )
    return unique


def _restore_targets(reader, module, *, streaming):
    if type(streaming) is not bool:
        raise TypeError("streaming must be a boolean")
    if not isinstance(module, torch.nn.Module):
        raise TypeError("Expected an initialized torch.nn.Module")
    targets = module.state_dict(keep_vars=True)
    missing = sorted(targets.keys() - reader.keys())
    unexpected = sorted(reader.keys() - targets.keys())
    if missing or unexpected:
        raise ArchiveError(
            f"Module state keys differ: missing {missing!r}, unexpected {unexpected!r}"
        )
    if reader._metadata is not None and reader._metadata != getattr(
        targets, "_metadata", None
    ):
        raise ArchiveError(
            "Archive metadata differs from the module state metadata"
        )

    registered = dict(module.named_parameters(remove_duplicate=False))
    registered.update(module.named_buffers(remove_duplicate=False))
    for name in reader:
        info = reader.info(name)
        target = targets[name]
        if (
            not isinstance(target, torch.Tensor)
            or target is not registered.get(name)
            or torch.nn.parameter.is_lazy(target)
            or target.device.type != "cpu"
            or target.layout != torch.strided
            or target.is_quantized
            or target.is_nested
            or target.is_conj()
            or target.is_neg()
            or (target.is_inference() and not torch.is_inference_mode_enabled())
        ):
            raise ArchiveError(
                f"Module tensor {name!r} must be a writable registered dense CPU tensor"
            )
        if not (
            target.is_contiguous()
            or target.is_contiguous(memory_format=torch.channels_last)
            or target.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            raise ArchiveError(
                f"Module tensor {name!r} must have a contiguous memory format"
            )
        dtype = str(target.dtype).removeprefix("torch.")
        if tuple(target.shape) != info.shape or dtype != info.dtype:
            raise ArchiveError(
                f"Module tensor {name!r} has shape {tuple(target.shape)} and dtype {dtype}, "
                f"expected shape {info.shape} and dtype {info.dtype}"
            )
        if not streaming:
            _check_materialization_limit(info, reader._max_tensor_bytes)
    _check_restore_storage(targets, reader)
    return targets


def _restore_values(reader, targets, names, *, streaming):
    with torch.no_grad():
        for name in names:
            target = targets[name]
            if streaming:
                with (
                    contextlib.closing(reader.iter_bytes(name)) as payload,
                    contextlib.closing(
                        _value_chunks(reader, name, target.dtype, payload)
                    ) as chunks,
                ):
                    _copy_cpu_blocks(target, chunks)
            else:
                target.copy_(reader.read(name))


class ArchiveWriter:
    """Write named dense tensors to an indexed archive."""

    def __init__(
        self,
        path,
        *,
        compression="raw",
        state_metadata=None,
        encryption_key=None,
    ):
        self._initialize(
            partial(_AtomicFile, path),
            compression,
            state_metadata,
            encryption_key,
        )

    @classmethod
    def append_to(
        cls,
        file,
        *,
        compression="raw",
        state_metadata=None,
        encryption_key=None,
    ):
        """Append a self-contained archive to a caller-owned binary file.

        The cursor must be at the end of the file. The caller owns the open
        file and reserves it for the writer until commit or abort.
        """
        writer = cls.__new__(cls)
        writer._initialize(
            partial(AppendedArchive, file),
            compression,
            state_metadata,
            encryption_key,
        )
        return writer

    @classmethod
    def to_stream(
        cls,
        stream,
        *,
        compression="raw",
        state_metadata=None,
        encryption_key=None,
    ):
        """Write a native archive to a caller-owned blocking binary stream.

        Commit writes the index and footer and flushes the stream. An aborted
        write can leave incomplete bytes for the consumer to discard.
        """
        writer = cls.__new__(cls)
        writer._initialize(
            partial(ForwardArchive, stream),
            compression,
            state_metadata,
            encryption_key,
        )
        return writer

    def _initialize(
        self, open_output, compression, state_metadata, encryption_key
    ):
        if compression not in CODECS:
            raise ValueError(f"Compression must be one of {CODECS}")
        # Validate before opening even an empty archive destination.
        encode_index((), state_metadata)
        self._metadata = copy.deepcopy(state_metadata)
        self._compression = compression
        self._entries = {}
        self._output = open_output()
        self._file = self._output.file
        try:
            if encryption_key is not None:
                self._file = _encrypted_archive().EncryptedWriter(
                    self._file, encryption_key
                )
            _write(self._file, HEADER.pack(MAGIC, 0))
        except BaseException:
            self.abort()
            raise

    def _check_entry(self, name):
        if self._file.closed:
            raise ValueError("Archive writer is closed")
        check_name(name)
        if name in self._entries:
            raise ArchiveError(f"Duplicate tensor name {name!r}")

    def _entry_codec(self, nbytes, compression):
        if compression is None:
            compression = self._compression
        if compression not in CODECS:
            raise ValueError(f"Compression must be one of {CODECS}")
        return compression if nbytes else "raw"

    def _tensor_encoding(self, name, tensor, compression=None):
        dtype, shape, nbytes = _tensor_layout(name, tensor)
        return _TensorEncoding(
            name, dtype, shape, nbytes, self._entry_codec(nbytes, compression)
        )

    def add(self, name, tensor, *, compression=None):
        """Append a tensor with an optional override of the default codec."""
        file = self._file
        if file.closed:
            raise ValueError("Archive writer is closed")
        if not isinstance(name, str) or not name or "\0" in name:
            check_name(name)
        if name in self._entries:
            raise ArchiveError(f"Duplicate tensor name {name!r}")
        encoding = None
        if (
            type(tensor) in (torch.Tensor, torch.nn.Parameter)
            and tensor.device.type == "cpu"
        ):
            layout = _TORCH_LAYOUT_DTYPES.get(tensor.dtype)
            if (
                layout is not None
                and not tensor.is_quantized
                and not tensor.is_nested
                and tensor.layout == torch.strided
            ):
                dtype, width = layout
                shape = tuple(tensor.shape)
                nbytes = tensor.numel() * width
                if not 0 <= nbytes <= MAX_OFFSET:
                    raise ArchiveError(
                        "Tensor byte length must be a nonnegative 64-bit file integer"
                    )
            else:
                dtype, shape, nbytes = _tensor_layout(name, tensor)
            if compression is None:
                compression = self._compression
            if compression not in CODECS:
                raise ValueError(f"Compression must be one of {CODECS}")
            codec = compression if nbytes else "raw"
            if (
                codec == "raw"
                and nbytes <= CHUNK_BYTES
                and tensor.is_contiguous()
                and not tensor.is_conj()
                and not tensor.is_neg()
                and (sys.byteorder == "little" or DTYPES[dtype][1] == 1)
            ):
                snapshot = _signature(tensor)
                target = tensor if not tensor.requires_grad else tensor.detach()
                try:
                    raw = memoryview(target.numpy()).cast("B")
                except (RuntimeError, TypeError):
                    raw = _raw_bytes_view(target)
                offset = file.tell()
                try:
                    digest = hashlib.sha256(raw).hexdigest()
                    written = len(raw)
                    if written and file.write(raw) != written:
                        raise OSError(
                            "Short write while saving TorchArchive archive"
                        )
                    end = offset + written
                    if end > MAX_OFFSET:
                        raise ArchiveError(
                            "Archive payload exceeds the signed file offset limit"
                        )
                    entry = TensorInfo(
                        name,
                        dtype,
                        shape,
                        offset,
                        written,
                        nbytes,
                        "raw",
                        digest,
                    )
                    self._entries[name] = entry
                except BaseException:
                    self.abort()
                    raise
                if snapshot is not None and _signature(tensor) != snapshot:
                    self.abort()
                    raise IntegrityError(
                        f"Tensor {name!r} changed while saving the archive"
                    )
                return entry
            encoding = _TensorEncoding(name, dtype, shape, nbytes, codec)
        if encoding is None:
            encoding = self._tensor_encoding(name, tensor, compression)
        snapshot = _signature(tensor) if _trackable_cpu_tensor(tensor) else None
        if tensor.device.type != "cpu":
            tensor = tensor.detach().to("cpu")
        with contextlib.closing(
            _logical_cpu_chunks(tensor, encoding.dtype)
        ) as chunks:
            entry = self._write_encoding(encoding, encoding.encode(chunks))
        if snapshot is not None and _signature(tensor) != snapshot:
            self.abort()
            raise IntegrityError(
                f"Tensor {name!r} changed while saving the archive"
            )
        return entry

    def add_numpy(
        self,
        name,
        array,
        *,
        opaque_dtype=None,
        expected_sha256=None,
        compression=None,
    ):
        """Append a NumPy array in logical C order with bounded conversion buffers.

        Keep the array and its backing storage stable until the append finishes.
        A per-array codec overrides the archive default.
        """
        from .numpy_io import _numpy_array, _numpy_array_chunks

        values, dtype, wire_dtype = _numpy_array(array, opaque_dtype)
        with contextlib.closing(
            _numpy_array_chunks(values, wire_dtype)
        ) as chunks:
            return self.add_bytes(
                name,
                dtype,
                values.shape,
                chunks,
                expected_sha256=expected_sha256,
                compression=compression,
            )

    def add_bytes(
        self,
        name,
        dtype,
        shape,
        chunks,
        *,
        expected_sha256=None,
        compression=None,
    ):
        """Append little-endian tensor bytes with an optional codec override."""
        self._check_entry(name)
        nbytes = tensor_nbytes(dtype, shape)
        if expected_sha256 is not None:
            if (
                not isinstance(expected_sha256, str)
                or re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None
            ):
                raise ValueError("Expected a hexadecimal SHA-256 fingerprint")
            expected_sha256 = expected_sha256.lower()
        with contextlib.closing(_byte_chunks(chunks)) as bounded:
            return self._append(
                name,
                dtype,
                tuple(shape),
                nbytes,
                bounded,
                expected_sha256=expected_sha256,
                compression=compression,
            )

    def _append(
        self,
        name,
        dtype,
        shape,
        nbytes,
        chunks,
        *,
        expected_sha256=None,
        compression=None,
    ):
        encoding = _TensorEncoding(
            name, dtype, shape, nbytes, self._entry_codec(nbytes, compression)
        )
        return self._write_encoding(
            encoding, encoding.encode(chunks, expected_sha256=expected_sha256)
        )

    def _append_raw_bytes(
        self,
        name,
        dtype,
        shape,
        nbytes,
        data,
        *,
        expected_sha256=None,
    ):
        file = self._file
        offset = file.tell()
        try:
            if len(data) > nbytes:
                raise ArchiveError(
                    f"Tensor {name!r} exceeds its declared size"
                )
            if len(data) != nbytes:
                raise ArchiveError(
                    f"Tensor {name!r} does not match its declared size"
                )
            digest = hashlib.sha256(data).hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise IntegrityError(
                    f"Tensor {name!r} SHA-256 verification failed"
                )
            if data and file.write(data) != len(data):
                raise OSError("Short write while saving TorchArchive archive")
            end = offset + len(data)
            if end > MAX_OFFSET:
                raise ArchiveError(
                    "Archive payload exceeds the signed file offset limit"
                )
            entry = TensorInfo(
                name,
                dtype,
                shape,
                offset,
                len(data),
                nbytes,
                "raw",
                digest,
            )
            self._entries[name] = entry
        except BaseException:
            self.abort()
            raise
        return entry

    def _write_encoding(self, encoding, chunks):
        with self._record_encoding(encoding):
            for chunk in chunks:
                _write(self._file, chunk)
        return self._entries[encoding.name]

    def _copy_stored_encoding(self, info, stored, *, check_cancel=None):
        self._check_entry(info.name)
        encoding = _TensorEncoding(
            info.name, info.dtype, info.shape, info.nbytes, info.codec
        )

        def copy():
            received = 0
            for chunk in stored:
                received += len(chunk)
                if received > info.stored_nbytes:
                    raise ArchiveError(
                        f"Stored tensor {info.name!r} exceeds its declared length"
                    )
                _write(self._file, chunk)
                yield chunk
            if received != info.stored_nbytes:
                raise ArchiveError(
                    f"Stored tensor {info.name!r} does not match its declared length"
                )

        with self._record_encoding(encoding):
            with contextlib.closing(
                _decode_tensor_chunks(info, copy(), CHUNK_BYTES)
            ) as logical:
                for _ in _checked_tensor_chunks(info, logical):
                    if check_cancel is not None:
                        check_cancel()
            encoding.sha256 = info.sha256

    @contextlib.contextmanager
    def _record_encoding(self, encoding):
        file = self._file
        offset = file.tell()
        try:
            yield
            if encoding.sha256 is None:
                raise ArchiveError(
                    f"Tensor {encoding.name!r} encoding is incomplete"
                )
            stored_nbytes = file.tell() - offset
            if file.tell() > MAX_OFFSET:
                raise ArchiveError(
                    "Archive payload exceeds the signed file offset limit"
                )
            info = TensorInfo(
                encoding.name,
                encoding.dtype,
                encoding.shape,
                offset,
                stored_nbytes,
                encoding.nbytes,
                encoding.codec,
                encoding.sha256,
            )
            self._entries[encoding.name] = info
        except BaseException:
            self.abort()
            raise

    def _add_parallel(self, pairs, workers, *, tensor_compression=None):
        watched = {}
        codecs = tensor_compression or {}

        def prepare(group):
            for name, tensor in group:
                watched.setdefault(
                    id(tensor), (name, tensor, _signature(tensor))
                )
                yield (
                    self._tensor_encoding(name, tensor, codecs.get(name)),
                    tensor.detach(),
                )

        def encode(item):
            encoding, tensor = item
            with (
                contextlib.closing(
                    _logical_cpu_chunks(tensor, encoding.dtype)
                ) as plain,
                contextlib.closing(
                    encoding.encode(map(bytes, plain))
                ) as stored,
            ):
                for data in stored:
                    for offset in range(0, len(data), MAX_RANGE_BYTES):
                        yield data[offset : offset + MAX_RANGE_BYTES]

        def write(item, chunks):
            encoding, _ = item
            self._check_entry(encoding.name)
            self._write_encoding(encoding, chunks)

        for parallel, tensors in groupby(
            pairs, key=lambda pair: _trackable_cpu_tensor(pair[1])
        ):
            if parallel:
                visit_ordered_payloads(
                    prepare(tensors),
                    encode,
                    write,
                    workers,
                    thread_prefix="torcharchive-encode",
                )
            else:
                for name, tensor in tensors:
                    self.add(name, tensor, compression=codecs.get(name))
        for name, tensor, signature in watched.values():
            if _signature(tensor) != signature:
                raise IntegrityError(
                    f"Tensor {name!r} changed while saving the archive"
                )

    def commit(self):
        """Finalize the complete archive and publish it to the chosen output."""
        if self._output.committed:
            return
        file = self._file
        if file.closed:
            raise ValueError("Archive writer was aborted")
        try:
            index = encode_index(self._entries.values(), self._metadata)
            offset = file.tell()
            _write(file, index)
            _write(
                file,
                FOOTER.pack(
                    INDEX_MAGIC,
                    offset,
                    len(index),
                    hashlib.sha256(index).digest(),
                ),
            )
            if file is not self._output.file:
                file.finish()
                self._file = self._output.file
            self._output.commit()
        except BaseException:
            self.abort()
            raise

    def abort(self):
        """Abort this writer and discard any staged output."""
        with contextlib.suppress(OSError):
            self._output.close()
        self._file = self._output.file

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is None:
            if not self._output.file.closed:
                self.commit()
        else:
            self.abort()

    def __del__(self):
        if hasattr(self, "_output"):
            self.abort()


class ArchiveReader(Mapping):
    """A seekable archive with streaming verification and named tensor access."""

    def __init__(
        self,
        path,
        *,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        http=False,
        s3=False,
        s3_client=None,
        redis=False,
        redis_client=None,
        timeout=DEFAULT_HTTP_TIMEOUT,
        encryption_key=None,
        prefetch_workers=1,
        max_index_bytes=MAX_INDEX_BYTES,
        expected_index_sha256=None,
        max_range_retries=0,
    ):
        if sum((bool(http), bool(s3), bool(redis))) > 1:
            raise ValueError(
                "Choose one remote archive transport: HTTP, S3, or Redis"
            )
        if s3_client is not None and not s3:
            raise ValueError("An S3 client requires S3 archive transport")
        if redis_client is not None and not redis:
            raise ValueError("A Redis client requires Redis archive transport")
        max_range_retries = _check_range_retries(max_range_retries)
        if max_range_retries and not (http or s3):
            raise ValueError("Range retries require an HTTP or S3 archive")
        prefetch_workers, max_index_bytes = _archive_read_limits(
            prefetch_workers, max_index_bytes
        )
        expected_digest = _index_digest(expected_index_sha256)
        self._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        if s3:
            file = S3RangeFile(
                path,
                timeout=timeout,
                client=s3_client,
                max_retries=max_range_retries,
            )
        elif http:
            file = HTTPRangeFile(
                path, timeout=timeout, max_retries=max_range_retries
            )
        elif redis:
            file = open_redis_archive(
                path, timeout=timeout, client=redis_client
            )
        else:
            file = Path(path).open("rb")
        index_cache_key = None
        if encryption_key is None:
            metadata = _binary_file_stat(file)
            if metadata is not None:
                index_cache_key = (
                    metadata.st_dev,
                    metadata.st_ino,
                    metadata.st_size,
                    metadata.st_mtime_ns,
                    metadata.st_ctime_ns,
                    max_index_bytes,
                    expected_digest,
                )
        self._initialize(
            file,
            encryption_key,
            prefetch_workers,
            max_index_bytes,
            expected_digest,
            cache_key=index_cache_key,
        )

    @classmethod
    def from_file(
        cls,
        file,
        *,
        offset=0,
        length=None,
        close_file=False,
        encryption_key=None,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_index_bytes=MAX_INDEX_BYTES,
        expected_index_sha256=None,
        prefetch_workers=1,
    ):
        """Open an archive in a seekable binary file or bounded byte region.

        The reader borrows the file by default and restores its original
        position when closed. Use ``close_file=True`` to transfer ownership.
        Reserve exclusive access to the underlying cursor while reading.
        """
        stream = StreamRegion(file, offset, length, close_file=close_file)
        try:
            return cls._from_stream(
                stream,
                encryption_key,
                max_tensor_bytes=max_tensor_bytes,
                max_index_bytes=max_index_bytes,
                expected_index_sha256=expected_index_sha256,
                prefetch_workers=prefetch_workers,
            )
        except BaseException:
            with contextlib.suppress(OSError):
                stream.close()
            raise

    @classmethod
    def from_stream(
        cls,
        stream,
        *,
        max_archive_bytes=None,
        length=None,
        spool_dir=None,
        close_stream=False,
        encryption_key=None,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_index_bytes=MAX_INDEX_BYTES,
        expected_index_sha256=None,
        expected_archive_sha256=None,
        prefetch_workers=1,
    ):
        """Spool a blocking binary stream up to a physical byte limit.

        The reader owns temporary storage and the caller retains the input
        stream unless ``close_stream=True``. The optional archive SHA-256
        covers the incoming bytes, including any encryption envelope. A known
        ``length`` reads exactly one frame and leaves subsequent bytes unread.
        """
        if length is not None:
            length = _positive_integer(length, "Archive stream length")
        if max_archive_bytes is None:
            if length is None:
                raise ValueError(
                    "Supply an archive stream byte limit or an exact length"
                )
            limit = length
        else:
            limit = _positive_integer(
                max_archive_bytes, "Archive stream byte limit"
            )
        if limit > MAX_OFFSET:
            raise ValueError(
                "Archive stream byte limit exceeds the signed file length limit"
            )
        if length is not None and length > limit:
            raise ArchiveError("Archive stream length exceeds its byte limit")
        if not isinstance(close_stream, bool):
            raise TypeError("close_stream must be a boolean")
        buffered_source = BlockingInput(
            stream, min(CHUNK_BYTES, limit + (length is None)), "Archive"
        )
        if close_stream and not callable(getattr(stream, "close", None)):
            raise TypeError("An owned archive stream must support close")
        prefetch_workers, max_index_bytes = _archive_read_limits(
            prefetch_workers, max_index_bytes
        )
        max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        _index_digest(expected_index_sha256)
        expected = _hex_digest(expected_archive_sha256, "archive stream")

        with contextlib.ExitStack() as resources:
            temporary = resources.enter_context(
                tempfile.TemporaryFile(mode="w+b", dir=spool_dir)
            )
            with contextlib.ExitStack() as input_scope:
                if close_stream:
                    input_scope.callback(stream.close)
                _spool_archive_stream(
                    buffered_source, temporary, limit, length, expected
                )
            reader = cls._from_stream(
                temporary,
                encryption_key,
                max_index_bytes=max_index_bytes,
                max_tensor_bytes=max_tensor_bytes,
                expected_index_sha256=expected_index_sha256,
                prefetch_workers=prefetch_workers,
            )
            resources.pop_all()
            return reader

    @classmethod
    def _from_stream(
        cls,
        file,
        encryption_key,
        *,
        max_index_bytes=MAX_INDEX_BYTES,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        expected_index_sha256=None,
        prefetch_workers=1,
    ):
        prefetch_workers, max_index_bytes = _archive_read_limits(
            prefetch_workers, max_index_bytes
        )
        expected_digest = _index_digest(expected_index_sha256)
        reader = cls.__new__(cls)
        reader._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        reader._initialize(
            file,
            encryption_key,
            prefetch_workers,
            max_index_bytes,
            expected_digest,
        )
        return reader

    def _initialize(
        self,
        file,
        encryption_key,
        prefetch_workers,
        max_index_bytes,
        expected_digest,
        *,
        cache_key=None,
    ):
        self._raw_file = file
        self._file = file
        self._lock = threading.RLock()
        self._encrypted = encryption_key is not None
        self._prefetch_workers = prefetch_workers
        self._prefetch_fork = None
        self._active_payload_read = None
        self._tensor_streams = set()
        try:
            if prefetch_workers > 1:
                self._prefetch_fork = _snapshot_fork(file)
            if encryption_key is not None:
                self._file = _encrypted_archive().EncryptedReader(
                    self._file, encryption_key
                )
                if self._prefetch_fork is not None:
                    self._prefetch_fork = partial(
                        self._file.fork, self._prefetch_fork
                    )
            if cache_key is not None:
                with _LOCAL_INDEX_CACHE_LOCK:
                    cached = _LOCAL_INDEX_CACHE.get(cache_key)
                if cached is not None:
                    self._entries, self._metadata, self._index_sha256 = cached
                    return
            entries, metadata, index_sha256 = _read_index(
                self._file,
                max_index_bytes=max_index_bytes,
                expected_digest=expected_digest,
                cache=True,
            )
            self._entries, self._metadata, self._index_sha256 = (
                entries,
                metadata,
                index_sha256,
            )
            if cache_key is not None:
                with _LOCAL_INDEX_CACHE_LOCK:
                    if len(_LOCAL_INDEX_CACHE) >= _LOCAL_INDEX_CACHE_LIMIT:
                        _LOCAL_INDEX_CACHE.pop(
                            next(iter(_LOCAL_INDEX_CACHE)), None
                        )
                    _LOCAL_INDEX_CACHE[cache_key] = (
                        entries,
                        metadata,
                        index_sha256,
                    )
        except BaseException:
            self._file.close()
            raise

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __contains__(self, name):
        return name in self._entries

    def __getitem__(self, name):
        return self.read(name)

    @property
    def index_sha256(self):
        """The SHA-256 of this archive's checked serialized index."""
        return self._index_sha256

    @property
    def state_metadata(self):
        return copy.deepcopy(self._metadata)

    def info(self, name):
        """Return an indexed tensor's metadata without reading its payload."""
        return self._entries[name]

    def index_summary(self, *, largest=5):
        """Count decoded and stored payload bytes using only the open index."""
        if type(largest) is not int or largest < 0:
            raise ValueError("largest must be a nonnegative integer")

        tensors = 0
        nbytes_total = 0
        stored_total = 0
        by_dtype = {}
        by_codec = {}
        for info in self._entries.values():
            nbytes = info.nbytes
            stored_nbytes = info.stored_nbytes
            tensors += 1
            nbytes_total += nbytes
            stored_total += stored_nbytes
            dtype = by_dtype.get(info.dtype)
            if dtype is None:
                dtype = by_dtype[info.dtype] = [0, 0, 0]
            dtype[0] += 1
            dtype[1] += nbytes
            dtype[2] += stored_nbytes
            codec = by_codec.get(info.codec)
            if codec is None:
                codec = by_codec[info.codec] = [0, 0, 0]
            codec[0] += 1
            codec[1] += nbytes
            codec[2] += stored_nbytes
        top = (
            heapq.nsmallest(
                largest,
                self._entries.values(),
                key=lambda item: (-item.nbytes, item.name),
            )
            if largest
            else ()
        )
        return {
            "index_sha256": self.index_sha256,
            "tensors": tensors,
            "nbytes": nbytes_total,
            "stored_nbytes": stored_total,
            "by_dtype": {
                name: {
                    "tensors": values[0],
                    "nbytes": values[1],
                    "stored_nbytes": values[2],
                }
                for name, values in by_dtype.items()
            },
            "by_codec": {
                name: {
                    "tensors": values[0],
                    "nbytes": values[1],
                    "stored_nbytes": values[2],
                }
                for name, values in by_codec.items()
            },
            "largest": [
                {
                    "name": info.name,
                    "dtype": info.dtype,
                    "nbytes": info.nbytes,
                    "stored_nbytes": info.stored_nbytes,
                }
                for info in top
            ],
        }

    @staticmethod
    def _read_from(file, offset, length):
        file.seek(offset)
        data = file.read(length)
        if len(data) != length:
            raise ArchiveError("Unexpected end of archive tensor payload")
        return data

    def _read_at(self, offset, length):
        with self._lock:
            if self._active_payload_read is not None:
                return self._active_payload_read(offset, length)
            return self._read_from(self._file, offset, length)

    @staticmethod
    def _stored_ranges(info, size):
        for start in range(0, info.stored_nbytes, size):
            yield (
                info.offset + start,
                info.offset + min(start + size, info.stored_nbytes),
            )

    def _stored_chunks(self, info, size, read_at):
        for start, stop in self._stored_ranges(info, size):
            yield read_at(start, stop - start)

    def _decoded_chunks(self, info, size, read_at):
        size = min(size, CHUNK_BYTES)
        yield from _decode_tensor_chunks(
            info, self._stored_chunks(info, size, read_at), size
        )

    def iter_bytes(self, name, *, chunk_bytes=CHUNK_BYTES, verify=True):
        """Yield little-endian payload bytes. With verification, exhaust the iterator."""
        size = _positive_integer(chunk_bytes, "Chunk size")
        if size > MAX_OFFSET:
            raise ValueError("Chunk size exceeds the signed file length limit")
        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
        yield from self._iter_payload(name, size, verify, self._read_at)

    def _iter_payload(self, name, size, verify, read_at):
        info = self.info(name)
        yield from _checked_tensor_chunks(
            info, self._decoded_chunks(info, size, read_at), verify=verify
        )

    def _check_materialization_limit(self, info):
        _check_materialization_limit(info, self._max_tensor_bytes)

    def _local_raw_reader(self, info, *, verify=True, native_order=False):
        if (
            self._active_payload_read is None
            and info.codec == "raw"
            and isinstance(
                self._file,
                (io.FileIO, io.BufferedReader, io.BufferedRandom, StreamRegion),
            )
        ):
            return partial(
                _read_raw_output,
                self._file,
                info,
                verify=verify,
                native_order=native_order,
            )
        return None

    def read(self, name, *, verify=True):
        """Materialize a named tensor on CPU."""
        info = self.info(name)
        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            read_raw = self._local_raw_reader(info, verify=verify)
            if read_raw is not None:
                return self._read_tensor(name, None, read_raw=read_raw)
        with contextlib.closing(self.iter_bytes(name, verify=verify)) as chunks:
            return self._read_tensor(name, chunks)

    def read_into(
        self,
        name,
        destination,
        *,
        transactional=True,
        dtype_policy="exact",
        journal_dir=None,
        max_journal_bytes=None,
    ):
        """Verify and copy a tensor into an existing contiguous CPU destination."""
        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            return _read_into(
                self,
                name,
                destination,
                transactional=transactional,
                dtype_policy=dtype_policy,
                journal_dir=journal_dir,
                max_journal_bytes=max_journal_bytes,
                read_raw=(
                    self._local_raw_reader(self.info(name), native_order=True)
                    if transactional is False
                    else None
                ),
            )

    def read_into_many(
        self,
        destinations,
        *,
        transactional=True,
        dtype_policy="exact",
        journal_dir=None,
        max_journal_bytes=None,
        stage_payloads=True,
    ):
        """Load named tensors into disjoint existing CPU buffers."""

        def visit_payloads(names, visit):
            ordered = sorted(names, key=lambda name: self.info(name).offset)
            self._visit_module_payloads(ordered, visit)

        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            return _read_into_many(
                self,
                destinations,
                transactional=transactional,
                dtype_policy=dtype_policy,
                journal_dir=journal_dir,
                max_journal_bytes=max_journal_bytes,
                stage_payloads=stage_payloads,
                visit_payloads=visit_payloads,
                allow_raw=True,
            )

    def read_numpy_into(self, name, destination, *, allow_opaque=False):
        """Read and verify into a writable C-contiguous NumPy array or memmap.

        The destination must be exclusively writable and independent of the
        archive. On a payload failure, discard or refill the destination.
        """
        info = self.info(name)
        raw, swap_lane = _numpy_destination(
            info, destination, allow_opaque=allow_opaque
        )
        self._read_numpy_data(info, raw, swap_lane)
        return destination

    def map_numpy(self, name, *, allow_opaque=False, max_mapping_bytes=None):
        """Verify and map a raw tensor from an unencrypted local file.

        The returned NumPy array is read-only and retains the mapping after
        the reader closes. Keep the backing file unchanged while mapping or
        using the array and any views of it.
        """
        return self.map_numpy_many(
            (name,),
            allow_opaque=allow_opaque,
            max_mapping_bytes=max_mapping_bytes,
        )[name]

    def map_numpy_many(
        self, names=None, *, allow_opaque=False, max_mapping_bytes=None
    ):
        """Verify selected raw tensors and share one read-only local mapping.

        The optional limit counts the page-aligned span, including any gaps
        between selected tensors. Names determine the output order.
        """
        from ._mapped_numpy import map_raw_numpy

        if not isinstance(allow_opaque, bool):
            raise TypeError("allow_opaque must be a boolean")
        with self._lock:
            file, archive_offset = self._mapping_file()
            selected = []
            for info in self._mapping_selection(names):
                dtype, _ = _numpy_format(info, allow_opaque=allow_opaque)
                selected.append((info, dtype.newbyteorder("<")))
            return map_raw_numpy(
                file,
                selected,
                archive_offset=archive_offset,
                max_mapping_bytes=max_mapping_bytes,
            )

    def map_tensor(self, name, *, max_mapping_bytes=None):
        """Return a verified CPU tensor backed by a private file mapping."""
        return self.map_state_dict(
            (name,), max_mapping_bytes=max_mapping_bytes
        )[name]

    def map_state_dict(self, names=None, *, max_mapping_bytes=None):
        """Verify raw tensors and return an ordered CPU state dictionary.

        The tensors share one copy-on-write mapping of a stable local archive.
        Tensor writes change private pages. The backing file must stay
        unchanged while verification or mapped views are in use.
        """
        from ._mapped_numpy import map_raw_torch

        with self._lock:
            file, archive_offset = self._mapping_file()
            result = map_raw_torch(
                file,
                self._mapping_selection(names),
                archive_offset=archive_offset,
                max_mapping_bytes=max_mapping_bytes,
            )
            if self._metadata is not None:
                result._metadata = self.state_metadata
            return result

    def _mapping_file(self):
        if self._file.closed:
            raise ValueError("Archive reader is closed")
        if self._encrypted:
            raise ArchiveError(
                "Tensor mapping requires unencrypted raw tensors"
            )
        file = self._raw_file
        archive_offset = 0
        if isinstance(file, StreamRegion):
            archive_offset, file = file._offset, file.source
        if type(file) in (io.BufferedReader, io.BufferedRandom):
            file = file.raw
        if type(file) is not io.FileIO:
            raise ArchiveError(
                "Tensor mapping requires a local regular archive file"
            )
        return file, archive_offset

    def _mapping_selection(self, names):
        from ._mapped_numpy import mapping_selection

        selected = mapping_selection(self, names).values()
        if any(info.codec != "raw" for info in selected):
            raise ArchiveError(
                "Tensor mapping requires unencrypted raw tensors"
            )
        return selected

    def _read_numpy_data(self, info, raw, swap_lane):
        def fill(name):
            with contextlib.closing(self.iter_bytes(name)) as chunks:
                _copy_payload_bytes(raw, chunks)

        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            read_raw = self._local_raw_reader(info)
            if read_raw is not None:
                read_raw(raw)
            else:
                self._visit_payloads((info.name,), fill)
            if swap_lane > 1:
                raw.view(f"u{swap_lane}").byteswap(inplace=True)

    def read_numpy_into_many(self, destinations, *, allow_opaque=False):
        """Verify named tensors into disjoint writable NumPy arrays or maps.

        Discard or refill destinations after any payload failure in the batch.
        """
        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            targets = _numpy_destinations(
                self, destinations, allow_opaque=allow_opaque
            )

            def fill(name):
                self._read_numpy_data(self.info(name), *targets[name])

            ordered = sorted(targets, key=lambda name: self.info(name).offset)
            self._visit_payloads(ordered, fill)
        return destinations

    def export_numpy_array(
        self, name, destination, *, allow_opaque=False, plaintext_output=False
    ):
        """Stream a verified tensor into an atomically published NumPy file."""
        if not isinstance(allow_opaque, bool):
            raise TypeError("allow_opaque must be a boolean")
        if not isinstance(plaintext_output, bool):
            raise TypeError("plaintext_output must be a boolean")
        if self._encrypted and not plaintext_output:
            raise ArchiveError(
                "Exporting an encrypted archive requires plaintext_output=True"
            )
        destination = Path(destination)
        local = self._raw_file
        if isinstance(local, StreamRegion):
            local = local.source

        info = self.info(name)
        encoded = _numpy_output_header(
            info, info.shape, info.nbytes, allow_opaque=allow_opaque
        )

        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            _check_output_file(local, destination)
            with _AtomicFile(destination) as output:
                _write(output.file, encoded)

                def write_payload(name):
                    with contextlib.closing(self.iter_bytes(name)) as chunks:
                        for chunk in chunks:
                            _write(output.file, chunk)

                self._visit_payloads((name,), write_payload)
                _check_output_file(local, destination)
                output.commit()
        return destination

    def _read_tensor(self, name, chunks, *, read_raw=None):
        info = self.info(name)
        limit = self._max_tensor_bytes
        if info.nbytes > limit:
            raise ArchiveError(
                f"Tensor {info.name!r} exceeds the materialization limit of {limit} bytes"
            )
        dtype = _TORCH_DTYPES.get(info.dtype)
        if dtype is None:
            raise ArchiveError(
                f"This PyTorch build does not support dtype {info.dtype!r}"
            )
        try:
            tensor = torch.empty(info.shape, dtype=dtype, device="cpu")
        except (RuntimeError, OverflowError) as error:
            raise ArchiveError(
                f"Cannot allocate tensor {name!r} with shape {info.shape}: {error}"
            ) from error
        raw = _raw_bytes_view(tensor)
        lane = DTYPES[info.dtype][1]
        if read_raw is None:
            _fill_cpu_bytes(raw, chunks, lane)
        else:
            read_raw(raw)
            _native_byte_order(raw, lane)
        return tensor

    def _read_ndarray(self, name, chunks, *, allow_opaque, read_raw=None):
        import numpy as np

        info = self.info(name)
        self._check_materialization_limit(info)
        dtype, lane = _numpy_format(info, allow_opaque=allow_opaque)
        try:
            array = np.empty(info.shape, dtype=dtype)
        except (MemoryError, ValueError, OverflowError) as error:
            raise ArchiveError(
                f"Cannot allocate array {name!r} with shape {info.shape}: {error}"
            ) from error
        raw = array.reshape(-1).view(np.uint8)
        if read_raw is None:
            _fill_cpu_bytes(raw, chunks, lane)
        else:
            read_raw(raw)
            _native_byte_order(raw, lane)
        return array

    def verify(self, names=None):
        """Check stored payloads without allocating complete tensors."""
        if isinstance(names, str):
            names = (names,)
        selected = self if names is None else names
        if self._prefetch_fork is not None or isinstance(
            self._raw_file, _REMOTE_RANGE_FILES
        ):
            self._visit_payloads(selected, self._verify_tensor)
        else:
            for name in selected:
                self._verify_tensor(name)

    def verify_module(
        self, module, *, names=None, prefixes=None, verify_payloads=True
    ):
        """Compare registered CPU model state and verify selected payloads."""
        from .module_verification import verify_module

        return verify_module(
            self,
            module,
            names=names,
            prefixes=prefixes,
            verify_payloads=verify_payloads,
        )

    def _verify_tensor(self, name):
        for _ in self.iter_bytes(name):
            pass

    def _remote_batches(self, selected):
        group = []
        start = stop = 0
        for name in selected:
            info = self.info(name)
            end = info.offset + info.stored_nbytes
            if group and (info.offset != stop or end - start > MAX_RANGE_BYTES):
                yield group, start, stop
                group = []
            if not group:
                start = info.offset
            group.append(name)
            stop = end
        if group:
            yield group, start, stop

    def _has_remote_ciphertext(self):
        return self._encrypted and isinstance(
            self._raw_file, _REMOTE_RANGE_FILES
        )

    @contextlib.contextmanager
    def _prefetch_window(self, ranges):
        if self._has_remote_ciphertext():
            with self._file._read_range_windows(
                ranges, workers=self._prefetch_workers
            ) as read_at:
                yield read_at
            return
        with RangePrefetch(
            coalesce_ranges(ranges), self._prefetch_fork, self._prefetch_workers
        ) as prefetch:
            yield prefetch.read

    def _visit_windowed_payloads(self, names, visit, window):
        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            if self._active_payload_read is not None:
                # A bulk operation may verify a tied tensor in its own callback.
                for name in names:
                    visit(name)
                return
            names = tuple(names)
            ranges = (
                bounds
                for name in names
                for bounds in self._stored_ranges(self.info(name), CHUNK_BYTES)
            )
            with window(ranges) as read_at:
                self._active_payload_read = read_at
                try:
                    for name in names:
                        visit(name)
                finally:
                    self._active_payload_read = None

    def _visit_payloads(self, names, visit):
        if self._prefetch_fork is not None:
            self._visit_windowed_payloads(names, visit, self._prefetch_window)
            return
        if self._has_remote_ciphertext():
            self._visit_windowed_payloads(
                names, visit, self._file._read_range_windows
            )
            return
        if not isinstance(self._file, RangeFile):
            for name in names:
                visit(name)
            return
        for group, start, stop in self._remote_batches(names):
            if len(group) == 1 or start == stop:
                for name in group:
                    visit(name)
                continue
            with self._lock, self._file.read_window(start, stop):
                for name in group:
                    visit(name)

    def _module_payload_fork(self):
        if self._prefetch_fork is not None:
            return self._prefetch_fork
        file = self._raw_file
        if isinstance(file, _REMOTE_RANGE_FILES):
            fork = file.fork
        elif hasattr(os, "pread") and isinstance(
            file,
            (io.FileIO, io.BufferedReader, io.BufferedRandom, StreamRegion),
        ):
            try:
                fork = _snapshot_fork(file)
            except (ArchiveError, io.UnsupportedOperation):
                return None
        else:
            return None
        return partial(self._file.fork, fork) if self._encrypted else fork

    def _visit_module_payloads(self, names, visit, *, decode_workers=1):
        if decode_workers == 1:
            self._visit_payloads(names, partial(visit, self))
            return
        with self._lock, contextlib.ExitStack() as cursors:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            fork = self._module_payload_fork()
            cursor_lock = threading.Lock()
            worker = threading.local()

            def read_shared(offset, length):
                with cursor_lock:
                    return self._read_from(self._file, offset, length)

            def chunks(name):
                if fork is None:
                    yield from self._iter_payload(
                        name, CHUNK_BYTES, True, read_shared
                    )
                else:
                    cursor = getattr(worker, "cursor", None)
                    if cursor is None:
                        with cursor_lock:
                            cursor = cursors.enter_context(
                                contextlib.closing(fork())
                            )
                        worker.cursor = cursor
                    read_at = partial(self._read_from, cursor)
                    yield from self._iter_payload(
                        name, CHUNK_BYTES, True, read_at
                    )

            visit_decoded_payloads(
                names, chunks, partial(visit, self), decode_workers
            )

    def _load_local_state_dict(self, selected):
        result = OrderedDict()
        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
            file = self._file
            entries = self._entries
            dtypes = _TORCH_DTYPES
            numpy_view_dtypes = _NUMPY_VIEW_DTYPES
            limit = self._max_tensor_bytes
            native_order = sys.byteorder != "little"
            empty = torch.empty
            position = None
            items = (
                entries.items()
                if selected is self
                else ((name, entries[name]) for name in selected)
            )
            for name, info in items:
                if info.nbytes > limit:
                    raise ArchiveError(
                        f"Tensor {info.name!r} exceeds the materialization limit of {limit} bytes"
                    )
                dtype = dtypes.get(info.dtype)
                if dtype is None:
                    raise ArchiveError(
                        f"This PyTorch build does not support dtype {info.dtype!r}"
                    )
                try:
                    tensor = empty(info.shape, dtype=dtype, device="cpu")
                except (RuntimeError, OverflowError) as error:
                    raise ArchiveError(
                        f"Cannot allocate tensor {name!r} with shape "
                        f"{info.shape}: {error}"
                    ) from error
                if dtype in numpy_view_dtypes:
                    array = tensor.numpy()
                    raw = (
                        array.reshape(-1).view("B")
                        if native_order or not info.nbytes
                        else memoryview(array).cast("B")
                    )
                else:
                    raw = tensor.reshape(-1).view(torch.uint8).numpy()
                if info.codec == "raw":
                    _read_raw_output(
                        file,
                        info,
                        raw,
                        verify=True,
                        seek=position != info.offset,
                    )
                    position = info.offset + len(raw)
                    if native_order:
                        _native_byte_order(raw, DTYPES[info.dtype][1])
                else:
                    lane = DTYPES[info.dtype][1]
                    with contextlib.closing(self.iter_bytes(name)) as chunks:
                        _fill_cpu_bytes(raw, chunks, lane)
                    position = None
                result[name] = tensor
        return result

    def load_state_dict(self, names=None, *, max_selection_bytes=None):
        """Read selected tensors within an optional total CPU tensor byte limit."""
        selected = _state_dict_selection(self, names, max_selection_bytes)
        if (
            type(self) is ArchiveReader
            and getattr(getattr(self, "read"), "__func__", None) is _ARCHIVE_READ
            and self._prefetch_fork is None
            and self._active_payload_read is None
            and isinstance(
                self._file,
                (io.FileIO, io.BufferedReader, io.BufferedRandom),
            )
        ):
            result = self._load_local_state_dict(selected)
        else:
            result = OrderedDict()

            def read_tensor(name):
                result[name] = self[name]

            self._visit_payloads(selected, read_tensor)
        if self._metadata is not None:
            result._metadata = self.state_metadata
        return result

    def iter_tensors(self, names=None, *, prefetch_workers=None):
        """Yield `(name, tensor)` in selection order after each payload verifies."""
        return self._iter_materialized(
            names, prefetch_workers, self._read_tensor
        )

    def iter_numpy_arrays(
        self, names=None, *, prefetch_workers=None, allow_opaque=False
    ):
        """Yield verified CPU NumPy arrays with one final allocation per array."""
        if not isinstance(allow_opaque, bool):
            raise TypeError("allow_opaque must be a boolean")
        return self._iter_materialized(
            names,
            prefetch_workers,
            partial(self._read_ndarray, allow_opaque=allow_opaque),
        )

    def _iter_materialized(self, names, prefetch_workers, materialize):
        workers = (
            self._prefetch_workers
            if prefetch_workers is None
            else prefetch_workers
        )
        workers, _ = _archive_read_limits(workers, MAX_INDEX_BYTES)
        if isinstance(names, str):
            names = (names,)
        selected = {}
        for name in self if names is None else names:
            check_name(name)
            if name in selected:
                raise ArchiveError(
                    f"Tensor {name!r} was selected more than once"
                )
            selected[name] = self.info(name)

        with contextlib.ExitStack() as resources:
            with self._lock:
                if self._file.closed:
                    raise ValueError("Archive reader is closed")
                if not selected:
                    return
                fork = self._module_payload_fork()
                ranges = coalesce_ranges(
                    span
                    for info in selected.values()
                    for span in self._stored_ranges(info, CHUNK_BYTES)
                )
                raw_cursor = None
                if workers > 1:
                    if fork is None:
                        raise ArchiveError(
                            "Tensor stream prefetch requires a local, HTTP, S3, or Redis snapshot"
                        )
                    if self._has_remote_ciphertext():
                        file = resources.enter_context(
                            contextlib.closing(fork())
                        )
                        read_at = resources.enter_context(
                            file._read_range_windows(ranges, workers=workers)
                        )
                    else:
                        prefetch = resources.enter_context(
                            RangePrefetch(ranges, fork, workers)
                        )
                        read_at = prefetch.read
                else:
                    file = (
                        self._file
                        if fork is None
                        else resources.enter_context(contextlib.closing(fork()))
                    )
                    if isinstance(file, _REMOTE_RANGE_FILES):
                        read_at = resources.enter_context(
                            sequential_ranges(ranges, file)
                        )
                    elif self._has_remote_ciphertext():
                        read_at = resources.enter_context(
                            file._read_range_windows(ranges)
                        )
                    else:
                        read_at = partial(self._read_from, file)
                        if isinstance(
                            file,
                            (
                                _LocalCursor,
                                io.FileIO,
                                io.BufferedReader,
                                io.BufferedRandom,
                            ),
                        ):
                            raw_cursor = file
                self._tensor_streams.add(resources)

            try:
                for name in selected:
                    with self._lock:
                        if self._file.closed:
                            raise ValueError("Archive reader is closed")
                        info = selected[name]
                        if raw_cursor is not None and info.codec == "raw":
                            value = materialize(
                                name,
                                None,
                                read_raw=partial(
                                    _read_raw_output,
                                    raw_cursor,
                                    info,
                                    verify=True,
                                ),
                            )
                        else:
                            with contextlib.closing(
                                self._iter_payload(
                                    name, CHUNK_BYTES, True, read_at
                                )
                            ) as chunks:
                                value = materialize(name, chunks)
                    yield name, value
                    del value
            finally:
                with self._lock:
                    self._tensor_streams.discard(resources)
                    resources.close()

    def restore_module(self, module, *, streaming=False):
        """Verify and restore existing CPU state, optionally in bounded blocks."""
        targets = _restore_targets(self, module, streaming=streaming)
        self.verify()
        _restore_values(self, targets, self, streaming=streaming)

    def hydrate_mapped_module(self, module, *, max_mapping_bytes=None):
        """Fill a meta model with verified CPU mappings and preserve tied slots."""
        from ._module import hydrate_mapped_module

        return hydrate_mapped_module(
            self,
            module,
            partial(self.map_state_dict, max_mapping_bytes=max_mapping_bytes),
        )

    def hydrate_module(
        self,
        module,
        *,
        device="cpu",
        device_map=None,
        cuda_staging_buffers=0,
        decode_workers=1,
    ):
        """Materialize and publish verified weights for a fresh meta module.

        Use up to eight pinned 1 MiB slots to stage CUDA transfers by setting
        ``cuda_staging_buffers``. The default of zero uses synchronous copies.
        Increase ``decode_workers`` to stream and verify independent tensors
        concurrently while filling the destination tensors in order.
        """
        return _hydrate_module(
            self,
            module,
            device=device,
            device_map=device_map,
            cuda_staging_buffers=cuda_staging_buffers,
            decode_workers=decode_workers,
        )

    def load_into_module(
        self,
        module,
        *,
        names=None,
        prefixes=None,
        dtype_policy="exact",
        device=None,
        device_map=None,
        cuda_staging_buffers=0,
        decode_workers=1,
        journal_dir=None,
        max_journal_bytes=None,
    ):
        """Load selected existing or meta state after verifying its payloads.

        ``cuda_staging_buffers`` stages CUDA replacements. In-place updates
        use synchronous copies so their rollback journal stays consistent.
        """
        return _load_into_module(
            self,
            module,
            names=names,
            prefixes=prefixes,
            dtype_policy=dtype_policy,
            device=device,
            device_map=device_map,
            cuda_staging_buffers=cuda_staging_buffers,
            journal_dir=journal_dir,
            max_journal_bytes=max_journal_bytes,
            decode_workers=decode_workers,
        )

    def close(self):
        with self._lock, contextlib.ExitStack() as resources:
            resources.callback(self._file.close)
            for stream in self._tensor_streams:
                resources.callback(stream.close)
            self._tensor_streams.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


_ARCHIVE_READ = ArchiveReader.read

def save_state_dict(
    state_dict,
    path,
    *,
    compression="raw",
    encryption_key=None,
    encode_workers=1,
    tensor_compression=None,
):
    """Serialize a flat PyTorch state dictionary using a local archive.

    Up to four encoding workers can hash and compress independent dense
    CPU tensors. The writer adds payloads to the archive in state order.
    Use tensor_compression to override the default codec for named tensors.
    """
    _save_state_dict(
        state_dict,
        partial(ArchiveWriter, path),
        compression=compression,
        encryption_key=encryption_key,
        encode_workers=encode_workers,
        tensor_compression=tensor_compression,
    )


def save_state_dict_to_stream(
    state_dict,
    stream,
    *,
    compression="raw",
    encryption_key=None,
    encode_workers=1,
    tensor_compression=None,
):
    """Serialize a flat PyTorch state dictionary to a blocking binary stream.

    The caller owns the stream. A failed write may leave an incomplete frame.
    Use tensor_compression to override the default codec for named tensors.
    """
    _save_state_dict(
        state_dict,
        partial(ArchiveWriter.to_stream, stream),
        compression=compression,
        encryption_key=encryption_key,
        encode_workers=encode_workers,
        tensor_compression=tensor_compression,
    )


def _save_state_dict(
    state_dict,
    writer_factory,
    *,
    compression,
    encryption_key,
    encode_workers,
    tensor_compression,
):
    if not isinstance(state_dict, Mapping):
        raise TypeError("Expected a mapping from tensor names to tensors")
    encode_workers = check_worker_count(encode_workers, "encode_workers")
    codecs = _state_tensor_codecs(state_dict, tensor_compression)
    with writer_factory(
        compression=compression,
        state_metadata=getattr(state_dict, "_metadata", None),
        encryption_key=encryption_key,
    ) as writer:
        _append_state_pairs(
            writer,
            state_dict.items(),
            encode_workers,
            tensor_compression=codecs,
        )


def _state_tensor_codecs(state_dict, tensor_compression):
    if tensor_compression is None:
        return {}
    if not isinstance(tensor_compression, Mapping):
        raise TypeError("Tensor compression must map tensor names to codecs")
    codecs = dict(tensor_compression)
    for name, codec in codecs.items():
        check_name(name)
        if name not in state_dict:
            raise KeyError(
                f"Compression override names unknown tensor {name!r}"
            )
        if codec not in CODECS:
            raise ValueError(f"Compression must be one of {CODECS}")
    return codecs


def _append_state_pairs(
    writer, pairs, encode_workers, *, tensor_compression=None
):
    codecs = tensor_compression or {}
    if encode_workers == 1:
        for name, tensor in pairs:
            writer.add(name, tensor, compression=codecs.get(name))
    else:
        writer._add_parallel(pairs, encode_workers, tensor_compression=codecs)


def load_state_dict(
    path,
    *,
    max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
    max_selection_bytes=None,
    http=False,
    s3=False,
    s3_client=None,
    redis=False,
    redis_client=None,
    timeout=DEFAULT_HTTP_TIMEOUT,
    encryption_key=None,
    prefetch_workers=1,
    expected_index_sha256=None,
    max_range_retries=0,
):
    """Load all tensors from an archive onto CPU."""
    with ArchiveReader(
        path,
        max_tensor_bytes=max_tensor_bytes,
        http=http,
        s3=s3,
        s3_client=s3_client,
        redis=redis,
        redis_client=redis_client,
        timeout=timeout,
        encryption_key=encryption_key,
        prefetch_workers=prefetch_workers,
        expected_index_sha256=expected_index_sha256,
        max_range_retries=max_range_retries,
    ) as reader:
        return reader.load_state_dict(max_selection_bytes=max_selection_bytes)


def _repack_output_key(source_key, target_key, plaintext_output):
    if plaintext_output:
        if target_key is not None:
            raise ValueError(
                "Plaintext output cannot also have an encryption key"
            )
        return None
    return source_key if target_key is None else target_key


def repack_archive(
    source,
    destination,
    *,
    names=None,
    compression="raw",
    http=False,
    s3=False,
    s3_client=None,
    redis=False,
    redis_client=None,
    timeout=DEFAULT_HTTP_TIMEOUT,
    source_encryption_key=None,
    destination_encryption_key=None,
    plaintext_output=False,
    expected_index_sha256=None,
    max_range_retries=0,
):
    """Copy tensors through bounded I/O and retain source encryption by default.

    With compression="preserve", verify the logical contents while writing
    their existing raw or zlib encoding.
    """
    destination_encryption_key = _repack_output_key(
        source_encryption_key, destination_encryption_key, plaintext_output
    )
    destination = Path(destination)
    if not (http or s3 or redis):
        _separate_paths(Path(source), destination)
    if isinstance(names, str):
        names = (names,)
    preserve = compression == "preserve"
    with (
        ArchiveReader(
            source,
            http=http,
            s3=s3,
            s3_client=s3_client,
            redis=redis,
            redis_client=redis_client,
            timeout=timeout,
            encryption_key=source_encryption_key,
            expected_index_sha256=expected_index_sha256,
            max_range_retries=max_range_retries,
        ) as reader,
        ArchiveWriter(
            destination,
            compression="raw" if preserve else compression,
            state_metadata=reader.state_metadata,
            encryption_key=destination_encryption_key,
        ) as writer,
    ):

        def repack(name):
            info = reader.info(name)
            if preserve:
                with contextlib.closing(
                    reader._stored_chunks(info, CHUNK_BYTES, reader._read_at)
                ) as stored:
                    writer._copy_stored_encoding(info, stored)
                return
            writer._check_entry(name)
            with contextlib.closing(
                reader.iter_bytes(name, verify=False)
            ) as chunks:
                writer._append(
                    name,
                    info.dtype,
                    info.shape,
                    info.nbytes,
                    chunks,
                    expected_sha256=info.sha256,
                )

        reader._visit_payloads(reader if names is None else names, repack)


def publish_redis_archive(
    source,
    destination,
    *,
    overwrite=False,
    redis_client=None,
    timeout=DEFAULT_HTTP_TIMEOUT,
    encryption_key=None,
):
    """Stage, verify, and atomically publish a local archive in Redis."""
    if type(overwrite) is not bool:
        raise ValueError("Archive overwrite must be a boolean")

    def verify(stream):
        with ArchiveReader._from_stream(stream, encryption_key) as archive:
            archive.verify()

    with Path(source).open("rb") as file:
        put_verified_redis_archive(
            file,
            destination,
            verify,
            overwrite=overwrite,
            timeout=timeout,
            client=redis_client,
        )
