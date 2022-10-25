"""Tensorizer v2 file ownership, streaming payload I/O, and PyTorch conversion."""

from collections import OrderedDict
from collections.abc import Mapping
import contextlib
import copy
import hashlib
import operator
import os
from pathlib import Path
import sys
import tempfile
import threading
import zlib

import torch

from .format import (
    ArchiveError,
    CODECS,
    DTYPES,
    FOOTER,
    HEADER,
    INDEX_MAGIC,
    IntegrityError,
    MAGIC,
    MAX_OFFSET,
    TensorInfo,
    check_name,
    encode_index,
    read_index,
    tensor_nbytes,
)

CHUNK_BYTES = 1 << 20
DEFAULT_MAX_TENSOR_BYTES = 8 << 30


def _positive_integer(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    value = operator.index(value)
    if value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


class _AtomicFile:
    def __init__(self, path):
        self.path = Path(path)
        self.file = tempfile.NamedTemporaryFile(
            prefix=".tensorizer-",
            dir=self.path.parent,
            mode="w+b",
            delete=False,
        )
        self.stage = Path(self.file.name)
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


def _write(file, data):
    if file.write(data) != len(data):
        raise OSError("Short write while saving Tensorizer archive")


def _little_endian_chunks(tensor, lane_bytes):
    raw = tensor.reshape(-1).view(torch.uint8).numpy()
    with memoryview(raw) as data:
        for offset in range(0, len(data), CHUNK_BYTES):
            with data[offset : offset + CHUNK_BYTES] as chunk:
                if sys.byteorder == "little" or lane_bytes == 1:
                    yield chunk
                else:
                    import numpy as np

                    yield np.frombuffer(
                        chunk, dtype=f"u{lane_bytes}"
                    ).byteswap().tobytes()


class ArchiveWriter:
    """Write named dense tensors to an atomically published local archive."""

    def __init__(self, path, *, compression="raw", state_metadata=None):
        if compression not in CODECS:
            raise ValueError(f"Compression must be one of {CODECS}")
        # Validate before opening even an empty archive destination.
        encode_index((), state_metadata)
        self._metadata = copy.deepcopy(state_metadata)
        self._compression = compression
        self._entries = {}
        self._output = _AtomicFile(path)
        try:
            _write(self._output.file, HEADER.pack(MAGIC, 0))
        except BaseException:
            self.abort()
            raise

    def add(self, name, tensor):
        """Append one logical tensor. Returns its immutable index entry."""
        file = self._output.file
        if file.closed:
            raise ValueError("Archive writer is closed")
        check_name(name)
        if name in self._entries:
            raise ArchiveError(f"Duplicate tensor name {name!r}")
        if (
            not isinstance(tensor, torch.Tensor)
            or torch.nn.parameter.is_lazy(tensor)
            or tensor.is_meta
            or tensor.is_quantized
            or tensor.is_nested
            or tensor.layout != torch.strided
        ):
            raise ArchiveError(f"{name!r} must be a materialized dense strided tensor")
        dtype = str(tensor.dtype).removeprefix("torch.")
        shape = tuple(tensor.shape)
        nbytes = tensor_nbytes(dtype, shape)
        tensor = tensor.detach().to("cpu").resolve_conj().resolve_neg().contiguous()
        codec = self._compression if nbytes else "raw"
        compress = zlib.compressobj() if codec == "zlib" else None
        offset = file.tell()
        digest = hashlib.sha256()
        try:
            for chunk in _little_endian_chunks(tensor, DTYPES[dtype][1]):
                digest.update(chunk)
                _write(file, chunk if compress is None else compress.compress(chunk))
            if compress is not None:
                _write(file, compress.flush())
            stored_nbytes = file.tell() - offset
            if file.tell() > MAX_OFFSET:
                raise ArchiveError(
                    "Archive payload exceeds the signed file offset limit"
                )
            info = TensorInfo(
                name,
                dtype,
                shape,
                offset,
                stored_nbytes,
                nbytes,
                codec,
                digest.hexdigest(),
            )
            self._entries[name] = info
            return info
        except BaseException:
            self.abort()
            raise

    def commit(self):
        """Publish the complete archive, replacing its output path atomically."""
        if self._output.committed:
            return
        file = self._output.file
        if file.closed:
            raise ValueError("Archive writer was aborted")
        try:
            index = encode_index(self._entries.values(), self._metadata)
            offset = file.tell()
            _write(file, index)
            _write(
                file,
                FOOTER.pack(
                    INDEX_MAGIC, offset, len(index), hashlib.sha256(index).digest()
                ),
            )
            self._output.commit()
        except BaseException:
            self.abort()
            raise

    def abort(self):
        """Discard staged writes without modifying a previously published archive."""
        with contextlib.suppress(OSError):
            self._output.close()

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
    """A seekable local archive with streaming verification and named tensor access."""

    def __init__(self, path, *, max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES):
        self._max_tensor_bytes = _positive_integer(
            max_tensor_bytes, "Tensor byte limit"
        )
        self._file = Path(path).open("rb")
        self._lock = threading.Lock()
        try:
            self._entries, self._metadata = read_index(self._file)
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
    def state_metadata(self):
        return copy.deepcopy(self._metadata)

    def info(self, name):
        """Return an indexed tensor's metadata without reading its payload."""
        return self._entries[name]

    def _read_at(self, offset, length):
        with self._lock:
            self._file.seek(offset)
            data = self._file.read(length)
        if len(data) != length:
            raise ArchiveError("Unexpected end of archive tensor payload")
        return data

    def _stored_chunks(self, info, size):
        for start in range(0, info.stored_nbytes, size):
            yield self._read_at(
                info.offset + start, min(size, info.stored_nbytes - start)
            )

    def _decoded_chunks(self, info, size):
        size = min(size, CHUNK_BYTES)
        stored = self._stored_chunks(info, size)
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

    def iter_bytes(self, name, *, chunk_bytes=CHUNK_BYTES, verify=True):
        """Yield little-endian payload bytes. With verification, exhaust the iterator."""
        size = _positive_integer(chunk_bytes, "Chunk size")
        if size > MAX_OFFSET:
            raise ValueError("Chunk size exceeds the signed file length limit")
        with self._lock:
            if self._file.closed:
                raise ValueError("Archive reader is closed")
        info = self.info(name)
        digest = hashlib.sha256() if verify else None
        received = 0
        for chunk in self._decoded_chunks(info, size):
            received += len(chunk)
            if received > info.nbytes:
                raise ArchiveError(
                    f"Decoded tensor {name!r} exceeds its declared length"
                )
            if digest is not None:
                digest.update(chunk)
            yield chunk
        if received != info.nbytes:
            raise ArchiveError(
                f"Decoded tensor {name!r} does not match its declared length"
            )
        if digest is not None and digest.hexdigest() != info.sha256:
            raise IntegrityError(f"Tensor {name!r} SHA-256 verification failed")

    def read(self, name, *, verify=True):
        """Materialize a named tensor on CPU."""
        info = self.info(name)
        if info.nbytes > self._max_tensor_bytes:
            raise ArchiveError(
                f"Tensor {name!r} exceeds the materialization limit of {self._max_tensor_bytes} bytes"
            )
        dtype = getattr(torch, info.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ArchiveError(
                f"This PyTorch build does not support dtype {info.dtype!r}"
            )
        try:
            tensor = torch.empty(info.shape, dtype=dtype, device="cpu")
        except (RuntimeError, OverflowError) as error:
            raise ArchiveError(
                f"Cannot allocate tensor {name!r} with shape {info.shape}: {error}"
            ) from error
        raw = tensor.reshape(-1).view(torch.uint8).numpy()
        with memoryview(raw) as target:
            offset = 0
            for chunk in self.iter_bytes(name, verify=verify):
                target[offset : offset + len(chunk)] = chunk
                offset += len(chunk)
        lane = DTYPES[info.dtype][1]
        if sys.byteorder != "little" and lane > 1:
            raw.view(f"u{lane}").byteswap(inplace=True)
        return tensor

    def verify(self, names=None):
        """Check stored payloads without allocating complete tensors."""
        if isinstance(names, str):
            names = (names,)
        for name in self if names is None else names:
            for _ in self.iter_bytes(name):
                pass

    def load_state_dict(self, names=None):
        """Read selected tensors as a PyTorch state dictionary."""
        if isinstance(names, str):
            names = (names,)
        selected = self if names is None else names
        result = OrderedDict((name, self[name]) for name in selected)
        if self._metadata is not None:
            result._metadata = self.state_metadata
        return result

    def close(self):
        with self._lock:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def save_state_dict(state_dict, path, *, compression="raw"):
    """Serialize a flat PyTorch state dictionary using a local archive."""
    if not isinstance(state_dict, Mapping):
        raise TypeError("Expected a mapping from tensor names to tensors")
    with ArchiveWriter(
        path,
        compression=compression,
        state_metadata=getattr(state_dict, "_metadata", None),
    ) as writer:
        for name, tensor in state_dict.items():
            writer.add(name, tensor)


def load_state_dict(path, *, max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES):
    """Load all tensors from a local archive onto CPU."""
    with ArchiveReader(path, max_tensor_bytes=max_tensor_bytes) as reader:
        return reader.load_state_dict()
