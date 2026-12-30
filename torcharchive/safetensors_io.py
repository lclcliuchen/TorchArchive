"""Stream local Safetensors files and indexed archives through their wire formats."""

import hashlib
import io
import json
import os
import stat
import struct
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from ._mapped_numpy import map_raw_torch
from ._stream_region import BlockingInput, BlockingOutput, StreamRegion
from .archive import (
    CHUNK_BYTES,
    ArchiveReader,
    ArchiveWriter,
    _AtomicFile,
    _binary_file_stat,
    _check_output_file,
    _checked_tensor_chunks,
    _hex_digest,
    _positive_integer,
    _separate_paths,
    _write,
)
from .archive_index import _check_forward_output_stream, _open_archive_frame
from .format import (
    DTYPES,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    TensorInfo,
    _no_duplicate_fields,
    check_name,
)
from .legacy import _LEGACY_METADATA

_HEADER_BYTES = struct.Struct("<Q")
_MAX_HEADER_BYTES = 100_000_000
_MAX_UNSIGNED = (1 << 64) - 1
_HEADER_INTEGER_LIMIT = 10**20
_METADATA = "__metadata__"
_NATIVE_METADATA = "__torcharchive_safetensors__"
_METADATA_FORMAT = "safetensors-string-map-v1"
_DTYPE_FROM_WIRE = {
    "BOOL": "bool",
    "U8": "uint8",
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
    "C64": "complex64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "F8_E4M3FNUZ": "float8_e4m3fnuz",
    "F8_E5M2FNUZ": "float8_e5m2fnuz",
}
_DTYPE_TO_WIRE = {dtype: wire for wire, dtype in _DTYPE_FROM_WIRE.items()}


@dataclass(frozen=True, slots=True)
class _TensorRange:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


def _revision(metadata):
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _open_local(path):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ArchiveError(
                "Safetensors conversion requires a regular input file"
            )
        return os.fdopen(descriptor, "rb"), metadata
    except BaseException:
        with suppress(OSError):
            os.close(descriptor)
        raise


def _verify_source(file, path, initial):
    try:
        current = path.stat()
    except FileNotFoundError:
        raise IntegrityError(
            "Input file was removed during conversion"
        ) from None
    revision = _revision(initial)
    if (
        _revision(os.fstat(file.fileno())) != revision
        or _revision(current) != revision
    ):
        raise IntegrityError("Input file changed during conversion")


def _chunk_size(value):
    size = _positive_integer(value, "Conversion chunk size")
    if size > CHUNK_BYTES:
        raise ValueError(
            f"Conversion chunk size must be at most {CHUNK_BYTES} bytes"
        )
    return size


def _read_exact(file, size, part):
    data = file.read(size)
    if not isinstance(data, bytes):
        raise TypeError("Safetensors stream reads must return bytes")
    if len(data) == size:
        return data
    if len(data) > size:
        raise ArchiveError(f"Safetensors {part} read returned too many bytes")
    if not data:
        raise ArchiveError(f"Truncated Safetensors {part}")
    complete = bytearray(data)
    while len(complete) < size:
        count = size - len(complete)
        chunk = file.read(count)
        if not isinstance(chunk, bytes):
            raise TypeError("Safetensors stream reads must return bytes")
        if len(chunk) > count:
            raise ArchiveError(f"Safetensors {part} read returned too many bytes")
        if not chunk:
            raise ArchiveError(f"Truncated Safetensors {part}")
        complete.extend(chunk)
    return bytes(complete)


def _check_utf8(value, label):
    if value.isascii():
        return
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ArchiveError(f"Safetensors {label} must be valid UTF-8") from None


def _name(name):
    if (
        isinstance(name, str)
        and name
        and "\0" not in name
        and name != _METADATA
        and name.isascii()
    ):
        return name
    check_name(name)
    if name == _METADATA:
        raise ArchiveError(
            f"Safetensors reserves the name {_METADATA!r} for metadata"
        )
    _check_utf8(name, "tensor name")
    return name


def _string_metadata(value):
    if not isinstance(value, Mapping):
        raise ArchiveError(
            "Safetensors metadata must be a string-to-string mapping"
        )
    result = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise ArchiveError(
                "Safetensors metadata must be a string-to-string mapping"
            )
        _check_utf8(key, "metadata key")
        _check_utf8(item, "metadata value")
        result[key] = item
    return result


def _safetensors_nbytes(dtype, shape):
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ArchiveError(f"Unsupported tensor dtype {dtype!r}")
    if not isinstance(shape, (list, tuple)) or len(shape) > 64:
        raise ArchiveError("Tensor shape must contain at most 64 dimensions")
    elements = 1
    overflow = False
    for dimension in shape:
        if type(dimension) is not int or not 0 <= dimension <= MAX_OFFSET:
            raise ArchiveError(
                "Tensor dimension must be a nonnegative 64-bit file integer"
            )
        elements *= dimension
        if elements > _MAX_UNSIGNED:
            overflow = True
    nbytes = elements * DTYPES[dtype][0]
    if not 0 <= nbytes <= MAX_OFFSET:
        raise ArchiveError(
            "Tensor byte length must be a nonnegative 64-bit file integer"
        )
    if overflow:
        raise ArchiveError("Safetensors shape exceeds its element count limit")
    if nbytes > _MAX_UNSIGNED // 8:
        raise ArchiveError("Safetensors tensor exceeds its bit count limit")
    return nbytes


def _header_integer(value):
    if len(value) > 20 or value.startswith("-"):
        raise ArchiveError(
            "Safetensors header integers must be nonnegative and bounded"
        )
    return int(value)


def _noninteger_number(_):
    raise ArchiveError("Safetensors header numbers must be integers")


_HEADER_DECODER = json.JSONDecoder(
    object_pairs_hook=_no_duplicate_fields,
    parse_float=_noninteger_number,
    parse_constant=_noninteger_number,
)


def _read_header(
    file,
    file_size,
    *,
    remaining_header_bytes=None,
    expected_header_sha256=None,
    include_sha256=False,
):
    prefix = _read_exact(file, _HEADER_BYTES.size, "prefix")
    (length,) = _HEADER_BYTES.unpack(prefix)
    if not 2 <= length <= _MAX_HEADER_BYTES:
        raise ArchiveError(
            "Safetensors header length exceeds its supported bounds"
        )
    payload_offset = _HEADER_BYTES.size + length
    if (
        remaining_header_bytes is not None
        and payload_offset > remaining_header_bytes
    ):
        raise ArchiveError(
            "Combined Safetensors headers exceed their size limit"
        )
    if file_size is not None and not payload_offset <= file_size <= MAX_OFFSET:
        raise ArchiveError("Safetensors header or file size is invalid")
    encoded = _read_exact(file, length, "header")
    fingerprint = None
    if include_sha256 or expected_header_sha256 is not None:
        digest = hashlib.sha256(prefix)
        digest.update(encoded)
        fingerprint = digest.hexdigest()
        if (
            expected_header_sha256 is not None
            and fingerprint != expected_header_sha256
        ):
            raise IntegrityError(
                "Safetensors shard header SHA-256 does not match the expected fingerprint"
            )
    try:
        header = encoded.decode("utf-8")
        if not header.startswith("{"):
            raise ArchiveError(
                "Safetensors header must start with a JSON object"
            )
        items, stop = _HEADER_DECODER.raw_decode(header)
        if header[stop:].strip(" "):
            raise ArchiveError(
                "Safetensors header has invalid trailing padding"
            )
    except ArchiveError:
        raise
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ArchiveError(
            f"Invalid Safetensors JSON header: {error}"
        ) from None
    except ValueError:
        raise ArchiveError(
            "Safetensors header integers must be nonnegative and bounded"
        ) from None

    metadata = (
        _string_metadata(items.pop(_METADATA)) if _METADATA in items else None
    )
    records = {}
    for name, value in items.items():
        _name(name)
        if not isinstance(value, dict) or value.keys() != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            raise ArchiveError(f"Invalid Safetensors descriptor for {name!r}")
        wire, shape, offsets = (
            value["dtype"],
            value["shape"],
            value["data_offsets"],
        )
        if isinstance(shape, list):
            for dimension in shape:
                if type(dimension) is int and not 0 <= dimension < _HEADER_INTEGER_LIMIT:
                    raise ArchiveError(
                        "Safetensors header integers must be nonnegative and bounded"
                    )
        if isinstance(offsets, list):
            for offset in offsets:
                if type(offset) is int and not 0 <= offset < _HEADER_INTEGER_LIMIT:
                    raise ArchiveError(
                        "Safetensors header integers must be nonnegative and bounded"
                    )
        dtype = _DTYPE_FROM_WIRE.get(wire) if isinstance(wire, str) else None
        if dtype is None:
            raise ArchiveError(f"Unsupported Safetensors dtype for {name!r}")
        nbytes = _safetensors_nbytes(dtype, shape)
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(
                type(offset) is not int or not 0 <= offset <= MAX_OFFSET
                for offset in offsets
            )
            or offsets[1] - offsets[0] != nbytes
        ):
            raise ArchiveError(
                f"Safetensors byte offsets disagree with the shape of {name!r}"
            )
        records[name] = _TensorRange(dtype, tuple(shape), *offsets)

    end = 0
    for record in sorted(
        records.values(), key=lambda item: (item.start, item.end)
    ):
        if record.start != end:
            raise ArchiveError(
                "Safetensors data offsets contain a gap or overlap"
            )
        end = record.end
    if end > MAX_OFFSET - payload_offset:
        raise ArchiveError(
            "Safetensors payload exceeds the signed file length limit"
        )
    if file_size is not None and end != file_size - payload_offset:
        raise ArchiveError("Safetensors data offsets do not cover the payload")
    result = (records, metadata, payload_offset)
    return (*result, fingerprint) if include_sha256 else result


def _selected_names(records, names):
    if names is None:
        yield from sorted(records)
        return
    if isinstance(names, str):
        names = (names,)
    seen = set()
    for name in names:
        _name(name)
        if name in seen:
            raise ArchiveError(f"Tensor {name!r} was selected more than once")
        if name not in records:
            raise KeyError(name)
        seen.add(name)
        yield name


def _tensor_digest_map(expected):
    if expected is None:
        return None
    if not isinstance(expected, Mapping):
        raise TypeError(
            "Safetensors tensor digests must map names to SHA-256 values"
        )
    result = {}
    for name, value in expected.items():
        _name(name)
        digest = _hex_digest(value, f"Safetensors tensor {name!r}")
        if digest is None:
            raise IntegrityError(
                f"Expected Safetensors digest is missing for {name!r}"
            )
        result[name] = digest.hex()
    return result


def _selected_tensor_digests(selected, digests):
    if digests is None:
        return {}
    for name in selected:
        if name not in digests:
            raise IntegrityError(
                f"Expected Safetensors digest is missing for {name!r}"
            )
    return digests


def _range_chunks(file, start, length, chunk_bytes):
    file.seek(start)
    yield from _payload_chunks(file, length, chunk_bytes)


def _payload_chunks(file, length, chunk_bytes):
    while length:
        size = min(length, chunk_bytes)
        yield _read_exact(file, size, "payload")
        length -= size


def _forward_payload_chunks(source, length, chunk_bytes):
    while length:
        size = min(length, chunk_bytes)
        block = source.read_block(size, full=True)
        if len(block) != size:
            raise ArchiveError("Truncated Safetensors payload")
        yield block
        length -= size


def _native_metadata(metadata):
    if metadata is None:
        return None
    return {_NATIVE_METADATA: {"format": _METADATA_FORMAT, "strings": metadata}}


def _append_range(
    writer, name, record, file, base, chunk_bytes, *, expected_sha256=None
):
    length = record.end - record.start
    writer._check_entry(name)
    if length <= chunk_bytes and writer._entry_codec(length, None) == "raw":
        file.seek(base + record.start)
        data = _read_exact(file, length, "payload")
        return writer._append_raw_bytes(
            name,
            record.dtype,
            record.shape,
            length,
            data,
            expected_sha256=expected_sha256,
        )
    writer._append(
        name,
        record.dtype,
        record.shape,
        length,
        _range_chunks(file, base + record.start, length, chunk_bytes),
        expected_sha256=expected_sha256,
    )


def _export_metadata(state_metadata, metadata):
    if metadata is not None:
        return _string_metadata(metadata)
    section = (state_metadata or {}).get(_NATIVE_METADATA, {})
    if section.get("format") != _METADATA_FORMAT:
        return None
    if section.keys() != {"format", "strings"}:
        raise ArchiveError("Invalid indexed Safetensors metadata section")
    return _string_metadata(section["strings"])


def _check_plaintext_output(source_encryption_key, plaintext_output):
    if type(plaintext_output) is not bool:
        raise ValueError("Plaintext output must be a boolean")
    if source_encryption_key is not None and not plaintext_output:
        raise ValueError(
            "Exporting an encrypted archive requires plaintext_output=True"
        )


def _export_selection(reader, names, metadata):
    state_metadata = reader.state_metadata
    legacy = (state_metadata or {}).get(_LEGACY_METADATA, {})
    if (
        names is None
        and legacy.get("wire_version") in (4, 5)
        and legacy.get("metadata_only")
    ):
        raise ArchiveError(
            "Safetensors cannot export metadata-only tensors. "
            "Select materialized tensor names explicitly."
        )
    return tuple(_selected_names(reader, names)), _export_metadata(
        state_metadata, metadata
    )


def _output_header(reader, names, metadata):
    items = {}
    if metadata is not None:
        items[_METADATA] = {key: metadata[key] for key in sorted(metadata)}
    offset = 0
    for name in names:
        _name(name)
        info = reader.info(name)
        wire = _DTYPE_TO_WIRE.get(info.dtype)
        if wire is None:
            raise ArchiveError(
                f"Tensor {name!r} has no supported Safetensors dtype"
            )
        end = offset + _safetensors_nbytes(info.dtype, info.shape)
        items[name] = {
            "dtype": wire,
            "shape": info.shape,
            "data_offsets": (offset, end),
        }
        offset = end
    header = json.dumps(
        items, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    header += b" " * (-len(header) % _HEADER_BYTES.size)
    if len(header) > _MAX_HEADER_BYTES:
        raise ArchiveError("Safetensors output header exceeds its size limit")
    if _HEADER_BYTES.size + len(header) + offset > MAX_OFFSET:
        raise ArchiveError(
            "Safetensors output exceeds the signed file length limit"
        )
    return header


def _hold_final_chunk(chunks):
    previous = None
    for chunk in chunks:
        if previous is not None:
            yield previous
        previous = chunk
    if previous is not None:
        yield previous


def _write_safetensors_header(file, header):
    _write(file, _HEADER_BYTES.pack(len(header)))
    _write(file, header)


def _write_checkpoint(
    file,
    reader,
    names,
    header,
    chunk_bytes,
    *,
    check_cancel=None,
    hold_final_chunk=False,
):
    _write_safetensors_header(file, header)

    def write_payload(name):
        with closing(
            reader.iter_bytes(name, chunk_bytes=chunk_bytes)
        ) as chunks:
            payload = _hold_final_chunk(chunks) if hold_final_chunk else chunks
            for chunk in payload:
                if check_cancel is not None:
                    check_cancel()
                _write(file, chunk)

    if isinstance(reader, ArchiveReader) and chunk_bytes == CHUNK_BYTES:
        reader._visit_payloads(names, write_payload)
    else:
        for name in names:
            write_payload(name)


def _fingerprint_payloads(file, records, base, names, chunk_bytes):
    digests = {}
    for name in names:
        record = records[name]
        digest = hashlib.sha256()
        for chunk in _range_chunks(
            file, base + record.start, record.end - record.start, chunk_bytes
        ):
            digest.update(chunk)
        digests[name] = digest.hexdigest()
    return digests


def fingerprint_safetensors(
    source, *, names=None, chunk_bytes=CHUNK_BYTES, max_header_bytes=None
):
    """Return wire-header and selected payload SHA-256 values from a trusted file."""
    chunk_bytes = _chunk_size(chunk_bytes)
    if max_header_bytes is not None:
        max_header_bytes = _positive_integer(
            max_header_bytes, "Safetensors header byte limit"
        )
    source = Path(source)
    file, initial = _open_local(source)
    with file:
        records, _, base, header = _read_header(
            file,
            initial.st_size,
            include_sha256=True,
            remaining_header_bytes=max_header_bytes,
        )
        selected = tuple(_selected_names(records, names))
        digests = _fingerprint_payloads(
            file, records, base, selected, chunk_bytes
        )
        _verify_source(file, source, initial)
    return {"expected_header_sha256": header, "tensor_sha256": digests}


def _safetensors_mapping_infos(records, base, names, digests):
    for name in names:
        record = records[name]
        width = record.end - record.start
        yield TensorInfo(
            name,
            record.dtype,
            record.shape,
            base + record.start,
            width,
            width,
            "raw",
            digests[name],
        )


def map_safetensors_state_dict(
    source,
    *,
    expected_header_sha256,
    tensor_sha256,
    names=None,
    max_mapping_bytes=None,
):
    """Map trusted Safetensors data as copy-on-write CPU tensor storage.

    Supply the expected wire-header digest and the payload digest of every
    selected tensor. The file must remain stable while mappings are in use.
    """
    expected = _hex_digest(expected_header_sha256, "Safetensors header")
    if expected is None:
        raise ValueError("A trusted Safetensors header SHA-256 is required")
    digests = _tensor_digest_map(tensor_sha256)
    if digests is None:
        raise ValueError("Trusted Safetensors tensor digests are required")
    source = Path(source)
    file, initial = _open_local(source)
    with file:
        records, _, base = _read_header(
            file, initial.st_size, expected_header_sha256=expected.hex()
        )
        selected = tuple(_selected_names(records, names))
        digests = _selected_tensor_digests(selected, digests)
        _verify_source(file, source, initial)
        mapped = map_raw_torch(
            file,
            _safetensors_mapping_infos(records, base, selected, digests),
            archive_offset=0,
            max_mapping_bytes=max_mapping_bytes,
        )
        _verify_source(file, source, initial)
        return mapped


def import_safetensors(
    source,
    destination,
    *,
    names=None,
    compression="raw",
    encryption_key=None,
    chunk_bytes=CHUNK_BYTES,
    expected_header_sha256=None,
    tensor_sha256=None,
):
    """Convert selected local Safetensors values to an atomic indexed archive."""
    chunk_bytes = _chunk_size(chunk_bytes)
    header_digest = _hex_digest(expected_header_sha256, "Safetensors header")
    digests = _tensor_digest_map(tensor_sha256)
    source, destination = Path(source), Path(destination)
    _separate_paths(source, destination)
    file, initial = _open_local(source)
    with ExitStack() as inputs:
        inputs.enter_context(file)
        records, metadata, base = _read_header(
            file,
            initial.st_size,
            expected_header_sha256=(
                header_digest.hex() if header_digest is not None else None
            ),
        )
        selected = tuple(_selected_names(records, names))
        digests = _selected_tensor_digests(selected, digests)
        with ArchiveWriter(
            destination,
            compression=compression,
            encryption_key=encryption_key,
            state_metadata=_native_metadata(metadata),
        ) as writer:
            for name in selected:
                _append_range(
                    writer,
                    name,
                    records[name],
                    file,
                    base,
                    chunk_bytes,
                    expected_sha256=digests.get(name),
                )
            _verify_source(file, source, initial)
            _separate_paths(source, destination)
            inputs.close()
    return destination


def import_safetensors_stream(
    stream,
    destination,
    *,
    length=None,
    max_archive_bytes=None,
    names=None,
    compression="raw",
    encryption_key=None,
    close_stream=False,
    chunk_bytes=CHUNK_BYTES,
    max_header_bytes=_MAX_HEADER_BYTES + _HEADER_BYTES.size,
    expected_header_sha256=None,
    tensor_sha256=None,
):
    """Stream one Safetensors frame to a native archive in physical tensor order.

    The source needs only blocking binary reads. Give an exact frame length
    to keep following bytes available, or set a byte budget to read to EOF.
    Selected payloads are published after the complete input is validated.
    """
    if isinstance(stream, io.TextIOBase) or not callable(
        getattr(stream, "read", None)
    ):
        raise TypeError("Safetensors input must be a blocking binary stream")
    if not isinstance(close_stream, bool):
        raise TypeError("close_stream must be a boolean")
    if close_stream and not callable(getattr(stream, "close", None)):
        raise TypeError("An owned Safetensors stream must support close")
    digests = _tensor_digest_map(tensor_sha256)
    if length is not None:
        length = _positive_integer(length, "Safetensors stream length")
    if max_archive_bytes is None:
        if length is None:
            raise ValueError(
                "Supply a Safetensors stream byte limit or an exact length"
            )
        limit = length
    else:
        limit = _positive_integer(
            max_archive_bytes, "Safetensors stream byte limit"
        )
    minimum = _HEADER_BYTES.size + 2
    if length is not None and length < minimum:
        raise ArchiveError("Safetensors frame is too short for its header")
    if not minimum <= limit <= MAX_OFFSET:
        raise ValueError(
            "Safetensors stream byte limit is outside the supported file length range"
        )
    if length is not None and length > limit:
        raise ArchiveError("Safetensors stream length exceeds its byte limit")
    header_limit = _positive_integer(
        max_header_bytes, "Safetensors header byte limit"
    )
    chunk_bytes = _chunk_size(chunk_bytes)
    header_digest = _hex_digest(expected_header_sha256, "Safetensors header")
    destination = Path(destination)
    _check_output_file(stream, destination)

    with ExitStack() as inputs:
        if close_stream:
            inputs.callback(stream.close)
        records, metadata, base = _read_header(
            stream,
            length,
            remaining_header_bytes=min(header_limit, limit),
            expected_header_sha256=(
                header_digest.hex() if header_digest is not None else None
            ),
        )
        selected = tuple(_selected_names(records, names))
        digests = _selected_tensor_digests(selected, digests)
        selected = set(selected)
        order = sorted(
            records.items(), key=lambda item: (item[1].start, item[1].end)
        )
        span = order[-1][1].end if order else 0
        if base + span > limit:
            raise ArchiveError(
                "Safetensors header declares a payload beyond the stream byte limit"
            )
        forward = BlockingInput(
            stream, max(1, min(span, chunk_bytes)), "Safetensors"
        )
        with ArchiveWriter(
            destination,
            compression=compression,
            encryption_key=encryption_key,
            state_metadata=_native_metadata(metadata),
        ) as writer:
            for name, record in order:
                chunks = _forward_payload_chunks(
                    forward, record.end - record.start, chunk_bytes
                )
                if name in selected:
                    writer.add_bytes(
                        name,
                        record.dtype,
                        record.shape,
                        chunks,
                        expected_sha256=digests.get(name),
                    )
                else:
                    for _ in chunks:
                        pass
            if length is None:
                if forward.read_block(1):
                    raise IntegrityError(
                        "Trailing bytes after the Safetensors stream payload"
                    )
            _check_output_file(stream, destination)
            inputs.close()
    return destination


@contextmanager
def _archive_export_source(
    source,
    key,
    plaintext_output,
    expected_index_sha256,
    *,
    destination=None,
    stream=None,
):
    with ExitStack() as resources:
        if isinstance(source, ArchiveReader):
            reader = source
            if key is not None:
                raise ValueError(
                    "An open archive reader already has its source key"
                )
            _check_plaintext_output(reader._encrypted or None, plaintext_output)
            expect = _hex_digest(expected_index_sha256, "archive index")
            resources.enter_context(reader._lock)
            if reader._file.closed:
                raise ValueError("Archive reader is closed")
            if expect is not None and reader.index_sha256 != expect.hex():
                raise IntegrityError("Index does not match its trusted SHA-256")
            path = None
            file = reader._raw_file
            if isinstance(file, StreamRegion):
                file = file.source
            initial = _binary_file_stat(file)
        else:
            _check_plaintext_output(key, plaintext_output)
            path = Path(source)
            if destination is not None:
                _separate_paths(path, destination)
            file, initial = _open_local(path)
            resources.enter_context(file)
            reader = resources.enter_context(
                ArchiveReader._from_stream(
                    file, key, expected_index_sha256=expected_index_sha256
                )
            )

        output_stat = _binary_file_stat(stream)
        if (
            initial is not None
            and output_stat is not None
            and os.path.samestat(initial, output_stat)
        ):
            raise ValueError("Input and output must be separate files")

        def check():
            if path is not None:
                _verify_source(file, path, initial)
                if destination is not None:
                    _separate_paths(path, destination)
            else:
                if initial is not None and _revision(
                    _binary_file_stat(file)
                ) != _revision(initial):
                    raise IntegrityError("Input file changed during conversion")
                if destination is not None:
                    _check_output_file(file, destination)

        check()
        yield reader, check


def export_safetensors(
    source,
    destination,
    *,
    names=None,
    source_encryption_key=None,
    plaintext_output=False,
    metadata=None,
    chunk_bytes=CHUNK_BYTES,
    expected_index_sha256=None,
):
    """Stream selected tensors from a path or an open reader to an atomic file."""
    chunk_bytes = _chunk_size(chunk_bytes)
    destination = Path(destination)
    with ExitStack() as inputs:
        reader, check = inputs.enter_context(
            _archive_export_source(
                source,
                source_encryption_key,
                plaintext_output,
                expected_index_sha256,
                destination=destination,
            )
        )
        selected, output_metadata = _export_selection(reader, names, metadata)
        header = _output_header(reader, selected, output_metadata)
        with _AtomicFile(destination) as output:
            _write_checkpoint(
                output.file, reader, selected, header, chunk_bytes
            )
            check()
            inputs.close()
            output.commit()
    return destination


def export_safetensors_stream(
    source,
    stream,
    *,
    names=None,
    source_encryption_key=None,
    plaintext_output=False,
    metadata=None,
    chunk_bytes=CHUNK_BYTES,
    expected_index_sha256=None,
    preverify=True,
):
    """Verify a path or an open archive reader and emit a Safetensors frame.

    The default verifies every selected payload before emitting the header.
    With preverify disabled, a failed tensor digest leaves an incomplete
    frame. The byte count is returned and both streams stay open.
    """
    if not isinstance(preverify, bool):
        raise TypeError("preverify must be a boolean")
    output = BlockingOutput(stream, "Safetensors")
    chunk_bytes = _chunk_size(chunk_bytes)
    with _archive_export_source(
        source,
        source_encryption_key,
        plaintext_output,
        expected_index_sha256,
        stream=stream,
    ) as (reader, check):
        selected, output_metadata = _export_selection(reader, names, metadata)
        header = _output_header(reader, selected, output_metadata)
        if preverify:
            reader.verify(selected)
            payloads = selected
        else:
            empty = tuple(
                name for name in selected if not reader.info(name).nbytes
            )
            reader.verify(empty)
            payloads = tuple(
                name for name in selected if reader.info(name).nbytes
            )
        check()
        _write_checkpoint(
            output,
            reader,
            payloads,
            header,
            chunk_bytes,
            check_cancel=check,
            hold_final_chunk=not preverify,
        )
        check()
        output.flush()
        return (
            _HEADER_BYTES.size
            + len(header)
            + sum(reader.info(name).nbytes for name in selected)
        )


def _write_forward_safetensors(file, archive, selected, header, complete):
    data_names = [
        name
        for name in archive
        if name in selected and archive.info(name).nbytes
    ]
    last_name = data_names[-1] if data_names else None
    if last_name is not None:
        _write_safetensors_header(file, header)
    tail = None

    def write_values(info, decoded):
        nonlocal tail
        remaining = info.nbytes
        for chunk in _checked_tensor_chunks(info, decoded):
            remaining -= len(chunk)
            if info.name == last_name and not remaining:
                tail = bytes(chunk)
            else:
                _write(file, chunk)

    archive.visit_tensors(selected, write_values)
    complete()
    if tail is None:
        _write_safetensors_header(file, header)
    else:
        _write(file, tail)


def export_safetensors_from_archive_stream(
    source,
    index,
    destination,
    *,
    expected_index_sha256,
    names=None,
    metadata=None,
    length=None,
    max_archive_bytes=None,
    max_index_bytes=MAX_INDEX_BYTES,
    expected_archive_sha256=None,
    source_encryption_key=None,
    plaintext_output=False,
    close_stream=False,
):
    """Convert selected tensors from a pinned native stream into Safetensors.

    File destinations are published atomically. A binary output stays open,
    receives an incomplete frame on verification failure, and returns the
    byte count on success. The input is consumed through its matching footer.
    An encrypted input requires explicit permission to emit plaintext.
    """
    _check_plaintext_output(source_encryption_key, plaintext_output)
    index = Path(index)
    if isinstance(destination, (str, os.PathLike)):
        destination = Path(destination)
        _separate_paths(index, destination)
        _check_output_file(source, destination)
    else:
        _check_forward_output_stream(source, index, destination)
        output = BlockingOutput(destination, "Safetensors")

    with ExitStack() as inputs:
        archive = inputs.enter_context(
            _open_archive_frame(
                source,
                index,
                expected_index_sha256=expected_index_sha256,
                max_archive_bytes=max_archive_bytes,
                length=length,
                max_index_bytes=max_index_bytes,
                expected_archive_sha256=expected_archive_sha256,
                close_stream=close_stream,
                source_encryption_key=source_encryption_key,
            )
        )
        chosen, output_metadata = _export_selection(archive, names, metadata)
        selected = set(chosen)
        ordered = tuple(name for name in archive if name in selected)
        header = _output_header(archive, ordered, output_metadata)

        def complete():
            if isinstance(destination, Path):
                _separate_paths(index, destination)
                _check_output_file(source, destination)
            inputs.close()

        if isinstance(destination, Path):
            with _AtomicFile(destination) as staged:
                _write_forward_safetensors(
                    staged.file, archive, selected, header, complete
                )
                staged.commit()
            return destination

        _write_forward_safetensors(output, archive, selected, header, complete)
        output.flush()
        return (
            _HEADER_BYTES.size
            + len(header)
            + sum(archive.info(name).nbytes for name in ordered)
        )
