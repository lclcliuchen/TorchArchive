"""Bind a forward-only archive read to a verified native index trailer."""

import hashlib
import os
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from ._stream_region import BlockingInput, StreamRegion
from .archive import (
    CHUNK_BYTES,
    ArchiveReader,
    ArchiveWriter,
    _archive_read_limits,
    _AtomicFile,
    _binary_file_stat,
    _check_output_file,
    _checked_tensor_chunks,
    _decode_tensor_chunks,
    _hex_digest,
    _index_digest,
    _separate_paths,
    _write,
)
from .format import (
    FOOTER,
    HEADER,
    MAGIC,
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    _decode_index_footer,
    _integer,
    _read_index_trailer,
    check_name,
    decode_index,
)
from .shards import _regular_file, _revision


def _check_index_source(file, path, initial):
    expected = _revision(initial)
    try:
        current = _revision(path.stat())
    except FileNotFoundError:
        raise IntegrityError("Archive index input was removed") from None
    if expected != current or expected != _revision(os.fstat(file.fileno())):
        raise IntegrityError("Archive index input changed during verification")


def _publish_index_snapshot(destination, trailer, check_source):
    index, footer, offset, digest = trailer
    decode_index(index, offset)
    check_source()
    with _AtomicFile(destination) as output:
        _write(output.file, index)
        _write(output.file, footer)
        check_source()
        output.commit()
    return digest.hex()


def export_archive_index(
    source,
    destination,
    *,
    max_index_bytes=MAX_INDEX_BYTES,
    expected_index_sha256=None,
):
    """Copy the exact trailer of a plaintext path or open native archive reader."""
    _, limit = _archive_read_limits(1, max_index_bytes)
    trusted = _index_digest(expected_index_sha256)
    destination = Path(destination)
    if isinstance(source, ArchiveReader):
        with source._lock:
            file = source._file
            if file.closed:
                raise ValueError("Archive reader is closed")
            if source._encrypted:
                raise ArchiveError(
                    "Index trailer export requires a plaintext native archive"
                )
            pin = _index_digest(source.index_sha256)
            if trusted is not None and pin != trusted:
                raise IntegrityError(
                    "Archive index does not match its trusted SHA-256"
                )
            local = file.source if isinstance(file, StreamRegion) else file
            initial = _binary_file_stat(local)

            def check_source():
                if initial is not None and _revision(
                    _binary_file_stat(local)
                ) != _revision(initial):
                    raise IntegrityError(
                        "Archive index input changed during verification"
                    )
                _check_output_file(local, destination)

            check_source()
            position = file.tell()
            try:
                trailer = _read_index_trailer(
                    file, max_index_bytes=limit, expected_digest=pin
                )
            finally:
                file.seek(position)
            return _publish_index_snapshot(destination, trailer, check_source)

    source = Path(source)
    _separate_paths(source, destination)
    file, initial = _regular_file(
        source.resolve(strict=True), label="Archive indexes"
    )

    def check_source():
        _check_index_source(file, source, initial)
        _separate_paths(source, destination)

    with file:
        trailer = _read_index_trailer(
            file, max_index_bytes=limit, expected_digest=trusted
        )
        return _publish_index_snapshot(destination, trailer, check_source)


def _read_index_snapshot(file, limit, expected):
    size = file.seek(0, os.SEEK_END)
    if not FOOTER.size < size <= FOOTER.size + limit:
        raise ArchiveError(
            "Native archive index snapshot exceeds its size bounds"
        )
    file.seek(size - FOOTER.size)
    footer = file.read(FOOTER.size)
    offset, length, digest = _decode_index_footer(footer)
    if length != size - FOOTER.size or offset + size > MAX_OFFSET:
        raise ArchiveError("Native archive index snapshot has invalid framing")
    if digest != expected:
        raise IntegrityError("Archive index does not match its trusted SHA-256")
    file.seek(0)
    index = file.read(length)
    if len(index) != length or hashlib.sha256(index).digest() != digest:
        raise IntegrityError(
            "Archive index snapshot SHA-256 verification failed"
        )
    return index, footer, offset


def _select_index_entries(entries, names):
    selected = {}
    if isinstance(names, str):
        names = (names,)
    for name in entries if names is None else names:
        check_name(name)
        if name in selected:
            raise ArchiveError(f"Tensor {name!r} was selected more than once")
        selected[name] = entries[name]
    return selected


def _check_forward_output_stream(source, index, destination):
    if source is destination:
        raise ValueError("Input and output must be separate streams")
    source_info = _binary_file_stat(source)
    output_info = _binary_file_stat(destination)
    if (
        source_info is not None
        and output_info is not None
        and os.path.samestat(source_info, output_info)
    ):
        raise ValueError("Input and output must be separate files")
    _check_output_file(destination, index)


class _ArchiveFrame:
    def __init__(self, source, entries, metadata, index, footer, full_digest):
        self._source = source
        self._entries = entries
        self.state_metadata = metadata
        self._index = index
        self._footer = footer
        self._expected_digest = full_digest
        self._physical = hashlib.sha256() if full_digest is not None else None

    def __iter__(self):
        return iter(self._entries)

    def __contains__(self, name):
        return name in self._entries

    def info(self, name):
        return self._entries[name]

    def _read_exact(self, size, field):
        block = self._source.read_block(size, full=True)
        if len(block) != size:
            raise ArchiveError(f"Truncated native archive stream {field}")
        if self._physical is not None:
            self._physical.update(block)
        return block

    def _stored_bytes(self, info):
        field = f"tensor {info.name!r}"
        for start in range(0, info.stored_nbytes, CHUNK_BYTES):
            size = min(info.stored_nbytes - start, CHUNK_BYTES)
            yield self._read_exact(size, field)

    def visit_tensors(self, selected, visit):
        def visit_decoded(info, stored):
            with closing(
                _decode_tensor_chunks(info, stored, CHUNK_BYTES)
            ) as decoded:
                visit(info, decoded)

        self.visit_stored_tensors(selected, visit_decoded)

    def visit_stored_tensors(self, selected, visit):
        if HEADER.unpack(self._read_exact(HEADER.size, "header")) != (MAGIC, 0):
            raise ArchiveError(
                "Expected a plaintext native archive with supported flags"
            )
        for name, info in self._entries.items():
            with closing(self._stored_bytes(info)) as stored:
                if name in selected:
                    visit(info, stored)
                else:
                    for _ in stored:
                        pass

        with memoryview(self._index) as index:
            for start in range(0, len(index), CHUNK_BYTES):
                with index[start : start + CHUNK_BYTES] as expected:
                    if self._read_exact(len(expected), "index") != expected:
                        raise IntegrityError(
                            "Native archive stream index differs from its snapshot"
                        )
        if self._read_exact(len(self._footer), "footer") != self._footer:
            raise IntegrityError(
                "Native archive stream footer differs from its snapshot"
            )
        if (
            self._physical is not None
            and self._physical.digest() != self._expected_digest
        ):
            raise IntegrityError(
                "Archive stream SHA-256 does not match the expected digest"
            )


@contextmanager
def _open_archive_frame(
    stream,
    index,
    *,
    expected_index_sha256,
    max_archive_bytes,
    max_index_bytes,
    expected_archive_sha256,
    close_stream,
    length=None,
):
    _, limit = _archive_read_limits(1, max_index_bytes)
    expected = _index_digest(expected_index_sha256)
    if expected is None:
        raise ValueError("A trusted archive index SHA-256 is required")
    full_digest = _hex_digest(expected_archive_sha256, "archive stream")
    if max_archive_bytes is not None:
        max_archive_bytes = _integer(
            max_archive_bytes, "Archive stream byte limit"
        )
    if length is not None:
        length = _integer(length, "Archive stream length")
    if not isinstance(close_stream, bool):
        raise TypeError("close_stream must be a boolean")
    if close_stream and not callable(getattr(stream, "close", None)):
        raise TypeError("An owned archive stream must support close")
    source = BlockingInput(stream, CHUNK_BYTES, "Archive")
    with ExitStack() as resources:
        if close_stream:
            resources.callback(stream.close)
        snapshot, initial = _regular_file(
            index.resolve(strict=True), label="Archive indexes"
        )
        resources.enter_context(snapshot)
        payload_index, footer, offset = _read_index_snapshot(
            snapshot, limit, expected
        )
        frame_size = offset + len(payload_index) + len(footer)
        if length is not None and frame_size != length:
            raise ArchiveError(
                "Native archive frame does not match the expected length"
            )
        if max_archive_bytes is not None and frame_size > max_archive_bytes:
            raise ArchiveError("Native archive frame exceeds its byte limit")
        entries, metadata = decode_index(payload_index, offset)
        yield _ArchiveFrame(
            source, entries, metadata, payload_index, footer, full_digest
        )
        _check_index_source(snapshot, index, initial)


def repack_archive_stream(
    stream,
    index,
    destination,
    *,
    expected_index_sha256,
    names=None,
    compression="raw",
    encryption_key=None,
    length=None,
    max_archive_bytes=None,
    max_index_bytes=MAX_INDEX_BYTES,
    expected_archive_sha256=None,
    close_stream=False,
):
    """Repack selected tensors from one plaintext native frame without an input spool.

    Output follows source wire order. The input trailer and optional physical
    digest are checked before the new frame completes. A blocking binary
    destination stays open and can contain partial bytes after a failed input.
    With compression="preserve", reuse selected tensors' verified stored bytes.
    """
    index = Path(index)
    if isinstance(destination, (str, os.PathLike)):
        destination = Path(destination)
        _separate_paths(index, destination)
        _check_output_file(stream, destination)
        write_archive = ArchiveWriter
    else:
        _check_forward_output_stream(stream, index, destination)
        write_archive = ArchiveWriter.to_stream
    preserve = compression == "preserve"
    with ExitStack() as inputs:
        archive = inputs.enter_context(
            _open_archive_frame(
                stream,
                index,
                expected_index_sha256=expected_index_sha256,
                max_archive_bytes=max_archive_bytes,
                length=length,
                max_index_bytes=max_index_bytes,
                expected_archive_sha256=expected_archive_sha256,
                close_stream=close_stream,
            )
        )
        selected = _select_index_entries(archive._entries, names)
        with write_archive(
            destination,
            compression="raw" if preserve else compression,
            state_metadata=archive.state_metadata,
            encryption_key=encryption_key,
        ) as writer:

            def copy(info, decoded):
                writer.add_bytes(
                    info.name,
                    info.dtype,
                    info.shape,
                    decoded,
                    expected_sha256=info.sha256,
                )

            if preserve:
                archive.visit_stored_tensors(
                    selected, writer._copy_stored_encoding
                )
            else:
                archive.visit_tensors(selected, copy)
            if isinstance(destination, Path):
                _separate_paths(index, destination)
                _check_output_file(stream, destination)
            inputs.close()
    return destination


def verify_archive_stream(
    stream,
    index,
    *,
    expected_index_sha256,
    names=None,
    length=None,
    max_archive_bytes=None,
    max_index_bytes=MAX_INDEX_BYTES,
    expected_archive_sha256=None,
    close_stream=False,
):
    """Verify selected payloads and the native stream trailer without a spool."""

    def verify_tensor(info, decoded):
        for _ in _checked_tensor_chunks(info, decoded):
            pass

    with _open_archive_frame(
        stream,
        Path(index),
        expected_index_sha256=expected_index_sha256,
        max_archive_bytes=max_archive_bytes,
        length=length,
        max_index_bytes=max_index_bytes,
        expected_archive_sha256=expected_archive_sha256,
        close_stream=close_stream,
    ) as archive:
        selected = _select_index_entries(archive._entries, names)
        archive.visit_tensors(selected, verify_tensor)
    return len(selected)
