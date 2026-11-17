"""Bounded archive cursors and writers over caller-provided binary streams."""

import io
import os

from ._prefetch import LocalSnapshot
from ._ranges import RangeFile
from .format import ArchiveError, _integer


def _stream_extent(source):
    initial = source.tell()
    try:
        source.seek(0, os.SEEK_END)
        return initial, source.tell()
    finally:
        source.seek(initial)


class BlockingInput:
    """Read bounded binary blocks, reusing a buffer when readinto is available."""

    def __init__(self, stream, block_bytes, label):
        self._read = getattr(stream, "read", None)
        self._readinto = getattr(stream, "readinto", None)
        if isinstance(stream, io.TextIOBase) or not (
            callable(self._read) or callable(self._readinto)
        ):
            raise TypeError(f"{label} input must be a blocking binary stream")
        self._block_bytes = block_bytes
        self._buffer = None
        self._label = label

    def _fill(self, target, full):
        total = 0
        while total < len(target):
            with target[total:] as block:
                try:
                    count = self._readinto(block)
                except (io.UnsupportedOperation, NotImplementedError):
                    if total:
                        raise
                    return None
                if type(count) is not int or not 0 <= count <= len(block):
                    raise ArchiveError(
                        f"{self._label} stream returned an invalid read count"
                    )
            total += count
            if not full or not count:
                break
        return total

    def _read_bytes(self, size):
        if not callable(self._read):
            raise TypeError(
                f"{self._label} input must support read or readinto"
            )
        data = self._read(size)
        if not isinstance(data, bytes):
            raise TypeError(f"{self._label} stream reads must return bytes")
        if len(data) > size:
            raise ArchiveError(
                f"{self._label} stream returned more bytes than requested"
            )
        return data

    def read_block(self, size, *, full=False):
        if callable(self._readinto):
            if self._buffer is None:
                self._buffer = bytearray(self._block_bytes)
            with memoryview(self._buffer)[:size] as target:
                count = self._fill(target, full)
                if count is not None:
                    return target[:count]
            self._readinto = None
            self._buffer = None
        data = self._read_bytes(size)
        if not full or not data or len(data) == size:
            return data
        complete = bytearray(data)
        while len(complete) < size:
            block = self._read_bytes(size - len(complete))
            if not block:
                break
            complete.extend(block)
        return complete


class BlockingOutput:
    """Write an entire byte buffer to a blocking output that may write short."""

    def __init__(self, stream, label):
        if isinstance(stream, io.TextIOBase) or not callable(
            getattr(stream, "write", None)
        ):
            raise TypeError(f"{label} output must be a blocking binary stream")
        self.stream = stream
        self._label = label

    def write(self, data):
        with memoryview(data).cast("B") as view:
            size = len(view)
            written = 0
            while written < size:
                with view[written:] as pending:
                    count = self.stream.write(pending)
                if type(count) is not int or not 0 < count <= size - written:
                    raise OSError(
                        f"{self._label} stream returned an invalid write count"
                    )
                written += count
        return size

    def flush(self):
        flush = getattr(self.stream, "flush", None)
        if callable(flush):
            flush()


class ForwardArchive(BlockingOutput):
    """Count relative offsets on an output that cannot seek or truncate."""

    def __init__(self, stream):
        super().__init__(stream, "Archive")
        self._length = 0
        self.closed = False
        self.committed = False

    @property
    def file(self):
        return self

    def tell(self):
        if self.closed:
            raise ValueError("Archive output is closed")
        return self._length

    def write(self, data):
        if self.closed:
            raise ValueError("Archive output is closed")
        written = super().write(data)
        self._length += written
        return written

    def commit(self):
        self.flush()
        self.committed = True
        self.close()

    def close(self):
        self.closed = True


class StreamRegion(RangeFile):
    def __init__(self, source, offset, length, *, close_file):
        if not isinstance(close_file, bool):
            raise TypeError("close_file must be a boolean")
        offset = _integer(offset, "Archive stream offset")
        if length is not None:
            length = _integer(length, "Archive stream length")
        if isinstance(source, io.TextIOBase) or not all(
            callable(getattr(source, operation, None))
            for operation in ("read", "seek", "tell")
        ):
            raise TypeError("Archive file must be a seekable binary stream")
        if close_file and not callable(getattr(source, "close", None)):
            raise TypeError("An owned archive stream must support close")
        seekable = getattr(source, "seekable", None)
        if seekable is not None and not seekable():
            raise ValueError("Archive file must be seekable")
        initial, end = _stream_extent(source)
        available = end - offset
        if available < 0 or (length is not None and length > available):
            raise ArchiveError("Archive stream region exceeds the input file")
        size = _integer(
            available if length is None else length, "Archive stream length"
        )
        super().__init__(size)
        self.source = source
        self._offset = offset
        self._initial = initial
        self._close_file = close_file

    def snapshot(self):
        source = self.source
        if type(source) in (io.BufferedReader, io.BufferedRandom):
            source = source.raw
        if type(source) is not io.FileIO:
            raise ArchiveError(
                "Archive region prefetch requires a regular file descriptor"
            )
        return LocalSnapshot(source, offset=self._offset, length=self._size)

    def _read_range(self, start, end):
        size = end - start + 1
        self.source.seek(self._offset + start)
        data = self._read_part(size)
        if len(data) == size:
            return data
        complete = bytearray(data)
        while len(complete) < size:
            complete.extend(self._read_part(size - len(complete)))
        return bytes(complete)

    def _read_part(self, size):
        data = self.source.read(size)
        if not isinstance(data, bytes):
            raise TypeError("Archive stream reads must return bytes")
        if not data:
            raise ArchiveError("Truncated archive stream region")
        if len(data) > size:
            raise ArchiveError(
                "Archive stream returned more bytes than requested"
            )
        return data

    def readinto(self, buffer):
        self._check_open()
        with memoryview(buffer).cast("B") as target:
            size = min(len(target), max(0, self._size - self._position))
            if not size:
                return 0
            with target[:size] as output:
                readinto = getattr(self.source, "readinto", None)
                if self._window is None and callable(readinto):
                    self.source.seek(self._offset + self._position)
                    try:
                        received = readinto(output)
                    except (io.UnsupportedOperation, NotImplementedError):
                        pass
                    else:
                        if received is not None:
                            if (
                                type(received) is not int
                                or not 0 <= received <= size
                            ):
                                raise ArchiveError(
                                    "Invalid archive stream readinto count"
                                )
                            self._position += received
                        return received
                output[:] = self.read(size)
                return size

    def close(self):
        if not self.closed:
            super().close()
            if self._close_file:
                self.source.close()
            elif not getattr(self.source, "closed", False):
                self.source.seek(self._initial)


class AppendedArchive:
    """Write relative archive offsets and discard an incomplete appended suffix."""

    def __init__(self, source):
        if isinstance(source, io.TextIOBase) or not all(
            callable(getattr(source, operation, None))
            for operation in ("write", "flush", "tell", "seek", "truncate")
        ):
            raise TypeError(
                "Archive output must be a seekable binary file that supports truncation"
            )
        start, end = _stream_extent(source)
        if start != end:
            raise ValueError(
                "Archive output must be positioned at the end of the file"
            )
        self._source = source
        self._start = _integer(start, "Archive output offset")
        self._length = 0
        self.closed = False
        self.committed = False

    @property
    def file(self):
        return self

    def tell(self):
        if self.closed:
            raise ValueError("Archive output is closed")
        return self._length

    def write(self, data):
        if self.closed:
            raise ValueError("Archive output is closed")
        if self._source.tell() != self._start + self._length:
            raise ArchiveError("Archive output cursor changed during writing")
        written = self._source.write(data)
        if type(written) is not int or not 0 <= written <= len(data):
            raise OSError("Invalid archive output write count")
        self._length += written
        return written

    def commit(self):
        if self._source.tell() != self._start + self._length:
            raise ArchiveError("Archive output cursor changed during writing")
        self._source.flush()
        self.committed = True
        self.closed = True

    def close(self):
        if not self.closed:
            self.closed = True
            if not getattr(self._source, "closed", False):
                self._source.truncate(self._start)
                self._source.seek(self._start)
