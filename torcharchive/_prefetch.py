"""Ordered, bounded prefetch from independent cursors on one snapshot."""

import os
import stat
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from ._ranges import MAX_RANGE_BYTES, RangeFile
from .format import ArchiveError, IntegrityError

MAX_PREFETCH_WORKERS = 8


def _file_revision(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class LocalSnapshot:
    """Borrow an open file descriptor and use positional reads on that inode."""

    def __init__(self, file, *, offset=0, length=None):
        if not hasattr(os, "pread"):
            raise ArchiveError("Local prefetch requires POSIX positional reads")
        self._descriptor = file.fileno()
        info = os.fstat(self._descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ArchiveError("Local prefetch requires a regular archive file")
        if length is None:
            length = info.st_size - offset
        if not 0 <= offset <= offset + length <= info.st_size:
            raise IntegrityError(
                "Archive region exceeds the opened file snapshot"
            )
        self._revision = _file_revision(info)
        self._offset = offset
        self._size = length

    def fork(self):
        return _LocalCursor(self)

    def readinto(self, start, buffer):
        if _file_revision(os.fstat(self._descriptor)) != self._revision:
            raise IntegrityError("Local archive changed since it was opened")
        offset = self._offset + start
        if hasattr(os, "preadv"):
            size = os.preadv(self._descriptor, [buffer], offset)
        else:
            data = os.pread(self._descriptor, len(buffer), offset)
            size = len(data)
            buffer[:size] = data
        if _file_revision(os.fstat(self._descriptor)) != self._revision:
            raise IntegrityError("Local archive changed since it was opened")
        return size

    def range(self, start, end):
        if _file_revision(os.fstat(self._descriptor)) != self._revision:
            raise IntegrityError("Local archive changed since it was opened")
        length = end - start + 1
        data = os.pread(self._descriptor, length, self._offset + start)
        if _file_revision(os.fstat(self._descriptor)) != self._revision:
            raise IntegrityError("Local archive changed since it was opened")
        if len(data) != length:
            raise ArchiveError("Unexpected end of archive tensor payload")
        return data


class _LocalCursor(RangeFile):
    def __init__(self, snapshot):
        super().__init__(snapshot._size)
        self._snapshot = snapshot

    def _read_range(self, start, end):
        return self._snapshot.range(start, end)

    def readinto(self, buffer):
        self._check_open()
        with memoryview(buffer).cast("B") as view:
            width = min(len(view), self._size - self._position)
            if width <= 0:
                return 0
            with view[:width] as block:
                size = self._snapshot.readinto(self._position, block)
        self._position += size
        return size


def coalesce_ranges(ranges):
    """Group adjacent requests without splitting a consumer's read."""
    start = stop = None
    for first, last in ranges:
        if start is not None and (
            first != stop or last - start > MAX_RANGE_BYTES
        ):
            yield start, stop
            start = None
        if start is None:
            start = first
        stop = last
    if start is not None:
        yield start, stop


@contextmanager
def sequential_ranges(ranges, cursor):
    """Read one checked window at a time, on the caller's thread."""
    ranges = iter(ranges)
    position = stop = 0
    with ExitStack() as window:

        def read(offset, length):
            nonlocal position, stop
            if position == stop:
                bounds = next(ranges, None)
                if bounds is None:
                    raise ArchiveError(
                        "Unexpected read after the archive range plan"
                    )
                position, stop = bounds
                window.enter_context(cursor.read_window(position, stop))
            end = offset + length
            if not position == offset < end <= stop:
                raise ArchiveError(
                    "Archive reads no longer match the range plan"
                )
            cursor.seek(offset)
            data = cursor.read(length)
            if len(data) != length:
                raise ArchiveError("Unexpected end of archive tensor payload")
            position = end
            if end == stop:
                window.close()
            return data

        yield read


class RangePrefetch:
    """Keep one logical range per worker and hand bytes back in order."""

    def __init__(self, ranges, fork, workers):
        self._ranges = iter(ranges)
        self._fork = fork
        self._workers = workers
        self._pending = deque()
        self._current = None
        self._worker = threading.local()
        self._resource_lock = threading.Lock()
        self._resources = ExitStack()
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="torcharchive-range"
        )

    def _fetch(self, start, stop):
        stream = getattr(self._worker, "stream", None)
        if stream is None:
            stream = self._fork()
            with self._resource_lock:
                self._resources.callback(stream.close)
            self._worker.stream = stream
        stream.seek(start)
        result = stream.read(stop - start)
        if len(result) != stop - start:
            raise ArchiveError("Unexpected end of archive tensor payload")
        return result

    def _next_window(self):
        while len(self._pending) < self._workers:
            next_range = next(self._ranges, None)
            if next_range is None:
                break
            start, stop = next_range
            if not 0 <= start < stop or stop - start > MAX_RANGE_BYTES:
                raise ValueError("Invalid archive prefetch window")
            self._pending.append(
                (start, stop, self._executor.submit(self._fetch, start, stop))
            )
        if not self._pending:
            raise ArchiveError(
                "Unexpected read after the archive prefetch plan"
            )
        start, stop, future = self._pending.popleft()
        self._current = start, stop, future.result()
        self._position = start

    def read(self, offset, length):
        if self._current is None:
            self._next_window()
        start, stop, data = self._current
        end = offset + length
        if not self._position == offset < end <= stop:
            raise ArchiveError(
                "Archive reads no longer match the prefetch plan"
            )
        self._position = end
        if end == stop:
            self._current = None
        return data[offset - start : end - start]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self._pending.clear()
            self._current = None
            self._resources.close()
