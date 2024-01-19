"""Shared validation and bounded reads for seekable remote archives."""

import operator
import os
import re
from contextlib import contextmanager
from threading import TIMEOUT_MAX

from .format import MAX_OFFSET, ArchiveError

DEFAULT_RANGE_TIMEOUT = 30.0
MAX_RANGE_BYTES = 1 << 20
_CONTENT_RANGE = re.compile(
    r"bytes ([0-9]{1,19})-([0-9]{1,19})/([0-9]{1,19})", re.IGNORECASE | re.ASCII
)
_STRONG_ETAG = re.compile(r'"[\x21\x23-\x7e\x80-\xff]*"')


class _TransientRangeError(ArchiveError):
    """A remote range was interrupted before its bytes could be checked."""


def _check_range_retries(value):
    if type(value) is not int or value < 0:
        raise ValueError("Range retries must be a nonnegative integer")
    return value


def _retry_range(read, retries, *, before_attempt=None):
    for attempt in range(retries + 1):
        if before_attempt is not None:
            before_attempt()
        try:
            return read()
        except _TransientRangeError:
            if attempt == retries:
                raise


def check_timeout(timeout, source):
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout <= TIMEOUT_MAX
    ):
        raise ValueError(
            f"{source} timeout must be a positive finite number of seconds within socket limits"
        )


def content_range(value, start, end, source):
    bounds = _CONTENT_RANGE.fullmatch(value) if isinstance(value, str) else None
    if bounds is None:
        raise ArchiveError(
            f"{source} range response requires a complete Content-Range"
        )
    first, last, total = map(int, bounds.groups())
    if (first, last) != (start, end) or not end < total <= MAX_OFFSET:
        raise ArchiveError(
            f"{source} Content-Range does not match the requested byte range"
        )
    return total


def strong_etag(value, source):
    if not isinstance(value, str) or _STRONG_ETAG.fullmatch(value) is None:
        raise ArchiveError(f"{source} requires a strong ETag")
    return value


class RangeFile:
    """A seek cursor over an immutable-length remote object."""

    def __init__(self, size, *, max_retries=0):
        self._size = size
        self._max_retries = max_retries
        self._position = 0
        self._window = None
        self.closed = False

    def _check_open(self):
        if self.closed:
            raise ValueError("Remote archive source is closed")

    def tell(self):
        self._check_open()
        return self._position

    def seek(self, offset, whence=os.SEEK_SET):
        self._check_open()
        offset = operator.index(offset)
        if whence == os.SEEK_CUR:
            offset += self._position
        elif whence == os.SEEK_END:
            offset += self._size
        elif whence != os.SEEK_SET:
            raise ValueError("Invalid remote archive seek origin")
        if not 0 <= offset <= MAX_OFFSET:
            raise ValueError(
                "Remote archive seek is outside the supported offset range"
            )
        self._position = offset
        return offset

    def read(self, size):
        self._check_open()
        size = operator.index(size)
        if size < 0:
            raise ValueError("Remote archive reads require a bounded length")
        start = self._position
        stop = min(start + size, self._size)
        if stop <= start:
            return b""
        if self._window is not None:
            offset, buffered = self._window
            if offset <= start and stop <= offset + len(buffered):
                self._position = stop
                return buffered[start - offset : stop - offset]
        data = b"".join(
            self._fetch_range(offset, min(offset + MAX_RANGE_BYTES, stop) - 1)
            for offset in range(start, stop, MAX_RANGE_BYTES)
        )
        self._position = stop
        return data

    @contextmanager
    def read_window(self, start, stop):
        """Hold one checked request for adjacent reads inside a batch."""
        self._check_open()
        if (
            not 0 <= start < stop <= self._size
            or stop - start > MAX_RANGE_BYTES
        ):
            raise ValueError("Remote read window is outside the bounded range")
        previous = self._window
        self._window = (start, self._fetch_range(start, stop - 1))
        try:
            yield
        finally:
            self._window = previous

    def _read_range(self, start, end):
        raise NotImplementedError

    def _fetch_range(self, start, end):
        if not self._max_retries:
            return self._read_range(start, end)
        return _retry_range(
            lambda: self._read_range(start, end), self._max_retries
        )

    def close(self):
        self._window = None
        self.closed = True
