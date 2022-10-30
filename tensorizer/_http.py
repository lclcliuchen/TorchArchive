"""Seekable HTTP byte ranges pinned to a single archive representation."""

import http.client
import operator
import os
import re
from threading import TIMEOUT_MAX
from urllib.parse import urlsplit, urlunsplit

from .format import MAX_OFFSET, ArchiveError, IntegrityError

DEFAULT_HTTP_TIMEOUT = 30.0
MAX_RANGE_BYTES = 1 << 20
_CONTENT_RANGE = re.compile(
    r"bytes ([0-9]{1,19})-([0-9]{1,19})/([0-9]{1,19})", re.IGNORECASE | re.ASCII
)
_STRONG_ETAG = re.compile(r'"[\x21\x23-\x7e\x80-\xff]*"')
_CONTENT_LENGTH = re.compile(r"[0-9]{1,19}")


def _endpoint(url):
    if not isinstance(url, str) or any(not 33 <= ord(char) <= 126 for char in url):
        raise ValueError("Expected a percent-encoded HTTP(S) archive URL")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or "#" in url
    ):
        raise ValueError(
            "Expected an HTTP(S) archive URL without user info or a fragment"
        )
    target = urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
    return parsed, target


def _header(response, name):
    values = response.headers.get_all(name, [])
    if len(values) > 1:
        raise ArchiveError(f"HTTP range response has duplicate {name} headers")
    return values[0].strip(" \t") if values else None


def _content_range(response, start, end):
    bounds = _CONTENT_RANGE.fullmatch(_header(response, "Content-Range") or "")
    if bounds is None:
        raise ArchiveError("HTTP range response requires a complete Content-Range")
    first, last, total = map(int, bounds.groups())
    if (first, last) != (start, end) or not end < total <= MAX_OFFSET:
        raise ArchiveError("HTTP Content-Range does not match the requested byte range")
    return total


def _read_body(response, size):
    content_encoding = _header(response, "Content-Encoding")
    if content_encoding is not None and content_encoding.lower() != "identity":
        raise ArchiveError("HTTP range responses must use identity content encoding")
    length = _header(response, "Content-Length")
    encoding = _header(response, "Transfer-Encoding")
    if encoding is not None and (length is not None or encoding.lower() != "chunked"):
        raise ArchiveError("HTTP range response has unsupported transfer framing")
    if length is not None and (
        _CONTENT_LENGTH.fullmatch(length) is None or int(length) != size
    ):
        raise ArchiveError(
            "HTTP Content-Length does not match the requested byte range"
        )
    payload = response.read(size + 1)
    if len(payload) != size:
        raise ArchiveError(
            "HTTP range body length does not match the requested byte range"
        )
    return payload


class HTTPRangeFile:
    """The bounded seek/read interface used by the archive index and payload reader."""

    def __init__(self, url, *, timeout=DEFAULT_HTTP_TIMEOUT):
        parsed, self._target = _endpoint(url)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= TIMEOUT_MAX
        ):
            raise ValueError(
                "HTTP timeout must be a positive finite number of seconds within socket limits"
            )
        connection = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        self._connection = connection(parsed.hostname, parsed.port, timeout=timeout)
        self._size = None
        self._etag = None
        self._position = 0
        self.closed = False
        self._size, self._etag, _ = self._fetch(0, 0)

    def _fetch(self, start, end):
        headers = {
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
        }
        if self._etag is not None:
            headers["If-Match"] = self._etag
        try:
            self._connection.request("GET", self._target, headers=headers)
            with self._connection.getresponse() as response:
                if response.status == 412 and self._etag is not None:
                    raise IntegrityError("HTTP archive changed since it was opened")
                if response.status != 206:
                    raise ArchiveError(
                        f"HTTP archive endpoint returned status {response.status}; expected 206"
                    )
                total = _content_range(response, start, end)
                etag = _header(response, "ETag")
                if etag is None or _STRONG_ETAG.fullmatch(etag) is None:
                    raise ArchiveError("HTTP range response requires a strong ETag")
                if self._etag is not None and (
                    etag != self._etag or total != self._size
                ):
                    raise IntegrityError("HTTP archive changed since it was opened")
                return total, etag, _read_body(response, end - start + 1)
        except BaseException as error:
            self._connection.close()
            if isinstance(error, (OSError, http.client.HTTPException)):
                raise ArchiveError(
                    f"HTTP range request failed ({type(error).__name__})"
                ) from error
            raise

    def _check_open(self):
        if self.closed:
            raise ValueError("HTTP archive source is closed")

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
            raise ValueError("Invalid HTTP archive seek origin")
        if not 0 <= offset <= MAX_OFFSET:
            raise ValueError("HTTP archive seek is outside the supported offset range")
        self._position = offset
        return offset

    def read(self, size):
        self._check_open()
        size = operator.index(size)
        if size < 0:
            raise ValueError("HTTP archive reads require a bounded length")
        start = self._position
        stop = min(start + size, self._size)
        if stop <= start:
            return b""
        data = b"".join(
            self._fetch(offset, min(offset + MAX_RANGE_BYTES, stop) - 1)[2]
            for offset in range(start, stop, MAX_RANGE_BYTES)
        )
        self._position = stop
        return data

    def close(self):
        self.closed = True
        self._connection.close()
