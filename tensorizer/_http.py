"""Seekable HTTP byte ranges pinned to a single archive representation."""

import http.client
import re
from functools import partial
from urllib.parse import urlsplit, urlunsplit

from ._ranges import DEFAULT_RANGE_TIMEOUT as DEFAULT_HTTP_TIMEOUT
from ._ranges import MAX_RANGE_BYTES as MAX_RANGE_BYTES
from ._ranges import (
    RangeFile,
    _check_range_retries,
    _retry_range,
    _TransientRangeError,
    check_timeout,
    content_range,
    strong_etag,
)
from .format import ArchiveError, IntegrityError

_CONTENT_LENGTH = re.compile(r"[0-9]{1,19}")


def _endpoint(url):
    if not isinstance(url, str) or any(
        not 33 <= ord(char) <= 126 for char in url
    ):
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


def _read_body(response, size):
    content_encoding = _header(response, "Content-Encoding")
    if content_encoding is not None and content_encoding.lower() != "identity":
        raise ArchiveError(
            "HTTP range responses must use identity content encoding"
        )
    length = _header(response, "Content-Length")
    encoding = _header(response, "Transfer-Encoding")
    if encoding is not None and (
        length is not None or encoding.lower() != "chunked"
    ):
        raise ArchiveError(
            "HTTP range response has unsupported transfer framing"
        )
    if length is not None and (
        _CONTENT_LENGTH.fullmatch(length) is None or int(length) != size
    ):
        raise ArchiveError(
            "HTTP Content-Length does not match the requested byte range"
        )
    payload = response.read(size + 1)
    if len(payload) != size:
        error = _TransientRangeError if len(payload) < size else ArchiveError
        raise error(
            "HTTP range body length does not match the requested byte range"
        )
    return payload


class HTTPRangeFile(RangeFile):
    """The bounded seek/read interface used by the archive index and payload reader."""

    def __init__(self, url, *, timeout=DEFAULT_HTTP_TIMEOUT, max_retries=0):
        max_retries = _check_range_retries(max_retries)
        parsed, self._target = _endpoint(url)
        check_timeout(timeout, "HTTP")
        connection = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        self._connect = partial(
            connection, parsed.hostname, parsed.port, timeout=timeout
        )
        self._connection = self._connect()
        self._etag = None
        size, self._etag, _ = _retry_range(
            lambda: self._fetch(0, 0), max_retries
        )
        super().__init__(size, max_retries=max_retries)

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
                    raise IntegrityError(
                        "HTTP archive changed since it was opened"
                    )
                if response.status != 206:
                    error = (
                        _TransientRangeError
                        if response.status in (502, 503, 504)
                        else ArchiveError
                    )
                    raise error(
                        f"HTTP archive endpoint returned status {response.status}; expected 206"
                    )
                total = content_range(
                    _header(response, "Content-Range"), start, end, "HTTP"
                )
                etag = strong_etag(
                    _header(response, "ETag"), "HTTP range response"
                )
                if self._etag is not None and (
                    etag != self._etag or total != self._size
                ):
                    raise IntegrityError(
                        "HTTP archive changed since it was opened"
                    )
                return total, etag, _read_body(response, end - start + 1)
        except BaseException as error:
            self._connection.close()
            if isinstance(error, (OSError, http.client.HTTPException)):
                kind = (
                    _TransientRangeError
                    if isinstance(
                        error,
                        (
                            ConnectionError,
                            TimeoutError,
                            http.client.IncompleteRead,
                        ),
                    )
                    else ArchiveError
                )
                raise kind(
                    f"HTTP range request failed ({type(error).__name__})"
                ) from error
            raise

    def _read_range(self, start, end):
        return self._fetch(start, end)[2]

    def fork(self):
        """Open a separate cursor and connection pinned to the original object."""
        self._check_open()
        fork = HTTPRangeFile.__new__(HTTPRangeFile)
        RangeFile.__init__(fork, self._size, max_retries=self._max_retries)
        fork._target = self._target
        fork._etag = self._etag
        fork._connect = self._connect
        fork._connection = self._connect()
        return fork

    def close(self):
        super().close()
        self._connection.close()
