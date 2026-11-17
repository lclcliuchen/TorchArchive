"""Read S3 archives through the SDK without mixing object representations."""

import re
from contextlib import closing
from urllib.parse import parse_qsl, unquote, urlsplit

from ._ranges import (
    DEFAULT_RANGE_TIMEOUT,
    RangeFile,
    _check_range_retries,
    _retry_range,
    _TransientRangeError,
    check_timeout,
    content_range,
    strong_etag,
)
from .format import MAX_OFFSET, ArchiveError, IntegrityError

_BUCKET = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
_BAD_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")


def _object_parameters(uri):
    if (
        not isinstance(uri, str)
        or any(not 33 <= ord(char) <= 126 for char in uri)
        or "#" in uri
        or _BAD_ESCAPE.search(uri)
    ):
        raise ValueError("Expected a percent-encoded S3 archive URI")
    parsed = urlsplit(uri)
    if parsed.scheme != "s3" or _BUCKET.fullmatch(parsed.netloc) is None:
        raise ValueError("Expected an S3 archive URI with a bucket name")
    try:
        key = unquote(parsed.path[1:], errors="strict")
        # Python 3.10 treats an empty query as a malformed field in strict mode.
        query = (
            parse_qsl(
                parsed.query,
                strict_parsing=True,
                keep_blank_values=True,
                errors="strict",
                max_num_fields=1,
            )
            if parsed.query
            else []
        )
    except ValueError:
        raise ValueError(
            "Invalid encoding or parameters in S3 archive URI"
        ) from None
    if not key or any(ord(char) < 32 for char in key):
        raise ValueError("S3 archive URI requires a valid object key")
    parameters = {"Bucket": parsed.netloc, "Key": key}
    if query:
        [(name, version)] = query
        if (
            name != "versionId"
            or not version
            or any(ord(char) < 32 for char in version)
        ):
            raise ValueError(
                "S3 archive URI only supports a nonempty versionId query"
            )
        parameters["VersionId"] = version
    return parameters


def _open_s3_client(timeout, client, *, attempts=3, write=False):
    check_timeout(timeout, "S3")
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        raise ArchiveError(
            "S3 transport requires the torcharchive[s3] extra"
        ) from None

    if client is None:
        options = dict(
            connect_timeout=timeout,
            read_timeout=timeout,
            retries={"mode": "standard", "total_max_attempts": attempts},
        )
        if write:
            options["signature_version"] = "s3v4"
        try:
            client = boto3.client("s3", config=Config(**options))
        except (BotoCoreError, ClientError) as error:
            raise ArchiveError(
                f"S3 client initialization failed ({type(error).__name__})"
            ) from None
    return client, BotoCoreError, ClientError


def _s3_range_error(error):
    from botocore.exceptions import (
        ConnectionClosedError,
        ConnectTimeoutError,
        EndpointConnectionError,
        IncompleteReadError,
        ReadTimeoutError,
        ResponseStreamingError,
    )

    return (
        _TransientRangeError
        if isinstance(
            error,
            (
                ConnectTimeoutError,
                ConnectionClosedError,
                EndpointConnectionError,
                IncompleteReadError,
                ReadTimeoutError,
                ResponseStreamingError,
                TimeoutError,
            ),
        )
        else ArchiveError
    )


class S3RangeFile(RangeFile):
    """A read-only cursor over conditionally fetched S3 object ranges."""

    def __init__(
        self, uri, *, timeout=DEFAULT_RANGE_TIMEOUT, client=None, max_retries=0
    ):
        max_retries = _check_range_retries(max_retries)
        self._parameters = _object_parameters(uri)
        self._owns_client = client is None
        self._client, self._sdk_error, self._client_error = _open_s3_client(
            timeout, client
        )

        try:
            metadata = _retry_range(
                lambda: self._request("head_object"), max_retries
            )
            self._check_status(metadata, 200)
            self._etag = strong_etag(metadata.get("ETag"), "S3 object metadata")
            size = metadata.get("ContentLength")
            if type(size) is not int or not 0 <= size <= MAX_OFFSET:
                raise ArchiveError("S3 object metadata has an invalid length")
            self._version = self._parameters.get("VersionId") or metadata.get(
                "VersionId"
            )
            self._check_version(metadata)
            if self._version is not None:
                self._parameters["VersionId"] = self._version
        except BaseException:
            if self._owns_client:
                self._client.close()
            raise
        super().__init__(size, max_retries=max_retries)

    def _request(self, operation, **options):
        try:
            return getattr(self._client, operation)(
                **self._parameters, **options
            )
        except self._client_error as error:
            status = error.response.get("ResponseMetadata", {}).get(
                "HTTPStatusCode"
            )
            code = error.response.get("Error", {}).get("Code")
            if operation == "get_object" and (
                status in {404, 412}
                or code in {"NoSuchKey", "NoSuchVersion", "PreconditionFailed"}
            ):
                raise IntegrityError(
                    "S3 archive changed since it was opened"
                ) from None
            detail = f" (HTTP {status})" if type(status) is int else ""
            kind = (
                _TransientRangeError
                if status in (502, 503, 504)
                else ArchiveError
            )
            raise kind(f"S3 {operation} request failed{detail}") from None
        except self._sdk_error as error:
            kind = _s3_range_error(error)
            raise kind(
                f"S3 {operation} request failed ({type(error).__name__})"
            ) from None

    @staticmethod
    def _check_status(response, expected):
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status != expected:
            raise ArchiveError(
                f"S3 archive requires an HTTP {expected} response"
            )

    def _check_version(self, response):
        if (
            self._version is not None
            and response.get("VersionId") != self._version
        ):
            raise IntegrityError(
                "S3 archive response does not match the recorded object version"
            )

    def _read_range(self, start, end):
        response = self._request(
            "get_object", Range=f"bytes={start}-{end}", IfMatch=self._etag
        )
        body = response.get("Body")
        if body is None:
            raise ArchiveError("S3 range response has no body")
        with closing(body):
            self._check_status(response, 206)
            total = content_range(
                response.get("ContentRange"), start, end, "S3"
            )
            if response.get("ETag") != self._etag or total != self._size:
                raise IntegrityError("S3 archive changed since it was opened")
            self._check_version(response)
            encoding = response.get("ContentEncoding")
            if encoding is not None and (
                not isinstance(encoding, str) or encoding.lower() != "identity"
            ):
                raise ArchiveError(
                    "S3 archive range response requires identity encoding"
                )
            size = end - start + 1
            length = response.get("ContentLength")
            if type(length) is not int or length != size:
                raise ArchiveError(
                    "S3 response length does not match the requested byte range"
                )
            try:
                data = body.read(size + 1)
            except (OSError, self._sdk_error) as error:
                kind = _s3_range_error(error)
                raise kind(
                    f"S3 range body could not be read ({type(error).__name__})"
                ) from None
            if len(data) != size:
                kind = (
                    _TransientRangeError if len(data) < size else ArchiveError
                )
                raise kind(
                    "S3 range body length does not match the requested byte range"
                )
            return data

    def fork(self):
        """Reuse the low-level client with an independent cursor and pinned version."""
        self._check_open()
        fork = S3RangeFile.__new__(S3RangeFile)
        RangeFile.__init__(fork, self._size, max_retries=self._max_retries)
        fork._parameters = self._parameters.copy()
        fork._sdk_error = self._sdk_error
        fork._client_error = self._client_error
        fork._owns_client = False
        fork._client = self._client
        fork._etag = self._etag
        fork._version = self._version
        return fork

    def close(self):
        if not self.closed:
            super().close()
            if self._owns_client:
                self._client.close()
