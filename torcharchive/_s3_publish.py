"""Verified conditional publication of complete archives to S3."""

import hashlib
import os
import stat
import tempfile
from base64 import b64encode
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from ._ranges import (
    DEFAULT_RANGE_TIMEOUT,
    MAX_RANGE_BYTES,
    check_timeout,
    strong_etag,
)
from ._s3 import S3RangeFile, _object_parameters, _open_s3_client
from .archive import ArchiveReader, _positive_integer
from .format import ArchiveError, IntegrityError

DEFAULT_MULTIPART_THRESHOLD = 32 << 20
DEFAULT_PART_SIZE = 8 << 20
_MIN_PART_SIZE = 5 << 20
_MAX_PART_SIZE = 5 << 30
_MAX_PARTS = 10_000
_MAX_SINGLE_SIZE = 5_000_000_000
_COMMIT = {"put_object", "complete_multipart_upload"}


@dataclass(frozen=True, slots=True)
class S3Publication:
    """Verified object identity and SHA-256 of the original archive bytes."""

    size: int
    sha256: str
    etag: str
    version_id: str | None
    parts: int


class S3PublicationCancelled(ArchiveError):
    """Publication stopped before its final conditional request."""


class S3PublicationConflict(ArchiveError):
    """An S3 object failed a required identity or write condition."""


class _S3PublicationUnconfirmed(ArchiveError):
    """The endpoint may have committed despite a failed response."""


def _cancel_if_requested(cancel):
    if cancel is not None and cancel.is_set():
        raise S3PublicationCancelled("S3 archive publication was cancelled")


class _FileSlice:
    """A seekable SDK request body over a bounded segment of the staged file."""

    def __init__(self, file, offset, length):
        self._file = file
        self._offset = offset
        self._length = length
        self._position = 0

    def tell(self):
        return self._position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self._position
        elif whence == os.SEEK_END:
            offset += self._length
        elif whence != os.SEEK_SET:
            raise ValueError("Invalid S3 request body seek origin")
        if not 0 <= offset <= self._length:
            raise ValueError(
                "S3 request body seek is outside its declared range"
            )
        self._position = offset
        return offset

    def read(self, size=-1):
        remaining = self._length - self._position
        width = min(remaining, MAX_RANGE_BYTES)
        if size is not None and size >= 0:
            width = min(width, size)
        self._file.seek(self._offset + self._position)
        data = self._file.read(width)
        if len(data) != width:
            raise ArchiveError(
                "Staged S3 archive ended before its declared length"
            )
        self._position += width
        return data


def _revision(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _open_source(source):
    path = Path(source)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    elif not stat.S_ISREG(path.stat().st_mode):
        raise ArchiveError("S3 publication requires a regular archive file")
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ArchiveError("S3 publication requires a regular archive file")
        return os.fdopen(descriptor, "rb"), metadata
    except BaseException:
        with suppress(OSError):
            os.close(descriptor)
        raise


def _stage_file(file, metadata, staged, cancel):
    digest = hashlib.sha256()
    size = metadata.st_size
    if not 0 < size <= _MAX_PART_SIZE * _MAX_PARTS:
        raise ArchiveError("S3 archive source is outside object size limits")
    remaining = size
    while remaining:
        _cancel_if_requested(cancel)
        width = min(remaining, MAX_RANGE_BYTES)
        data = file.read(width)
        if len(data) != width:
            raise IntegrityError("Local archive changed while staging for S3")
        if staged.write(data) != width:
            raise OSError("Short write while staging S3 archive")
        digest.update(data)
        remaining -= width
    if _revision(os.fstat(file.fileno())) != _revision(metadata):
        raise IntegrityError("Local archive changed while staging for S3")
    _cancel_if_requested(cancel)
    staged.flush()
    return size, digest


def _verify_staged_archive(staged, encryption_key, cancel, check_index=None):
    staged.seek(0)
    with os.fdopen(os.dup(staged.fileno()), "rb") as view:
        with ArchiveReader._from_stream(view, encryption_key) as archive:
            if check_index is not None:
                check_index(archive)
            for name in archive:
                for _ in archive.iter_bytes(name):
                    _cancel_if_requested(cancel)


def _stage_archive(source, staged, encryption_key, cancel):
    file, metadata = _open_source(source)
    with file:
        size, digest = _stage_file(file, metadata, staged, cancel)
    _verify_staged_archive(staged, encryption_key, cancel)
    return size, digest


def _require_sdk_support(client, condition, multipart):
    service = client.meta.service_model
    operation = "CompleteMultipartUpload" if multipart else "PutObject"
    commit = service.operation_model(operation).input_shape.members
    if condition not in commit:
        raise ArchiveError(
            "S3 publication requires a boto3 version supporting conditional writes"
        )
    if multipart:
        create = service.operation_model(
            "CreateMultipartUpload"
        ).input_shape.members
        upload = service.operation_model("UploadPart").input_shape.members
        parts = commit["MultipartUpload"].members["Parts"].member.members
        if (
            "ChecksumAlgorithm" not in create
            or "ChecksumSHA256" not in upload
            or "ChecksumSHA256" not in parts
        ):
            raise ArchiveError(
                "S3 multipart publication requires boto3 part checksums"
            )
    elif "ChecksumSHA256" not in commit:
        raise ArchiveError("S3 publication requires boto3 SHA-256 checksums")


class _Publisher:
    def __init__(self, client, parameters, sdk_error, client_error):
        self.client = client
        self.parameters = parameters
        self.sdk_error = sdk_error
        self.client_error = client_error

    def request(
        self, operation, expected_status=200, *, missing_ok=False, **options
    ):
        try:
            response = getattr(self.client, operation)(
                **self.parameters, **options
            )
        except self.client_error as error:
            metadata = error.response.get("ResponseMetadata", {})
            status = metadata.get("HTTPStatusCode")
            code = error.response.get("Error", {}).get("Code")
            if missing_ok and operation == "head_object" and status == 404:
                return None
            if operation == "abort_multipart_upload" and code == "NoSuchUpload":
                return {}
            if operation in _COMMIT and metadata.get("RetryAttempts", 0):
                raise _S3PublicationUnconfirmed(
                    "S3 could not confirm the publication outcome after an SDK retry"
                ) from None
            if operation in _COMMIT and (
                status in (409, 412)
                or code in ("PreconditionFailed", "ConditionalRequestConflict")
            ):
                raise S3PublicationConflict(
                    "S3 archive destination condition failed"
                ) from None
            if operation in _COMMIT and type(status) is int and status >= 500:
                raise _S3PublicationUnconfirmed(
                    "S3 could not confirm the publication outcome"
                ) from None
            detail = (
                f"HTTP {status}"
                if type(status) is int
                else type(error).__name__
            )
            raise ArchiveError(f"S3 {operation} failed ({detail})") from None
        except self.sdk_error as error:
            if operation in _COMMIT:
                raise _S3PublicationUnconfirmed(
                    "S3 could not confirm the publication outcome"
                ) from None
            raise ArchiveError(
                f"S3 {operation} failed ({type(error).__name__})"
            ) from None
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status != expected_status:
            raise ArchiveError(
                f"S3 {operation} requires HTTP {expected_status}"
            )
        return response

    def multipart(self, staged, size, part_size, condition, cancel):
        @contextmanager
        def prepare(offset, length):
            body = _FileSlice(staged, offset, length)
            digest = hashlib.sha256()
            while data := body.read(MAX_RANGE_BYTES):
                _cancel_if_requested(cancel)
                digest.update(data)
            body.seek(0)
            yield body, b64encode(digest.digest()).decode("ascii")

        return self.multipart_parts(size, part_size, condition, cancel, prepare)

    def multipart_parts(
        self, size, part_size, condition, cancel, prepare, *, before_commit=None
    ):
        started = self.request(
            "create_multipart_upload",
            ChecksumAlgorithm="SHA256",
            ContentType="application/octet-stream",
        )
        upload_id = started.get("UploadId")
        if not isinstance(upload_id, str) or not upload_id:
            raise ArchiveError(
                "S3 did not report an ID for the initiated multipart upload"
            )
        parts = []
        try:
            for number, offset in enumerate(range(0, size, part_size), start=1):
                _cancel_if_requested(cancel)
                length = min(part_size, size - offset)
                with prepare(offset, length) as (body, checksum):
                    part = self.request(
                        "upload_part",
                        UploadId=upload_id,
                        PartNumber=number,
                        Body=body,
                        ContentLength=length,
                        ChecksumSHA256=checksum,
                    )
                if part.get("ChecksumSHA256") != checksum:
                    raise IntegrityError(
                        f"S3 multipart part {number} SHA-256 did not verify"
                    )
                parts.append(
                    {
                        "ETag": strong_etag(part.get("ETag"), "S3 upload part"),
                        "PartNumber": number,
                        "ChecksumSHA256": checksum,
                    }
                )
            if before_commit is not None:
                before_commit()
            _cancel_if_requested(cancel)
            response = self.request(
                "complete_multipart_upload",
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                **condition,
            )
        except BaseException as error:
            try:
                self.request("abort_multipart_upload", 204, UploadId=upload_id)
            except ArchiveError as cleanup_error:
                raise ArchiveError(
                    f"S3 publication failed and cleanup for multipart upload {upload_id!r} failed: {cleanup_error}"
                ) from error
            raise
        return response, len(parts)


def _verify_object(
    destination,
    response,
    size,
    digest,
    parts,
    timeout,
    client,
    cancel=None,
    *,
    require_version_id=False,
):
    etag = strong_etag(response.get("ETag"), "S3 publication")
    version = response.get("VersionId")
    if require_version_id and version in (None, "null"):
        raise IntegrityError(
            "S3 publication requires a non-null object version ID"
        )
    if version is not None and (
        not isinstance(version, str)
        or not version
        or any(ord(char) < 32 for char in version)
    ):
        raise ArchiveError("S3 publication returned an invalid version ID")
    uri = (
        destination
        if version is None
        else f"{destination}?versionId={quote(version, safe='')}"
    )
    remote_digest = hashlib.sha256()
    with closing(S3RangeFile(uri, timeout=timeout, client=client)) as remote:
        if remote._etag != etag or remote.seek(0, os.SEEK_END) != size:
            raise IntegrityError(
                "acknowledged S3 object identity or length changed"
            )
        remote.seek(0)
        while data := remote.read(MAX_RANGE_BYTES):
            _cancel_if_requested(cancel)
            remote_digest.update(data)
    expected = digest if isinstance(digest, bytes) else digest.digest()
    if remote_digest.digest() != expected:
        raise IntegrityError(
            "published archive SHA-256 differs from the local archive"
        )
    return S3Publication(size, expected.hex(), etag, version, parts)


def _readback(
    destination,
    response,
    size,
    digest,
    parts,
    timeout,
    client,
    *,
    require_version_id=False,
):
    try:
        return _verify_object(
            destination,
            response,
            size,
            digest,
            parts,
            timeout,
            client,
            require_version_id=require_version_id,
        )
    except (ArchiveError, OSError, KeyboardInterrupt) as error:
        detail = (
            str(error)
            if isinstance(error, ArchiveError)
            else type(error).__name__
        )
        raise IntegrityError(
            f"S3 accepted the publication, but readback did not verify ({detail})"
        ) from error


def _publication_options(
    destination, if_match, multipart_threshold, part_size, timeout, cancel
):
    parameters = _object_parameters(destination)
    if "VersionId" in parameters:
        raise ValueError(
            "S3 publication destinations cannot specify a version ID"
        )
    check_timeout(timeout, "S3")
    condition = (
        {"IfNoneMatch": "*"}
        if if_match is None
        else {"IfMatch": strong_etag(if_match, "S3 replacement")}
    )
    threshold = _positive_integer(multipart_threshold, "Multipart threshold")
    part_size = _positive_integer(part_size, "Multipart part size")
    if threshold > _MAX_SINGLE_SIZE:
        raise ValueError("Multipart threshold exceeds the S3 single-put limit")
    if not _MIN_PART_SIZE <= part_size <= _MAX_PART_SIZE:
        raise ValueError(
            "S3 multipart part size must be between 5 MiB and 5 GiB"
        )
    if cancel is not None and not callable(getattr(cancel, "is_set", None)):
        raise TypeError(
            "S3 cancellation requires an event with an is_set method"
        )
    return parameters, condition, threshold, part_size


def _publish_verified(
    staged,
    size,
    digest,
    destination,
    publisher,
    condition,
    threshold,
    part_size,
    timeout,
    cancel,
    *,
    require_version_id=False,
):
    multipart = size > threshold
    _require_sdk_support(publisher.client, next(iter(condition)), multipart)
    _cancel_if_requested(cancel)
    if multipart:
        part_size = max(part_size, (size + _MAX_PARTS - 1) // _MAX_PARTS)
        response, parts = publisher.multipart(
            staged, size, part_size, condition, cancel
        )
    else:
        checksum = b64encode(digest.digest()).decode("ascii")
        response = publisher.request(
            "put_object",
            Body=_FileSlice(staged, 0, size),
            ContentLength=size,
            ContentType="application/octet-stream",
            ChecksumSHA256=checksum,
            **condition,
        )
        if response.get("ChecksumSHA256", checksum) != checksum:
            raise IntegrityError(
                "S3 accepted the publication, but its returned SHA-256 did not verify"
            )
        parts = 1
    return _readback(
        destination,
        response,
        size,
        digest,
        parts,
        timeout,
        publisher.client,
        require_version_id=require_version_id,
    )


def publish_s3_archive(
    source,
    destination,
    *,
    if_match=None,
    multipart_threshold=DEFAULT_MULTIPART_THRESHOLD,
    part_size=DEFAULT_PART_SIZE,
    s3_client=None,
    timeout=DEFAULT_RANGE_TIMEOUT,
    encryption_key=None,
    cancel=None,
):
    """Verify and conditionally publish an archive, then verify its exact S3 bytes."""
    parameters, condition, threshold, part_size = _publication_options(
        destination, if_match, multipart_threshold, part_size, timeout, cancel
    )

    _cancel_if_requested(cancel)
    with tempfile.TemporaryFile(mode="w+b", prefix="torcharchive-s3-") as staged:
        size, digest = _stage_archive(source, staged, encryption_key, cancel)
        _cancel_if_requested(cancel)
        client, sdk_error, client_error = _open_s3_client(
            timeout, s3_client, attempts=1, write=True
        )
        with closing(client) if s3_client is None else nullcontext(client):
            publisher = _Publisher(client, parameters, sdk_error, client_error)
            return _publish_verified(
                staged,
                size,
                digest,
                destination,
                publisher,
                condition,
                threshold,
                part_size,
                timeout,
                cancel,
            )
