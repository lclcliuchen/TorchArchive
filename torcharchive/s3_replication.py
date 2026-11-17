"""Publish a native replica to a versioned S3 bucket using a trusted catalog."""

import hashlib
import tempfile
from base64 import b64encode
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path

from ._ranges import DEFAULT_RANGE_TIMEOUT
from ._s3 import _open_s3_client
from ._s3_publish import (
    _MAX_PARTS,
    DEFAULT_MULTIPART_THRESHOLD,
    DEFAULT_PART_SIZE,
    S3PublicationConflict,
    _cancel_if_requested,
    _FileSlice,
    _publication_options,
    _publish_verified,
    _Publisher,
    _readback,
    _require_sdk_support,
    _S3PublicationUnconfirmed,
)
from .archive import _write
from .format import ENCRYPTED_MAGIC, MAGIC, ArchiveError, IntegrityError
from .replication import (
    _inspect_archive,
    _open_source,
    _read_catalog,
    _source_location,
    _verified_source_blocks,
)
from .s3_shards import _object_uri, _reuse_object


def _require_versioning(publisher):
    bucket = _Publisher(
        publisher.client,
        {"Bucket": publisher.parameters["Bucket"]},
        publisher.sdk_error,
        publisher.client_error,
    )
    if bucket.request("get_bucket_versioning").get("Status") != "Enabled":
        raise ArchiveError(
            "S3 replica publication requires enabled bucket versioning"
        )


class _ReplicaParts:
    """Authenticate chunks while staging at most one seekable request body."""

    def __init__(self, source, catalog, cancel):
        self._catalog = catalog
        self._cancel = cancel
        self._blocks = _verified_source_blocks(source, catalog, 0, None)
        self._consumed = 0
        self.digest = hashlib.sha256()
        self._pending = self._next_block()
        prefix = self._pending[: len(MAGIC)]
        self.encrypted = prefix == ENCRYPTED_MAGIC
        if prefix not in (MAGIC, ENCRYPTED_MAGIC):
            raise ArchiveError(
                "Replica source is not a native TorchArchive archive"
            )

    def _next_block(self):
        _cancel_if_requested(self._cancel)
        data = next(self._blocks, None)
        if data is None:
            raise IntegrityError(
                "Replica source ended before its declared length"
            )
        self.digest.update(data)
        return data

    @contextmanager
    def stage(self, offset, length):
        if offset != self._consumed or length > self._catalog.size - offset:
            raise IntegrityError(
                "S3 replica parts must cover the archive in order"
            )
        checksum = hashlib.sha256()
        with tempfile.TemporaryFile(
            mode="w+b", prefix="torcharchive-replica-part-"
        ) as file:
            remaining = length
            while remaining:
                _cancel_if_requested(self._cancel)
                if not self._pending:
                    self._pending = self._next_block()
                width = min(remaining, len(self._pending))
                data, self._pending = (
                    self._pending[:width],
                    self._pending[width:],
                )
                _write(file, data)
                checksum.update(data)
                remaining -= width
                self._consumed += width
            file.flush()
            yield file, b64encode(checksum.digest()).decode("ascii")

    @contextmanager
    def body(self, offset, length):
        with self.stage(offset, length) as (file, checksum):
            yield _FileSlice(file, 0, length), checksum

    def verify(self):
        if (
            self._consumed != self._catalog.size
            or self.digest.digest() != self._catalog.sha256
        ):
            raise IntegrityError(
                "Replica source failed complete SHA-256 verification"
            )


def _publish_replica(
    source_context,
    uri,
    catalog,
    publisher,
    condition,
    threshold,
    part_size,
    timeout,
    cancel,
):
    multipart = catalog.size > threshold
    _require_sdk_support(publisher.client, next(iter(condition)), multipart)
    _cancel_if_requested(cancel)
    with ExitStack() as source_scope:
        stream = source_scope.enter_context(source_context)
        payload = _ReplicaParts(stream, catalog, cancel)

        def before_commit():
            _cancel_if_requested(cancel)
            payload.verify()
            if not payload.encrypted:
                _inspect_archive(stream)
            source_scope.close()
            _require_versioning(publisher)

        if multipart:
            part_size = max(
                part_size, (catalog.size + _MAX_PARTS - 1) // _MAX_PARTS
            )
            response, parts = publisher.multipart_parts(
                catalog.size,
                part_size,
                condition,
                cancel,
                payload.body,
                before_commit=before_commit,
            )
            return _readback(
                uri,
                response,
                catalog.size,
                catalog.sha256,
                parts,
                timeout,
                publisher.client,
                require_version_id=True,
            )
        with payload.stage(0, catalog.size) as (staged, _):
            before_commit()
            return _publish_verified(
                staged,
                catalog.size,
                payload.digest,
                uri,
                publisher,
                condition,
                threshold,
                part_size,
                timeout,
                cancel,
                require_version_id=True,
            )


def replicate_archive_to_s3(
    source,
    destination,
    manifest,
    *,
    expected_manifest_sha256,
    http=False,
    s3=False,
    source_s3_client=None,
    s3_client=None,
    if_match=None,
    multipart_threshold=DEFAULT_MULTIPART_THRESHOLD,
    part_size=DEFAULT_PART_SIZE,
    timeout=DEFAULT_RANGE_TIMEOUT,
    cancel=None,
):
    """Authenticate every block before conditionally publishing a versioned replica."""
    source = _source_location(source, http, s3, source_s3_client)
    parameters, condition, threshold, part_size = _publication_options(
        destination, if_match, multipart_threshold, part_size, timeout, cancel
    )
    uri = _object_uri(parameters)
    _cancel_if_requested(cancel)
    catalog = _read_catalog(Path(manifest), expected_manifest_sha256)
    client, sdk_error, client_error = _open_s3_client(
        timeout, s3_client, attempts=1, write=True
    )
    with closing(client) if s3_client is None else nullcontext(client):
        publisher = _Publisher(client, parameters, sdk_error, client_error)
        _require_versioning(publisher)

        def reuse(current, signal):
            return _reuse_object(
                uri,
                current,
                catalog.size,
                catalog.sha256,
                timeout,
                client,
                signal,
                require_version_id=True,
            )

        current = publisher.request("head_object", missing_ok=True)
        if if_match is None:
            if current is not None:
                return reuse(current, cancel)
        elif current is None or current.get("ETag") != if_match:
            raise S3PublicationConflict(
                "S3 replica destination condition failed"
            )

        try:
            return _publish_replica(
                _open_source(source, http, s3, source_s3_client, timeout),
                uri,
                catalog,
                publisher,
                condition,
                threshold,
                part_size,
                timeout,
                cancel,
            )
        except S3PublicationConflict:
            if if_match is not None:
                raise
            current = publisher.request("head_object", missing_ok=True)
            if current is None:
                raise
            return reuse(current, cancel)
        except _S3PublicationUnconfirmed as error:
            try:
                current = publisher.request("head_object", missing_ok=True)
                if current is not None:
                    return reuse(current, None)
            except (ArchiveError, OSError) as verification_error:
                raise error from verification_error
            raise
