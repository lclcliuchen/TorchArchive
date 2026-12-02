"""Publish verified immutable native shard generations behind an S3 manifest."""

import os
import tempfile
from contextlib import closing, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import quote

from ._ranges import DEFAULT_RANGE_TIMEOUT
from ._s3 import _open_s3_client
from ._s3_publish import (
    DEFAULT_MULTIPART_THRESHOLD,
    DEFAULT_PART_SIZE,
    S3Publication,
    S3PublicationConflict,
    _cancel_if_requested,
    _publication_options,
    _publish_verified,
    _Publisher,
    _require_sdk_support,
    _stage_file,
    _verify_object,
    _verify_staged_archive,
)
from .archive import _encrypted_archive
from .format import MAX_INDEX_BYTES, ArchiveError, IntegrityError
from .remote_shards import _manifest_location
from .shards import (
    _DIRECTORY,
    _check_shard_index,
    _read_manifest,
    _regular_file,
    _ShardDirectory,
)

_CREATE = {"IfNoneMatch": "*"}
_MAX_KEY_BYTES = 1024


@dataclass(frozen=True, slots=True)
class S3ShardedPublication:
    """Verified object identities for the manifest and its ordered shard files."""

    manifest: S3Publication
    shards: tuple[S3Publication, ...]

    @property
    def reused_shards(self):
        """Count objects that matched a complete readback without another upload."""
        return sum(shard.parts == 0 for shard in self.shards)

    @property
    def reused_manifest(self):
        return self.manifest.parts == 0


def _object_uri(parameters):
    key = parameters["Key"]
    if len(key.encode("utf-8")) > _MAX_KEY_BYTES:
        raise ValueError("The S3 checkpoint object key exceeds 1024 bytes")
    return f"s3://{parameters['Bucket']}/{quote(key, safe='/')}"


def _stage_manifest(path, staged, key, cancel):
    file, metadata = _regular_file(path)
    with file:
        limit = MAX_INDEX_BYTES
        if key is not None:
            limit = _encrypted_archive()._physical_size(limit)
        if metadata.st_size > limit:
            raise ArchiveError("Shard manifest exceeds its physical size limit")
        size, digest = _stage_file(file, metadata, staged, cancel)
    staged.seek(0)
    with os.fdopen(os.dup(staged.fileno()), "rb") as view:
        with _read_manifest(view, key) as parsed:
            directory, _, shards, _ = parsed
    return size, digest, directory, shards


def _reuse_object(
    uri,
    response,
    size,
    digest,
    timeout,
    client,
    cancel,
    *,
    require_version_id=False,
):
    if response.get("ContentLength") != size:
        raise S3PublicationConflict(
            "S3 object already exists with a different length"
        )
    try:
        return _verify_object(
            uri,
            response,
            size,
            digest,
            0,
            timeout,
            client,
            cancel,
            require_version_id=require_version_id,
        )
    except IntegrityError as error:
        raise S3PublicationConflict(
            "S3 object already exists with different bytes or a changed revision"
        ) from error


def _require_current(publisher, result):
    current = publisher.request("head_object", missing_ok=True)
    if (
        current is None
        or current.get("ETag") != result.etag
        or current.get("ContentLength") != result.size
        or (
            result.version_id is not None
            and current.get("VersionId") != result.version_id
        )
    ):
        raise S3PublicationConflict(
            "S3 checkpoint object changed before publishing the manifest"
        )


def _create_or_reuse(
    staged,
    size,
    digest,
    uri,
    publisher,
    threshold,
    part_size,
    timeout,
    cancel,
    *,
    require_version_id=False,
):
    _cancel_if_requested(cancel)
    current = publisher.request("head_object", missing_ok=True)
    if current is None:
        try:
            return _publish_verified(
                staged,
                size,
                digest,
                uri,
                publisher,
                _CREATE,
                threshold,
                part_size,
                timeout,
                cancel,
                require_version_id=require_version_id,
            )
        except S3PublicationConflict:
            current = publisher.request("head_object", missing_ok=True)
            if current is None:
                raise
    return _reuse_object(
        uri,
        current,
        size,
        digest,
        timeout,
        publisher.client,
        cancel,
        require_version_id=require_version_id,
    )


def _publish_shard(
    directory,
    shard,
    uri,
    publisher,
    key,
    threshold,
    part_size,
    timeout,
    cancel,
):
    file, metadata = directory.open(shard.file)
    with (
        file,
        tempfile.TemporaryFile(
            mode="w+b", prefix="torcharchive-s3-shard-"
        ) as staged,
    ):
        if metadata.st_size != shard.size:
            raise IntegrityError(
                f"Local shard {shard.file!r} disagrees with its manifest size"
            )
        size, digest = _stage_file(file, metadata, staged, cancel)
        if digest.hexdigest() != shard.sha256:
            raise IntegrityError(
                f"Local shard {shard.file!r} failed SHA-256 verification"
            )
        _verify_staged_archive(
            staged,
            key,
            cancel,
            check_index=partial(_check_shard_index, shard=shard),
        )
        return _create_or_reuse(
            staged,
            size,
            digest,
            uri,
            publisher,
            threshold,
            part_size,
            timeout,
            cancel,
        )


def publish_s3_shards(
    manifest,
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
    """Verify immutable S3 shard objects and conditionally publish their manifest."""
    parameters, condition, threshold, part_size = _publication_options(
        destination, if_match, multipart_threshold, part_size, timeout, cancel
    )
    _manifest_location(destination, True)
    parent = parameters["Key"].rpartition("/")[0]
    if any(_DIRECTORY.fullmatch(component) for component in parent.split("/")):
        raise ValueError(
            "S3 manifest destination cannot be inside a shard generation"
        )
    manifest_uri = _object_uri(parameters)
    manifest = Path(manifest)
    _cancel_if_requested(cancel)
    with tempfile.TemporaryFile(
        mode="w+b", prefix="torcharchive-s3-manifest-"
    ) as staged:
        size, digest, directory, shards = _stage_manifest(
            manifest, staged, encryption_key, cancel
        )
        locations = {}
        for name in shards:
            shard_key = "/".join(
                part for part in (parent, directory, name) if part
            )
            shard_parameters = {
                "Bucket": parameters["Bucket"],
                "Key": shard_key,
            }
            locations[name] = _object_uri(shard_parameters), shard_parameters
        with closing(_ShardDirectory(manifest.parent / directory)) as local:
            client, sdk_error, client_error = _open_s3_client(
                timeout, s3_client, attempts=1, write=True
            )
            with closing(client) if s3_client is None else nullcontext(client):
                publisher_for = partial(
                    _Publisher,
                    client,
                    sdk_error=sdk_error,
                    client_error=client_error,
                )
                manifest_publisher = publisher_for(parameters)
                current = manifest_publisher.request(
                    "head_object", missing_ok=True
                )
                previous = None
                if if_match is not None:
                    if current is None or current.get("ETag") != if_match:
                        raise S3PublicationConflict(
                            "S3 manifest destination condition failed"
                        )
                elif current is not None:
                    previous = _reuse_object(
                        manifest_uri,
                        current,
                        size,
                        digest,
                        timeout,
                        client,
                        cancel,
                    )
                if previous is None:
                    _require_sdk_support(
                        client, next(iter(condition)), size > threshold
                    )
                results = []
                for name, shard in shards.items():
                    _cancel_if_requested(cancel)
                    uri, shard_parameters = locations[name]
                    publisher = publisher_for(shard_parameters)
                    result = _publish_shard(
                        local,
                        shard,
                        uri,
                        publisher,
                        encryption_key,
                        threshold,
                        part_size,
                        timeout,
                        cancel,
                    )
                    results.append((publisher, result))
                for publisher, result in results:
                    _cancel_if_requested(cancel)
                    _require_current(publisher, result)
                if previous is None:
                    try:
                        previous = _publish_verified(
                            staged,
                            size,
                            digest,
                            manifest_uri,
                            manifest_publisher,
                            condition,
                            threshold,
                            part_size,
                            timeout,
                            cancel,
                        )
                    except S3PublicationConflict:
                        if if_match is not None:
                            raise
                        current = manifest_publisher.request(
                            "head_object", missing_ok=True
                        )
                        if current is None:
                            raise
                        previous = _reuse_object(
                            manifest_uri,
                            current,
                            size,
                            digest,
                            timeout,
                            client,
                            cancel,
                        )
                if previous.parts == 0:
                    _require_current(manifest_publisher, previous)
    return S3ShardedPublication(
        previous, tuple(result for _, result in results)
    )
