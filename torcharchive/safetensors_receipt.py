"""Portable verification receipts for published S3 Safetensors checkpoints."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from ._ranges import DEFAULT_RANGE_TIMEOUT, strong_etag
from ._s3 import _object_parameters
from ._s3_publish import _MAX_PARTS, S3Publication
from .archive import CHUNK_BYTES, _separate_paths
from .format import (
    MAX_INDEX_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
    _no_duplicate_fields,
)
from .remote_shards import _manifest_location
from .s3_shards import _object_uri
from .safetensors_index import _MAX_SHARDS, _fingerprint
from .safetensors_io import (
    _header_integer,
    _name,
    _noninteger_number,
    _open_local,
    _read_exact,
    _verify_source,
)
from .safetensors_publish import (
    _BLOB_DIRECTORY,
    S3SafetensorsPublication,
    S3SafetensorsShard,
)

_FORMAT = "torcharchive-s3-safetensors-receipt"
_VERSION = 1
_MAX_RECEIPT_BYTES = 64 << 20
_CORE_FIELDS = {"destination", "index", "shards", "tensor_sha256"}
_DERIVED_FIELDS = {"index_version_uri", "reused_shards", "shard_identities"}
_TAG_FIELDS = {"format", "version"}


def _derived(receipt):
    return {
        "index_version_uri": receipt.index_version_uri,
        "reused_shards": receipt.reused_shards,
        "shard_identities": {
            name: asdict(identity)
            for name, identity in receipt.shard_identities.items()
        },
    }


def _encode_receipt(receipt):
    try:
        data = (
            json.dumps(
                {
                    **asdict(receipt),
                    **_derived(receipt),
                    "format": _FORMAT,
                    "version": _VERSION,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
    except UnicodeError as error:
        raise ArchiveError(
            "Safetensors receipt strings must be valid UTF-8"
        ) from error
    if len(data) > _MAX_RECEIPT_BYTES:
        raise ArchiveError(
            "Safetensors publication receipt exceeds its size limit"
        )
    return data


def _publication(fields, *, max_size, min_size=1):
    if not isinstance(fields, dict) or fields.keys() != {
        "size",
        "sha256",
        "etag",
        "version_id",
        "parts",
    }:
        raise ArchiveError("Invalid object identity in Safetensors receipt")
    size, parts, version = fields["size"], fields["parts"], fields["version_id"]
    if type(size) is not int or not min_size <= size <= max_size:
        raise ArchiveError("Invalid object size in Safetensors receipt")
    if type(parts) is not int or not 0 <= parts <= _MAX_PARTS:
        raise ArchiveError("Invalid multipart count in Safetensors receipt")
    try:
        valid_version = (
            isinstance(version, str)
            and version not in ("", "null")
            and len(version.encode("utf-8")) <= 1024
            and all(ord(char) >= 32 and ord(char) != 127 for char in version)
        )
    except UnicodeError as error:
        raise ArchiveError(
            "Invalid version ID in Safetensors receipt"
        ) from error
    if not valid_version:
        raise ArchiveError(
            "Safetensors receipt requires a valid non-null S3 version ID"
        )
    return S3Publication(
        size,
        _fingerprint(fields["sha256"]),
        strong_etag(fields["etag"], "Safetensors receipt object identity"),
        version,
        parts,
    )


def _receipt_shards(records, bucket, parent):
    if not isinstance(records, list) or not 1 <= len(records) <= _MAX_SHARDS:
        raise ArchiveError("Invalid shard collection in Safetensors receipt")
    result = {}
    for item in records:
        if not isinstance(item, dict) or item.keys() != {
            "member",
            "uri",
            "header_sha256",
            "publication",
        }:
            raise ArchiveError("Invalid shard record in Safetensors receipt")
        publication = _publication(
            item["publication"], min_size=8, max_size=MAX_OFFSET
        )
        member = f"{_BLOB_DIRECTORY}/{publication.sha256}.safetensors"
        key = f"{parent}/{member}" if parent else member
        uri = _object_uri({"Bucket": bucket, "Key": key})
        if member in result or item["member"] != member or item["uri"] != uri:
            raise ArchiveError(
                "Safetensors receipt shard key disagrees with its content identity or parent"
            )
        result[member] = S3SafetensorsShard(
            member, uri, _fingerprint(item["header_sha256"]), publication
        )
    return tuple(result.values())


def _decode_receipt(data):
    try:
        body = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicate_fields,
            parse_int=_header_integer,
            parse_float=_noninteger_number,
            parse_constant=_noninteger_number,
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ArchiveError("Invalid Safetensors receipt JSON") from error
    legacy_fields = _CORE_FIELDS | _DERIVED_FIELDS
    if not isinstance(body, dict) or body.keys() not in (
        legacy_fields,
        legacy_fields | _TAG_FIELDS,
    ):
        raise ArchiveError("Invalid Safetensors publication receipt fields")
    if "format" in body and (
        body["format"] != _FORMAT
        or type(body["version"]) is not int
        or body["version"] != _VERSION
    ):
        raise ArchiveError(
            "Unsupported Safetensors publication receipt version"
        )
    destination = body["destination"]
    parameters = _object_parameters(destination)
    _manifest_location(destination, True)
    key = parameters["Key"]
    if (
        "VersionId" in parameters
        or _BLOB_DIRECTORY in key.split("/")
        or destination != _object_uri(parameters)
    ):
        raise ArchiveError(
            "Invalid canonical S3 destination in Safetensors receipt"
        )
    index = _publication(body["index"], min_size=2, max_size=MAX_INDEX_BYTES)
    shards = _receipt_shards(
        body["shards"], parameters["Bucket"], key.rpartition("/")[0]
    )
    digests = body["tensor_sha256"]
    if not isinstance(digests, dict) or not digests:
        raise ArchiveError(
            "Safetensors receipt requires per-tensor SHA-256 values"
        )
    digests = {
        _name(name): _fingerprint(digest) for name, digest in digests.items()
    }
    receipt = S3SafetensorsPublication(destination, index, shards, digests)
    if type(body["reused_shards"]) is not int or any(
        body[field] != value for field, value in _derived(receipt).items()
    ):
        raise IntegrityError(
            "Safetensors receipt derived identities disagree with its object records"
        )
    return receipt


def _read_receipt(path, expected_sha256=None):
    if expected_sha256 is not None:
        expected_sha256 = _fingerprint(expected_sha256)
    path = Path(path)
    file, initial = _open_local(path)
    with file:
        if not 2 <= initial.st_size <= _MAX_RECEIPT_BYTES:
            raise ArchiveError(
                "Safetensors publication receipt is outside its size bounds"
            )
        data = _read_exact(file, initial.st_size, "receipt")
        _verify_source(file, path, initial)
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise IntegrityError(
            "Safetensors receipt SHA-256 does not match the trusted fingerprint"
        )
    return _decode_receipt(data), digest


def load_s3_safetensors_receipt(path, *, expected_sha256=None):
    """Validate a saved publication receipt without contacting S3."""
    return _read_receipt(path, expected_sha256)[0]


def restore_s3_safetensors(
    receipt,
    destination,
    *,
    names=None,
    expected_receipt_sha256=None,
    s3_client=None,
    timeout=DEFAULT_RANGE_TIMEOUT,
    compression="raw",
    encryption_key=None,
    chunk_bytes=CHUNK_BYTES,
    max_range_retries=0,
):
    """Stream exact, receipt-pinned S3 tensor ranges to an atomic native archive."""
    receipt, destination = Path(receipt), Path(destination)
    _separate_paths(receipt, destination)
    published = load_s3_safetensors_receipt(
        receipt, expected_sha256=expected_receipt_sha256
    )
    with published.open_reader(
        s3_client=s3_client,
        timeout=timeout,
        max_range_retries=max_range_retries,
    ) as source:
        return source.write_archive(
            destination,
            names=names,
            compression=compression,
            encryption_key=encryption_key,
            chunk_bytes=chunk_bytes,
        )
