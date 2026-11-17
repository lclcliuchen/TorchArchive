"""Publish verified, content-addressed Safetensors shards to versioned S3."""

import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import quote

from ._ranges import DEFAULT_RANGE_TIMEOUT
from ._s3 import _open_s3_client
from ._s3_publish import (
    _MAX_PART_SIZE,
    _MAX_PARTS,
    DEFAULT_MULTIPART_THRESHOLD,
    DEFAULT_PART_SIZE,
    S3Publication,
    S3PublicationConflict,
    _cancel_if_requested,
    _publication_options,
    _publish_verified,
    _Publisher,
    _require_sdk_support,
)
from .archive import (
    CHUNK_BYTES,
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveReader,
    _AtomicFile,
    _positive_integer,
    _write,
)
from .format import MAX_INDEX_BYTES, MAX_OFFSET, ArchiveError
from .remote_shards import _manifest_location
from .s3_shards import _create_or_reuse, _object_uri, _require_current
from .safetensors_index import (
    _MAX_TOTAL_HEADERS,
    _shard_groups,
    _verify_shard_stream,
)
from .safetensors_io import (
    _HEADER_BYTES,
    _check_plaintext_output,
    _chunk_size,
    _export_selection,
    _open_local,
    _output_header,
    _verify_source,
    _write_checkpoint,
)
from .safetensors_remote import (
    RemoteSafetensorsIndexReader,
    SafetensorsShardIdentity,
)

_BLOB_DIRECTORY = "safetensors-blobs"


@dataclass(frozen=True, slots=True)
class S3SafetensorsShard:
    """Published version and wire-header identity of one Safetensors member."""

    member: str
    uri: str
    header_sha256: str
    publication: S3Publication


@dataclass(frozen=True, slots=True)
class S3SafetensorsPublication:
    """Exact version and content identities for a published HF index."""

    destination: str
    index: S3Publication
    shards: tuple[S3SafetensorsShard, ...]
    tensor_sha256: dict[str, str]

    @property
    def index_version_uri(self):
        return f"{self.destination}?versionId={quote(self.index.version_id, safe='')}"

    @property
    def shard_identities(self):
        return {
            shard.member: SafetensorsShardIdentity(
                shard.publication.etag,
                shard.publication.version_id,
                shard.header_sha256,
            )
            for shard in self.shards
        }

    @property
    def reused_shards(self):
        return sum(shard.publication.parts == 0 for shard in self.shards)

    def receipt_bytes(self):
        """Encode the publication as a portable versioned receipt."""
        from .safetensors_receipt import _encode_receipt

        return _encode_receipt(self)

    def write_receipt(self, path):
        """Atomically save the receipt and return its exact SHA-256."""
        data = self.receipt_bytes()
        with _AtomicFile(Path(path)) as output:
            _write(output.file, data)
            output.commit()
        return hashlib.sha256(data).hexdigest()

    def map_local_state_dict(
        self,
        local_index,
        *,
        names=None,
        max_shard_mapping_bytes=None,
        max_total_mapping_bytes=None,
    ):
        """Map a local cache using the receipt's index, header, and tensor identities."""
        from .safetensors_index import map_safetensors_index_state_dict

        return map_safetensors_index_state_dict(
            local_index,
            expected_index_sha256=self.index.sha256,
            shard_header_sha256={
                shard.member: shard.header_sha256 for shard in self.shards
            },
            tensor_sha256=self.tensor_sha256,
            names=names,
            max_shard_mapping_bytes=max_shard_mapping_bytes,
            max_total_mapping_bytes=max_total_mapping_bytes,
        )

    def open_reader(
        self,
        *,
        s3_client=None,
        timeout=DEFAULT_RANGE_TIMEOUT,
        max_index_bytes=MAX_INDEX_BYTES,
        max_header_bytes=MAX_INDEX_BYTES,
        max_total_header_bytes=_MAX_TOTAL_HEADERS,
        max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_selection_bytes=DEFAULT_MAX_TENSOR_BYTES,
        max_range_retries=0,
    ):
        """Open an exact, fully pinned historical reader from this receipt."""
        return RemoteSafetensorsIndexReader(
            self.index_version_uri,
            s3=True,
            s3_client=s3_client,
            timeout=timeout,
            expected_index_sha256=self.index.sha256,
            expected_index_etag=self.index.etag,
            expected_index_size=self.index.size,
            shard_identities=self.shard_identities,
            shard_sizes={
                shard.member: shard.publication.size for shard in self.shards
            },
            tensor_sha256=self.tensor_sha256,
            require_complete_pins=True,
            max_index_bytes=max_index_bytes,
            max_header_bytes=max_header_bytes,
            max_total_header_bytes=max_total_header_bytes,
            max_tensor_bytes=max_tensor_bytes,
            max_selection_bytes=max_selection_bytes,
            max_range_retries=max_range_retries,
        )


def _index_bytes(files, total):
    data = (
        json.dumps(
            {"metadata": {"total_size": total}, "weight_map": files},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )
    if len(data) > MAX_INDEX_BYTES:
        raise ArchiveError("Safetensors output index exceeds its size limit")
    return data


def _publish_index(
    staged,
    size,
    digest,
    uri,
    publisher,
    condition,
    threshold,
    part_size,
    timeout,
    cancel,
):
    if "IfNoneMatch" in condition:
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
            require_version_id=True,
        )
    return _publish_verified(
        staged,
        size,
        digest,
        uri,
        publisher,
        condition,
        threshold,
        part_size,
        timeout,
        cancel,
        require_version_id=True,
    )


def publish_s3_safetensors(
    source,
    destination,
    *,
    max_shard_bytes,
    names=None,
    if_match=None,
    multipart_threshold=DEFAULT_MULTIPART_THRESHOLD,
    part_size=DEFAULT_PART_SIZE,
    s3_client=None,
    timeout=DEFAULT_RANGE_TIMEOUT,
    source_encryption_key=None,
    plaintext_output=False,
    metadata=None,
    chunk_bytes=CHUNK_BYTES,
    cancel=None,
):
    """Publish selected native tensors as verified, versioned HF-style S3 shards."""
    _check_plaintext_output(source_encryption_key, plaintext_output)
    chunk_bytes = _chunk_size(chunk_bytes)
    budget = _positive_integer(max_shard_bytes, "Safetensors shard byte budget")
    if budget > MAX_OFFSET:
        raise ValueError(
            "Safetensors shard byte budget exceeds the signed file length limit"
        )
    parameters, condition, threshold, part_size = _publication_options(
        destination, if_match, multipart_threshold, part_size, timeout, cancel
    )
    _manifest_location(destination, True)
    parent = parameters["Key"].rpartition("/")[0]
    if _BLOB_DIRECTORY in parameters["Key"].split("/"):
        raise ValueError(
            "Safetensors index destination cannot be inside the immutable shard directory"
        )
    index_uri = _object_uri(parameters)
    # Every published digest key has this exact length.
    placeholder = f"{_BLOB_DIRECTORY}/{'0' * 64}.safetensors"

    def member_key(member):
        return "/".join(part for part in (parent, member) if part)

    _object_uri(
        {"Bucket": parameters["Bucket"], "Key": member_key(placeholder)}
    )
    check_cancel = partial(_cancel_if_requested, cancel)
    check_cancel()

    source = Path(source)
    file, initial = _open_local(source)
    with ExitStack() as resources:
        resources.enter_context(file)
        reader = resources.enter_context(
            ArchiveReader._from_stream(file, source_encryption_key)
        )
        selected, strings = _export_selection(reader, names, metadata)
        strings = {"format": "pt", **(strings or {})}
        groups = _shard_groups(reader, selected, budget)
        total = sum(reader.info(name).nbytes for name in selected)
        if total > MAX_OFFSET:
            raise ArchiveError(
                "Safetensors checkpoint exceeds the signed file length limit"
            )
        index_size = len(
            _index_bytes(dict.fromkeys(selected, placeholder), total)
        )
        check_cancel()
        client, sdk_error, client_error = _open_s3_client(
            timeout, s3_client, attempts=1, write=True
        )
        if s3_client is None:
            resources.callback(client.close)
        publisher_for = partial(
            _Publisher, client, sdk_error=sdk_error, client_error=client_error
        )
        index_publisher = publisher_for(parameters)
        if if_match is not None:
            current = index_publisher.request("head_object", missing_ok=True)
            if current is None or current.get("ETag") != if_match:
                raise S3PublicationConflict(
                    "S3 Safetensors index destination condition failed"
                )
        _require_sdk_support(
            client, next(iter(condition)), index_size > threshold
        )
        files, published = {}, []
        total_headers = 0
        for group in groups:
            check_cancel()
            header = _output_header(reader, group, strings)
            header_bytes = _HEADER_BYTES.size + len(header)
            total_headers += header_bytes
            if total_headers > _MAX_TOTAL_HEADERS:
                raise ArchiveError(
                    "Combined Safetensors headers exceed their size limit"
                )
            size = header_bytes + sum(
                reader.info(name).nbytes for name in group
            )
            if size > _MAX_PART_SIZE * _MAX_PARTS:
                raise ArchiveError(
                    "Safetensors shard exceeds the S3 object size limit"
                )
            with tempfile.TemporaryFile(
                mode="w+b", prefix="torcharchive-s3-safetensors-"
            ) as staged:
                _write_checkpoint(
                    staged,
                    reader,
                    group,
                    header,
                    chunk_bytes,
                    check_cancel=check_cancel,
                )
                staged.flush()
                snapshot = os.fstat(staged.fileno())
                digest, header_sha256 = _verify_shard_stream(
                    staged,
                    snapshot.st_size,
                    reader,
                    group,
                    strings,
                    chunk_bytes,
                    check_cancel=check_cancel,
                )
                _verify_source(file, source, initial)
                member = f"{_BLOB_DIRECTORY}/{digest.hexdigest()}.safetensors"
                shard_parameters = {
                    "Bucket": parameters["Bucket"],
                    "Key": member_key(member),
                }
                uri = _object_uri(shard_parameters)
                publisher = publisher_for(shard_parameters)
                result = _create_or_reuse(
                    staged,
                    snapshot.st_size,
                    digest,
                    uri,
                    publisher,
                    threshold,
                    part_size,
                    timeout,
                    cancel,
                    require_version_id=True,
                )
            files.update(dict.fromkeys(group, member))
            published.append(
                (
                    publisher,
                    S3SafetensorsShard(member, uri, header_sha256, result),
                )
            )

        data = _index_bytes(files, total)
        for publisher, shard in published:
            check_cancel()
            _require_current(publisher, shard.publication)
        _verify_source(file, source, initial)
        digest = hashlib.sha256(data)
        with tempfile.TemporaryFile(
            mode="w+b", prefix="torcharchive-s3-safetensors-index-"
        ) as staged:
            if staged.write(data) != len(data):
                raise OSError("Short write while staging the Safetensors index")
            staged.flush()
            result = _publish_index(
                staged,
                len(data),
                digest,
                index_uri,
                index_publisher,
                condition,
                threshold,
                part_size,
                timeout,
                cancel,
            )
        if result.parts == 0:
            _require_current(index_publisher, result)
        return S3SafetensorsPublication(
            index_uri,
            result,
            tuple(shard for _, shard in published),
            {name: reader.info(name).sha256 for name in selected},
        )
