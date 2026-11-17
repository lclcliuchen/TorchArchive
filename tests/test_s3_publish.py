"""Exercise conditional PUT and multipart APIs with a loopback S3 endpoint."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from base64 import b64encode
from contextlib import closing, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlsplit

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    S3PublicationCancelled,
    S3PublicationConflict,
    build_replica_manifest,
    publish_s3_archive,
    replicate_archive_to_s3,
    save_state_dict,
)
from torcharchive._ranges import MAX_RANGE_BYTES
from torcharchive._s3_publish import _FileSlice
from torcharchive.cli import main
from test_remote_shards import _endpoint as _read_endpoint

boto3 = pytest.importorskip("boto3")
Config = pytest.importorskip("botocore.config").Config

DESTINATION = "s3://synthetic-models/archive.tza"
KEY = "/synthetic-models/archive.tza"
MIB = 1 << 20


def _sha(data):
    return b64encode(hashlib.sha256(data).digest()).decode("ascii")


class _Endpoint(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), _S3Handler)
        self.requests = []
        self.versions = {}
        self.uploads = {}
        self.current = None
        self.switch_current_after_commit = False
        self.bad_readback = False
        self.fail_part = None
        self.bad_part_checksum = False
        self.on_part = lambda: None
        self.commit_conflict = None
        self.embedded_complete_error = False
        self.lost_commit_response = False
        self.versioning = "Enabled"
        self.omit_version = False

    def store(self, data):
        version = f"version+{len(self.versions) + 1}="
        etag = f'"{hashlib.sha256(data).hexdigest()[:32]}"'
        self.versions[version] = etag, data
        self.current = version
        return version, etag


class _S3Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _query(self):
        assert urlsplit(self.path).path == KEY
        return parse_qs(urlsplit(self.path).query, keep_blank_values=True)

    def _send(self, status, data=b"", **headers):
        self.send_response(status)
        headers.setdefault("Content-Length", str(len(data)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _error(self, status, code):
        self._send(status, f"<Error><Code>{code}</Code></Error>".encode())

    def _body(self):
        return self.rfile.read(int(self.headers["Content-Length"]))

    def _conditions(self):
        condition = self.headers.get("If-Match"), self.headers.get(
            "If-None-Match"
        )
        current = self.server.current
        if self.server.commit_conflict is not None:
            self._error(409, "ConditionalRequestConflict")
        elif condition[0] is not None:
            if (
                current is not None
                and self.server.versions[current][0] == condition[0]
            ):
                return True
            self._error(412, "PreconditionFailed")
        elif condition == (None, "*") and current is None:
            return True
        else:
            self._error(412, "PreconditionFailed")
        return False

    def _complete(self, data, *, part_count=None):
        version, etag = self.server.store(data)
        if self.server.switch_current_after_commit:
            self.server.store(b"other writer's newer object")
        if self.server.lost_commit_response:
            self.close_connection = True
            return
        headers = {"ETag": etag}
        if not getattr(self.server, "omit_version", False):
            headers["x-amz-version-id"] = version
        if part_count is None:
            self._send(200, **headers, **{"x-amz-checksum-sha256": _sha(data)})
        else:
            self._send(
                200,
                (
                    "<CompleteMultipartUploadResult>"
                    f"<ETag>{etag}</ETag>"
                    "</CompleteMultipartUploadResult>"
                ).encode(),
                **headers,
            )

    def do_PUT(self):
        query = self._query()
        data = self._body()
        checksum = self.headers.get("x-amz-checksum-sha256")
        if "partNumber" not in query:
            self.server.requests.append(
                (
                    "PUT",
                    self.headers.get("If-Match"),
                    self.headers.get("If-None-Match"),
                    len(data),
                )
            )
            if checksum != _sha(data):
                self._error(400, "BadDigest")
            elif self._conditions():
                self._complete(data)
            return

        number = int(query["partNumber"][0])
        upload = query["uploadId"][0]
        self.server.requests.append(("PART", number, len(data), checksum))
        if number == self.server.fail_part:
            self._error(500, "InternalError")
            return
        if checksum != _sha(data):
            self._error(400, "BadDigest")
            return
        etag = f'"part-{number}"'
        self.server.uploads[upload][number] = etag, checksum, data
        self.server.on_part()
        self._send(
            200,
            ETag=etag,
            **{
                "x-amz-checksum-sha256": (
                    "wrong" if self.server.bad_part_checksum else checksum
                )
            },
        )

    def do_POST(self):
        query = self._query()
        if "uploads" in query:
            self.server.requests.append(
                ("CREATE", self.headers["x-amz-checksum-algorithm"])
            )
            self.server.uploads["inflight"] = {}
            self._send(
                200,
                b"<InitiateMultipartUploadResult><UploadId>inflight</UploadId></InitiateMultipartUploadResult>",
            )
            return
        spec = ET.fromstring(self._body())
        self.server.requests.append(
            (
                "COMPLETE",
                self.headers.get("If-Match"),
                self.headers.get("If-None-Match"),
            )
        )
        if not self._conditions():
            return
        if self.server.embedded_complete_error:
            self._error(200, "InvalidPart")
            return
        upload = query["uploadId"][0]
        staged = self.server.uploads[upload]
        payloads = []
        for number, part in enumerate(spec.findall("{*}Part"), start=1):
            assert int(part.findtext("{*}PartNumber")) == number
            etag, checksum, data = staged[number]
            assert part.findtext("{*}ETag") == etag
            assert part.findtext("{*}ChecksumSHA256") == checksum
            payloads.append(data)
        assert len(payloads) == len(staged)
        del self.server.uploads[upload]
        self._complete(b"".join(payloads), part_count=len(payloads))

    def do_DELETE(self):
        upload = self._query()["uploadId"][0]
        self.server.requests.append(("ABORT", upload))
        if self.server.uploads.pop(upload, None) is None:
            self._error(404, "NoSuchUpload")
        else:
            self._send(204)

    def do_HEAD(self):
        version = self._query().get("versionId", [self.server.current])[0]
        self.server.requests.append(("HEAD", version))
        if version not in self.server.versions:
            self._error(404, "NoSuchKey")
            return
        etag, data = self.server.versions[version]
        self._send(
            200,
            ETag=etag,
            **{"x-amz-version-id": version, "Content-Length": str(len(data))},
        )

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/synthetic-models" and "versioning" in parse_qs(
            request.query, keep_blank_values=True
        ):
            status = getattr(self.server, "versioning", "Enabled")
            self.server.requests.append(("VERSIONING", status))
            self._send(
                200,
                f"<VersioningConfiguration><Status>{status}</Status></VersioningConfiguration>".encode(),
            )
            return
        version = self._query().get("versionId", [self.server.current])[0]
        etag, data = self.server.versions[version]
        start, end = map(
            int, self.headers["Range"].removeprefix("bytes=").split("-")
        )
        self.server.requests.append(
            ("GET", version, start, end, self.headers.get("If-Match"))
        )
        if self.headers.get("If-Match") != etag:
            self._error(412, "PreconditionFailed")
            return
        piece = data[start : end + 1]
        if self.server.bad_readback and start == 0:
            piece = bytes([piece[0] ^ 1]) + piece[1:]
        self._send(
            206,
            piece,
            ETag=etag,
            **{
                "x-amz-version-id": version,
                "Content-Range": f"bytes {start}-{end}/{len(data)}",
            },
        )


@pytest.fixture
def endpoint():
    with _Endpoint() as server:
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        worker.start()
        session = boto3.session.Session(
            aws_access_key_id="synthetic",
            aws_secret_access_key="synthetic",
            region_name="us-east-1",
        )
        client = session.client(
            "s3",
            endpoint_url=f"http://127.0.0.1:{server.server_port}",
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                proxies={},
                retries={"total_max_attempts": 1},
            ),
        )
        try:
            yield server, client
        finally:
            client.close()
            server.shutdown()
            worker.join()


@pytest.mark.parametrize("encrypt", [False, True])
def test_single_put_preserves_exact_archive_and_reads_the_acknowledged_version(
    tmp_path, endpoint, encrypt
):
    server, client = endpoint
    server.switch_current_after_commit = True
    key = None
    if encrypt:
        pytest.importorskip("torcharchive._aead")
        key = bytes(range(32))
    path = tmp_path / "weight.tza"
    weight = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    save_state_dict({"weight": weight}, path, encryption_key=key)

    result = publish_s3_archive(
        path, DESTINATION, s3_client=client, encryption_key=key
    )
    encoded = path.read_bytes()
    assert result.sha256 == hashlib.sha256(encoded).hexdigest()
    assert result.parts == 1 and result.size == len(encoded)
    assert server.versions[result.version_id] == (result.etag, encoded)
    assert server.current != result.version_id
    assert server.requests[0] == ("PUT", None, "*", len(encoded))
    assert server.requests[1] == ("HEAD", result.version_id)

    version = quote(result.version_id, safe="")
    with ArchiveReader(
        f"{DESTINATION}?versionId={version}",
        s3=True,
        s3_client=client,
        encryption_key=key,
    ) as remote:
        torch.testing.assert_close(remote["weight"], weight)


def test_multipart_streams_and_verifies_part_checksums_and_full_readback(
    tmp_path, endpoint, monkeypatch
):
    server, client = endpoint
    path = tmp_path / "large.tza"
    weight = torch.zeros(5 * MIB + 19, dtype=torch.uint8)
    save_state_dict({"weight": weight}, path)
    reader = _FileSlice.read
    widths = []

    def measured(file, size=-1):
        chunk = reader(file, size)
        widths.append(len(chunk))
        return chunk

    monkeypatch.setattr(_FileSlice, "read", measured)
    result = publish_s3_archive(
        path,
        DESTINATION,
        multipart_threshold=5 * MIB,
        part_size=5 * MIB,
        s3_client=client,
    )

    encoded = path.read_bytes()
    assert result.parts == 2
    assert server.versions[result.version_id] == (result.etag, encoded)
    assert result.sha256 == hashlib.sha256(encoded).hexdigest()
    assert max(widths) <= MAX_RANGE_BYTES
    assert not server.uploads
    assert server.requests[:4] == [
        ("CREATE", "SHA256"),
        ("PART", 1, 5 * MIB, _sha(encoded[: 5 * MIB])),
        ("PART", 2, len(encoded) - 5 * MIB, _sha(encoded[5 * MIB :])),
        ("COMPLETE", None, "*"),
    ]
    ranges = [request for request in server.requests if request[0] == "GET"]
    assert len(ranges) == 6
    assert all(
        version == result.version_id
        and end - start + 1 <= MAX_RANGE_BYTES
        and match == result.etag
        for _, version, start, end, match in ranges
    )
    with ArchiveReader(DESTINATION, s3=True, s3_client=client) as remote:
        torch.testing.assert_close(remote["weight"], weight)


def test_replacement_requires_an_explicit_matching_etag(tmp_path, endpoint):
    server, client = endpoint
    original = tmp_path / "original.tza"
    newer = tmp_path / "newer.tza"
    save_state_dict({"value": torch.ones(3)}, original)
    save_state_dict({"value": torch.zeros(3)}, newer)
    first = publish_s3_archive(original, DESTINATION, s3_client=client)
    with pytest.raises(ArchiveError, match="destination condition failed"):
        publish_s3_archive(newer, DESTINATION, s3_client=client)
    with pytest.raises(ArchiveError, match="destination condition failed"):
        publish_s3_archive(
            newer, DESTINATION, if_match='"stale"', s3_client=client
        )
    assert server.current == first.version_id
    second = publish_s3_archive(
        newer, DESTINATION, if_match=first.etag, s3_client=client
    )
    assert server.versions[second.version_id][1] == newer.read_bytes()
    assert server.versions[first.version_id][1] == original.read_bytes()


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("conflict", "destination condition failed"),
        ("sdk_failure", "upload_part failed"),
        ("bad_checksum", "SHA-256 did not verify"),
        ("cancelled", "publication was cancelled"),
    ],
)
def test_unsuccessful_multipart_aborts_and_keeps_current_object(
    tmp_path, endpoint, mode, message
):
    server, client = endpoint
    original_version, _ = server.store(b"current bytes")
    path = tmp_path / "large.tza"
    save_state_dict(
        {"large": torch.zeros(5 * MIB + 31, dtype=torch.uint8)}, path
    )
    cancel = threading.Event()
    if mode == "sdk_failure":
        server.fail_part = 2
    elif mode == "bad_checksum":
        server.bad_part_checksum = True
    elif mode == "conflict":
        server.commit_conflict = True
    else:
        server.on_part = cancel.set
    error = S3PublicationCancelled if mode == "cancelled" else ArchiveError

    with pytest.raises(error, match=message):
        publish_s3_archive(
            path,
            DESTINATION,
            multipart_threshold=5 * MIB,
            part_size=5 * MIB,
            s3_client=client,
            cancel=cancel,
        )
    assert server.requests[-1] == ("ABORT", "inflight")
    assert not server.uploads
    assert server.versions == {
        original_version: server.versions[original_version]
    }
    assert server.current == original_version
    assert server.versions[original_version][1] == b"current bytes"
    if mode == "cancelled":
        assert [request[0] for request in server.requests] == [
            "CREATE",
            "PART",
            "ABORT",
        ]


def test_readback_failure_does_not_delete_the_acknowledged_object(
    tmp_path, endpoint
):
    server, client = endpoint
    server.bad_readback = True
    path = tmp_path / "sample.tza"
    save_state_dict({"small": torch.ones(3)}, path)

    with pytest.raises(
        IntegrityError,
        match="accepted the publication, but readback did not verify",
    ):
        publish_s3_archive(path, DESTINATION, s3_client=client)
    assert server.versions[server.current][1] == path.read_bytes()
    assert not any(request[0] == "ABORT" for request in server.requests)


def test_multipart_lost_commit_response_reports_uncertain_outcome(
    tmp_path, endpoint
):
    server, client = endpoint
    server.lost_commit_response = True
    path = tmp_path / "large.tza"
    save_state_dict(
        {"large": torch.zeros(5 * MIB + 31, dtype=torch.uint8)}, path
    )

    with pytest.raises(
        ArchiveError, match="could not confirm the publication outcome"
    ):
        publish_s3_archive(
            path,
            DESTINATION,
            multipart_threshold=5 * MIB,
            part_size=5 * MIB,
            s3_client=client,
        )
    assert server.versions[server.current][1] == path.read_bytes()
    assert server.requests[-1] == ("ABORT", "inflight")
    assert not server.uploads


def test_multipart_embedded_s3_error_aborts_staged_parts(tmp_path, endpoint):
    server, client = endpoint
    server.embedded_complete_error = True
    path = tmp_path / "large.tza"
    save_state_dict(
        {"large": torch.zeros(5 * MIB + 31, dtype=torch.uint8)}, path
    )
    with pytest.raises(ArchiveError):
        publish_s3_archive(
            path,
            DESTINATION,
            multipart_threshold=5 * MIB,
            part_size=5 * MIB,
            s3_client=client,
        )
    assert server.requests[-2:] == [
        ("COMPLETE", None, "*"),
        ("ABORT", "inflight"),
    ]
    assert not server.uploads and not server.versions


def test_corrupt_source_is_rejected_before_the_first_sdk_request(
    tmp_path, endpoint
):
    server, client = endpoint
    path = tmp_path / "sample.tza"
    save_state_dict({"small": torch.ones(3)}, path)
    with ArchiveReader(path) as reader:
        position = reader.info("small").offset
    with path.open("r+b") as file:
        file.seek(position)
        file.write(b"\x01")
    with pytest.raises(IntegrityError, match="SHA-256"):
        publish_s3_archive(path, DESTINATION, s3_client=client)
    assert not server.requests


def test_cancellation_before_staging_opens_no_source_or_remote_client(endpoint):
    server, client = endpoint
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(S3PublicationCancelled, match="cancelled"):
        publish_s3_archive(
            "absent.tza", DESTINATION, s3_client=client, cancel=cancel
        )
    assert not server.requests


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires a POSIX FIFO")
def test_fifo_is_rejected_without_waiting_for_a_writer(tmp_path):
    source = tmp_path / "input.fifo"
    os.mkfifo(source)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from torcharchive import ArchiveError, publish_s3_archive

try:
    publish_s3_archive(sys.argv[1], 's3://synthetic-models/archive.tza')
except ArchiveError as error:
    assert 'regular archive file' in str(error)
else:
    raise AssertionError('FIFO accepted as an S3 archive')
""",
            str(source),
        ],
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr


def test_cli_publish_s3_outputs_verified_identity(
    tmp_path, endpoint, monkeypatch, capsys
):
    server, client = endpoint
    path = tmp_path / "app.tza"
    save_state_dict({"small": torch.ones(3)}, path)
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    main(["publish-s3", str(path), DESTINATION])
    result = json.loads(capsys.readouterr().out)
    assert result["version_id"] == server.current
    assert result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def _replica_inputs(folder, *, large=False, encrypted=True):
    key = bytes(range(32)) if encrypted else None
    source, manifest = folder / "replica-archive", folder / "replica-manifest"
    values = torch.arange(6 * MIB + 19 if large else 137, dtype=torch.uint8)
    save_state_dict({"weights": values}, source, encryption_key=key)
    fingerprint = build_replica_manifest(source, manifest, chunk_bytes=200_000)
    return source, manifest, {"expected_manifest_sha256": fingerprint}, key


def test_s3_replica_put_and_idempotent_reuse_require_a_verified_version(
    tmp_path, endpoint
):
    server, client = endpoint
    source, manifest, options, key = _replica_inputs(tmp_path)
    encoded = source.read_bytes()
    result = replicate_archive_to_s3(
        source, DESTINATION, manifest, s3_client=client, **options
    )
    assert (
        result.parts == 1 and server.versions[result.version_id][1] == encoded
    )
    assert result.sha256 == hashlib.sha256(encoded).hexdigest()
    assert server.requests.count(("VERSIONING", "Enabled")) == 2
    assert ("PUT", None, "*", len(encoded)) in server.requests
    version = quote(result.version_id, safe="")
    with ArchiveReader(
        f"{DESTINATION}?versionId={version}",
        s3=True,
        s3_client=client,
        encryption_key=key,
    ) as reader:
        assert torch.equal(
            reader["weights"], torch.arange(137, dtype=torch.uint8)
        )

    server.requests.clear()
    source.unlink()
    reused = replicate_archive_to_s3(
        source, DESTINATION, manifest, s3_client=client, **options
    )
    assert reused.version_id == result.version_id and reused.parts == 0
    assert all(
        row[0] not in {"CREATE", "PUT", "PART", "COMPLETE"}
        for row in server.requests
    )


@pytest.mark.parametrize("source_transport", ["http", "s3"])
def test_s3_replica_streams_nonaligned_parts_from_pinned_remote_source(
    tmp_path, endpoint, source_transport, monkeypatch
):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path, large=True)
    use_s3 = source_transport == "s3"
    width = 5 * MIB + 113
    measured = []
    body_read = _FileSlice.read

    def observe(body, size=-1):
        result = body_read(body, size)
        measured.append((os.fstat(body._file.fileno()).st_size, len(result)))
        return result

    monkeypatch.setattr(_FileSlice, "read", observe)
    with _read_endpoint(source, (), s3=use_s3) as (origin, paths, _, _, reads):
        if use_s3:
            source_client = boto3.client(
                "s3",
                endpoint_url=origin,
                region_name="us-east-1",
                aws_access_key_id="synthetic",
                aws_secret_access_key="synthetic",
                config=Config(s3={"addressing_style": "path"}, proxies={}),
            )
            location = "s3://" + paths[0].lstrip("/") + "?versionId=version-0"
        else:
            source_client = None
            location = origin + paths[0]
        with closing(source_client) if use_s3 else nullcontext():
            result = replicate_archive_to_s3(
                location,
                DESTINATION,
                manifest,
                http=not use_s3,
                s3=use_s3,
                source_s3_client=source_client,
                s3_client=client,
                multipart_threshold=1,
                part_size=width,
                **options,
            )
        assert sum(row[4] for row in reads) == source.stat().st_size + (
            0 if use_s3 else 1
        )
        assert all(row[3] for row in reads if row[4] > 1)

    encoded = source.read_bytes()
    assert (
        result.parts == 2 and server.versions[result.version_id][1] == encoded
    )
    assert result.sha256 == hashlib.sha256(encoded).hexdigest()
    assert [
        (row[1], row[2]) for row in server.requests if row[0] == "PART"
    ] == [(1, width), (2, len(encoded) - width)]
    assert measured and max(size for size, _ in measured) == width
    assert max(length for _, length in measured) <= MAX_RANGE_BYTES
    assert ("COMPLETE", None, "*") in server.requests and not server.uploads


@pytest.mark.parametrize(
    ("failure", "error", "message"),
    [
        ("changed_bytes", IntegrityError, "source block.*SHA-256"),
        (
            "wrong_complete_digest",
            IntegrityError,
            "source failed complete SHA-256",
        ),
        (
            "source_revision",
            IntegrityError,
            "source changed during replication",
        ),
        ("versioning_suspended", ArchiveError, "enabled bucket versioning"),
        ("cancelled", S3PublicationCancelled, "publication was cancelled"),
        ("bad_part_receipt", IntegrityError, "part 1 SHA-256 did not verify"),
    ],
)
def test_s3_replica_aborts_unverified_multipart_before_replacing_destination(
    tmp_path, endpoint, failure, error, message
):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path, large=True)
    previous, etag = server.store(b"previous destination")
    cancel = threading.Event()
    if failure == "changed_bytes":
        with source.open("r+b") as file:
            file.seek(-19, os.SEEK_END)
            data = file.read(1)
            file.seek(-1, os.SEEK_CUR)
            file.write(bytes((data[0] ^ 1,)))
    elif failure == "wrong_complete_digest":
        catalog = manifest.read_bytes()
        changed = catalog[:-1] + bytes((catalog[-1] ^ 1,))
        manifest.write_bytes(changed)
        options["expected_manifest_sha256"] = hashlib.sha256(
            changed
        ).hexdigest()
    elif failure == "source_revision":
        old = source.stat()
        server.on_part = lambda: os.utime(
            source, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000_000)
        )
    elif failure == "versioning_suspended":
        server.on_part = lambda: setattr(server, "versioning", "Suspended")
    elif failure == "cancelled":
        server.on_part = cancel.set
    else:
        server.bad_part_checksum = True
    with pytest.raises(error, match=message):
        replicate_archive_to_s3(
            source,
            DESTINATION,
            manifest,
            s3_client=client,
            if_match=etag,
            multipart_threshold=1,
            part_size=5 * MIB,
            cancel=cancel,
            **options,
        )
    assert server.current == previous and len(server.versions) == 1
    assert [row[0] for row in server.requests].count("ABORT") == 1
    assert (
        all(row[0] != "COMPLETE" for row in server.requests)
        and not server.uploads
    )


def test_s3_replica_bucket_versioning_and_existing_object_conflict(
    tmp_path, endpoint
):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path)
    server.versioning = "Suspended"
    with pytest.raises(ArchiveError, match="enabled bucket versioning"):
        replicate_archive_to_s3(
            source, DESTINATION, manifest, s3_client=client, **options
        )
    assert server.requests == [("VERSIONING", "Suspended")]
    server.versioning = "Enabled"

    existing, etag = server.store(b"different current object")
    with pytest.raises(S3PublicationConflict, match="different length"):
        replicate_archive_to_s3(
            source, DESTINATION, manifest, s3_client=client, **options
        )
    with pytest.raises(
        S3PublicationConflict, match="destination condition failed"
    ):
        replicate_archive_to_s3(
            source,
            DESTINATION,
            manifest,
            s3_client=client,
            if_match='"stale"',
            **options,
        )
    assert server.current == existing
    result = replicate_archive_to_s3(
        source,
        DESTINATION,
        manifest,
        s3_client=client,
        if_match=etag,
        **options,
    )
    assert server.current == result.version_id and len(server.versions) == 2
    assert ("PUT", etag, None, source.stat().st_size) in server.requests


def test_s3_replica_reconciles_a_lost_commit_without_a_second_write(
    tmp_path, endpoint
):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path, large=True)
    server.lost_commit_response = True
    result = replicate_archive_to_s3(
        source,
        DESTINATION,
        manifest,
        s3_client=client,
        multipart_threshold=1,
        part_size=5 * MIB,
        **options,
    )
    assert result.version_id == server.current and result.parts == 0
    assert server.versions[server.current][1] == source.read_bytes()
    assert [row[0] for row in server.requests].count("COMPLETE") == 1
    assert not server.uploads


def test_s3_replica_reuses_identical_concurrent_create_and_aborts_its_upload(
    tmp_path, endpoint
):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path, large=True)
    encoded = source.read_bytes()

    def win_race():
        if server.current is None:
            server.store(encoded)

    server.on_part = win_race
    result = replicate_archive_to_s3(
        source,
        DESTINATION,
        manifest,
        s3_client=client,
        multipart_threshold=1,
        part_size=5 * MIB,
        **options,
    )
    assert result.version_id == server.current and result.parts == 0
    assert len(server.versions) == 1 and not server.uploads
    assert [row[0] for row in server.requests].count("ABORT") == 1


def test_s3_replica_aborts_when_pinned_http_source_changes_after_the_first_part(
    tmp_path, endpoint
):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path, large=True)
    previous, etag = server.store(b"previous destination")
    with _read_endpoint(source, ()) as (origin, paths, _, faults, _):
        server.on_part = lambda: faults.__setitem__(paths[0], "revision")
        with pytest.raises(IntegrityError, match="HTTP archive changed"):
            replicate_archive_to_s3(
                origin + paths[0],
                DESTINATION,
                manifest,
                http=True,
                s3_client=client,
                if_match=etag,
                multipart_threshold=1,
                part_size=5 * MIB,
                **options,
            )
    assert server.current == previous and len(server.versions) == 1
    assert [row[0] for row in server.requests].count("PART") == 1
    assert [row[0] for row in server.requests].count("ABORT") == 1
    assert all(row[0] != "COMPLETE" for row in server.requests)


def test_s3_replica_refuses_missing_acknowledged_version_id(tmp_path, endpoint):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path)
    server.omit_version = True
    with pytest.raises(IntegrityError, match="non-null object version"):
        replicate_archive_to_s3(
            source, DESTINATION, manifest, s3_client=client, **options
        )
    assert all(row[0] != "GET" for row in server.requests)
    assert server.versions[server.current][1] == source.read_bytes()


def test_s3_replica_cli_uses_authenticated_catalog(
    tmp_path, endpoint, monkeypatch, capsys
):
    server, client = endpoint
    source, manifest, options, _ = _replica_inputs(tmp_path, encrypted=False)
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    main(
        [
            "replicate-archive-to-s3",
            str(source),
            DESTINATION,
            str(manifest),
            "--manifest-sha256",
            options["expected_manifest_sha256"],
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["version_id"] == server.current
    assert result["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
