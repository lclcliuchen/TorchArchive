"""Exercise conditional PUT and multipart APIs with a loopback S3 endpoint."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlsplit

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    S3PublicationCancelled,
    publish_s3_archive,
    save_state_dict,
)
from tensorizer._ranges import MAX_RANGE_BYTES
from tensorizer._s3_publish import _FileSlice
from tensorizer.cli import main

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
        headers = {"ETag": etag, "x-amz-version-id": version}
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
        pytest.importorskip("tensorizer._aead")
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
from tensorizer import ArchiveError, publish_s3_archive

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
