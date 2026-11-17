"""Exercise S3 conditional byte ranges through the SDK and a loopback server."""

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive._ranges import MAX_RANGE_BYTES
from torcharchive._s3 import S3RangeFile, _object_parameters
from torcharchive.cli import main

boto3 = pytest.importorskip("boto3")
Config = pytest.importorskip("botocore.config").Config
StreamingBody = pytest.importorskip("botocore.response").StreamingBody
Stubber = pytest.importorskip("botocore.stub").Stubber

_BUCKET = "example-archive"
_KEY = "folder/weights #1.tza"
_URI = f"s3://{_BUCKET}/folder/weights%20%231.tza"
_ETAG = '"initial-representation"'
_VERSION = "+snapshot="
_VERSIONED_URI = f"{_URI}?versionId=%2Bsnapshot%3D"


def _client(endpoint_url=None):
    return boto3.session.Session(
        aws_access_key_id="sample-access",
        aws_secret_access_key="sample-secret",
        region_name="us-east-1",
    ).client(
        "s3",
        endpoint_url=endpoint_url,
        config=Config(
            s3={"addressing_style": "path"},
            proxies={},
            retries={"total_max_attempts": 1},
        ),
    )


def _loopback(data):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            server.requests.append(("HEAD", self.path, None, None))
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", _ETAG)
            if "versionId" in parse_qs(urlsplit(self.path).query):
                self.send_header("x-amz-version-id", _VERSION)
            self.end_headers()

        def do_GET(self):
            version = parse_qs(urlsplit(self.path).query).get("versionId")
            requested = self.headers.get("Range")
            condition = self.headers.get("If-Match")
            server.requests.append(("GET", self.path, requested, condition))
            if condition != _ETAG or requested is None:
                self.send_response(412)
                self.end_headers()
                return
            start, end = map(int, requested.removeprefix("bytes=").split("-"))
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{end}/{len(data)}"
            )
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("ETag", _ETAG)
            if version:
                self.send_header("x-amz-version-id", _VERSION)
            self.end_headers()
            self.wfile.write(data[start : end + 1])

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    return server, thread


@pytest.fixture
def make_endpoint():
    pairs = []

    def open_archive(data):
        server, thread = _loopback(data)
        pairs.append((server, thread))
        return (
            _client(f"http://127.0.0.1:{server.server_port}"),
            server.requests,
        )

    yield open_archive
    for server, thread in pairs:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("workers", [1, 3])
def test_sdk_reads_versioned_archive_without_materializing_unselected_tensor(
    tmp_path, make_endpoint, workers
):
    path = tmp_path / "weights.tza"
    large = torch.zeros(2 * MAX_RANGE_BYTES + 29, dtype=torch.uint8)
    selected = torch.arange(21).reshape(3, 7)
    save_state_dict({"large": large, "selected": selected}, path)
    client, requests = make_endpoint(path.read_bytes())
    with ArchiveReader(
        _VERSIONED_URI, s3=True, s3_client=client, prefetch_workers=workers
    ) as reader:
        torch.testing.assert_close(reader["selected"], selected)
        large_info = reader.info("large")
        for method, _, byte_range, _ in requests:
            if method == "GET":
                start, end = map(
                    int, byte_range.removeprefix("bytes=").split("-")
                )
                assert (
                    end < large_info.offset
                    or start >= large_info.offset + large_info.stored_nbytes
                )
        reader.verify(["large"])
    client.close()
    assert requests[0][0] == "HEAD"
    assert [method for method, *_ in requests].count("HEAD") == 1
    for method, target, byte_range, condition in requests:
        assert urlsplit(target).path == f"/{_BUCKET}/folder/weights%20%231.tza"
        assert parse_qs(urlsplit(target).query) == {"versionId": [_VERSION]}
        if method == "GET":
            assert condition == _ETAG
            start, end = map(int, byte_range.removeprefix("bytes=").split("-"))
            assert 0 <= start <= end and end - start + 1 <= MAX_RANGE_BYTES


@pytest.mark.parametrize("workers", [1, 2])
def test_sdk_pins_discovered_version_before_fetching_archive_index(
    tmp_path, workers
):
    from test_s3_shards import _loopback as versioned_loopback

    path = f"/{_BUCKET}/{_KEY}"
    older, newer = tmp_path / "older.tza", tmp_path / "newer.tza"
    previous = torch.arange(15, dtype=torch.float32)
    current = previous + 100
    save_state_dict({"weight": previous}, older)
    save_state_dict({"weight": current}, newer)
    before, after = older.read_bytes(), newer.read_bytes()
    with versioned_loopback() as (server, client):
        old_version, old_etag = server.object(path).store(before)
        rotations = []

        def replace_after_head(key, method, obj):
            if key == path and method == "HEAD" and not rotations:
                rotations.append(obj.store(after))

        server.after = replace_after_head
        with ArchiveReader(
            _URI, s3=True, s3_client=client, prefetch_workers=workers
        ) as reader:
            reader.verify("weight")
            assert reader["weight"].equal(previous)
        ((new_version, new_etag),) = rotations
        assert server.events[0] == (path, "HEAD", old_version)
        assert server.events[1:] and all(
            row[:3] == (path, "GET", old_version) and row[-1] == old_etag
            for row in server.events[1:]
        )

        server.events.clear()
        with ArchiveReader(_URI, s3=True, s3_client=client) as reader:
            assert reader["weight"].equal(current)
        assert server.events[0] == (path, "HEAD", new_version)
        assert all(
            row[2] == new_version and row[-1] == new_etag
            for row in server.events[1:]
        )


@pytest.mark.parametrize("workers", [1, 2])
def test_archive_retries_short_s3_response_on_the_discovered_version(
    tmp_path, monkeypatch, workers
):
    from test_remote_shards import _endpoint

    source = tmp_path / "model.tza"
    expected = torch.arange(37, dtype=torch.int16)
    save_state_dict({"weight": expected}, source)
    with ArchiveReader(source) as local:
        offset = local.info("weight").offset
    span = f"bytes={offset}-{offset + expected.nbytes - 1}"
    with _endpoint(source, (), s3=True) as (origin, paths, _, faults, requests):
        client = _client(origin)
        get_object = client.get_object
        interrupted = []

        def truncate_once(**options):
            if options["Range"] != span or interrupted:
                return get_object(**options)
            interrupted.append(options["VersionId"])
            faults[paths[0]] = "truncate"
            try:
                return get_object(**options)
            finally:
                del faults[paths[0]]

        monkeypatch.setattr(client, "get_object", truncate_once)
        try:
            with ArchiveReader(
                "s3://" + paths[0].lstrip("/"),
                s3=True,
                s3_client=client,
                prefetch_workers=workers,
                max_range_retries=1,
            ) as archive:
                assert archive.load_state_dict()["weight"].equal(expected)
        finally:
            client.close()
    assert interrupted == ["version-0"]
    first, retry = [row for row in requests if row[2] == span]
    assert first[4] + 1 == retry[4] == expected.nbytes
    assert first[3] == retry[3]
    assert first[5] == retry[5] == "versionId=version-0"


def test_cli_can_repack_s3_to_a_local_verified_archive(
    tmp_path, make_endpoint, monkeypatch, capsys
):
    local = tmp_path / "source.tza"
    output = tmp_path / "output.tza"
    weights = {"x": torch.arange(12), "y": torch.ones(3)}
    save_state_dict(weights, local)
    client, requests = make_endpoint(local.read_bytes())
    endpoint_url = client.meta.endpoint_url
    client.close()
    monkeypatch.setattr(
        boto3, "client", lambda *args, **kwargs: _client(endpoint_url)
    )
    main(["list", "--s3", _URI, "--json"])
    assert '"x"' in capsys.readouterr().out
    main(["repack", "--s3", _URI, str(output), "y", "--compression", "zlib"])
    with ArchiveReader(output) as reader:
        assert list(reader) == ["y"]
        torch.testing.assert_close(reader["y"], weights["y"])
    assert all(not urlsplit(row[1]).query for row in requests)


def test_adjacent_remote_tensors_are_batched_without_reading_unselected_neighbors(
    tmp_path, make_endpoint
):
    path = tmp_path / "grouped.tza"
    state = {
        name: torch.arange(5, dtype=torch.int32)
        for name in ("x", "y", "z", "tail")
    }
    save_state_dict(state, path)
    client, requests = make_endpoint(path.read_bytes())
    with ArchiveReader(_URI, s3=True, s3_client=client) as reader:
        first = reader.info("x")
        last = reader.info("z")
        expected = (
            f"bytes={first.offset}-{last.offset + last.stored_nbytes - 1}"
        )
        before = len(requests)
        selected = reader.load_state_dict(["x", "y", "z"])
        assert list(selected) == ["x", "y", "z"]
        for name, tensor in selected.items():
            torch.testing.assert_close(tensor, state[name])
        assert [row[2] for row in requests[before:]] == [expected]

        before = len(requests)
        sparse = reader.load_state_dict(["z", "x"])
        assert list(sparse) == ["z", "x"]
        assert [row[2] for row in requests[before:]] == [
            f"bytes={info.offset}-{info.offset + info.stored_nbytes - 1}"
            for info in (last, first)
        ]
    client.close()


def test_can_decrypt_an_archive_through_the_same_s3_range_reader(
    tmp_path, make_endpoint
):
    pytest.importorskip("cryptography")
    path = tmp_path / "encrypted.tza"
    key = bytes(range(32))
    selected = torch.arange(150, dtype=torch.float32)
    save_state_dict({"x": selected}, path, encryption_key=key)
    client, requests = make_endpoint(path.read_bytes())
    with ArchiveReader(
        _URI, s3=True, s3_client=client, encryption_key=key
    ) as reader:
        torch.testing.assert_close(reader["x"], selected)
    client.close()
    assert requests[0][0] == "HEAD"
    assert all(row[3] == _ETAG for row in requests[1:])


def _initial(stub, *, length=12, etag=_ETAG):
    stub.add_response(
        "head_object",
        {
            "ContentLength": length,
            "ETag": etag,
            "ResponseMetadata": {"HTTPStatusCode": 200},
        },
        {"Bucket": _BUCKET, "Key": _KEY},
    )


def test_conditional_failure_does_not_advance_the_seek_cursor(monkeypatch):
    client = _client()
    closed = []
    monkeypatch.setattr(client, "close", lambda: closed.append(True))
    with Stubber(client) as stub:
        _initial(stub)
        stub.add_client_error(
            "get_object",
            service_error_code="PreconditionFailed",
            service_message="provider-specific details",
            http_status_code=412,
            expected_params={
                "Bucket": _BUCKET,
                "Key": _KEY,
                "IfMatch": _ETAG,
                "Range": "bytes=4-6",
            },
        )
        source = S3RangeFile(_URI, client=client)
        assert source.seek(4) == 4
        with pytest.raises(IntegrityError, match="changed"):
            source.read(3)
        assert source.tell() == 4
        source.close()
        assert not closed
        stub.assert_no_pending_responses()


def test_new_object_version_with_same_etag_cannot_change_the_snapshot():
    client = _client()
    with Stubber(client) as stub:
        stub.add_response(
            "head_object",
            {
                "ContentLength": 3,
                "ETag": _ETAG,
                "VersionId": "original",
                "ResponseMetadata": {"HTTPStatusCode": 200},
            },
            {"Bucket": _BUCKET, "Key": _KEY},
        )
        stream = io.BytesIO(b"abc")
        stub.add_response(
            "get_object",
            {
                "Body": StreamingBody(stream, 3),
                "ContentRange": "bytes 0-2/3",
                "ETag": _ETAG,
                "VersionId": "replacement",
                "ContentLength": 3,
                "ResponseMetadata": {"HTTPStatusCode": 206},
            },
            {
                "Bucket": _BUCKET,
                "Key": _KEY,
                "IfMatch": _ETAG,
                "Range": "bytes=0-2",
                "VersionId": "original",
            },
        )
        source = S3RangeFile(_URI, client=client)
        with pytest.raises(IntegrityError, match="object version"):
            source.read(3)
        assert stream.closed
        source.close()
    client.close()


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"ETag": '"replacement"'}, "changed"),
        ({"ContentRange": "bytes 1-3/12"}, "Content-Range"),
        ({"ContentLength": 4}, "response length"),
        ({"ContentEncoding": "gzip"}, "identity encoding"),
        ({"ResponseMetadata": {"HTTPStatusCode": 200}}, "206"),
        ({"ContentRange": "bytes 0-2/13"}, "changed"),
    ],
)
def test_rejects_inconsistent_partial_responses_and_closes_body(patch, message):
    client = _client()
    with Stubber(client) as stub:
        _initial(stub)
        stream = io.BytesIO(b"abc")
        response = {
            "Body": StreamingBody(stream, 3),
            "ContentRange": "bytes 0-2/12",
            "ETag": _ETAG,
            "ContentLength": 3,
            "ResponseMetadata": {"HTTPStatusCode": 206},
        }
        response.update(patch)
        stub.add_response(
            "get_object",
            response,
            {
                "Bucket": _BUCKET,
                "Key": _KEY,
                "IfMatch": _ETAG,
                "Range": "bytes=0-2",
            },
        )
        source = S3RangeFile(_URI, client=client)
        with pytest.raises(ArchiveError, match=message):
            source.read(3)
        assert stream.closed
        assert source.tell() == 0
        source.close()
        stub.assert_no_pending_responses()
    client.close()


@pytest.mark.parametrize("payload", [b"ab", b"abcd"])
def test_rejects_truncated_and_overlong_s3_bodies(payload):
    client = _client()
    with Stubber(client) as stub:
        _initial(stub)
        stream = io.BytesIO(payload)
        stub.add_response(
            "get_object",
            {
                "Body": StreamingBody(stream, 3),
                "ContentRange": "bytes 0-2/12",
                "ETag": _ETAG,
                "ContentLength": 3,
                "ResponseMetadata": {"HTTPStatusCode": 206},
            },
            {
                "Bucket": _BUCKET,
                "Key": _KEY,
                "IfMatch": _ETAG,
                "Range": "bytes=0-2",
            },
        )
        source = S3RangeFile(_URI, client=client)
        with pytest.raises(ArchiveError, match="body"):
            source.read(3)
        assert source.tell() == 0
        assert stream.closed
        source.close()
    client.close()


def test_weak_head_tag_fails_before_get_and_closes_owned_client(monkeypatch):
    client = _client()
    closed = []
    monkeypatch.setattr(client, "close", lambda: closed.append(True))
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    with Stubber(client) as stub:
        _initial(stub, etag='W/"weak"')
        with pytest.raises(ArchiveError, match="strong ETag"):
            S3RangeFile(_URI)
        assert closed == [True]
        stub.assert_no_pending_responses()


@pytest.mark.parametrize(
    "uri",
    [
        "https://example.org/weights",
        "s3://user@example-archive/key",
        "s3://example-archive:443/key",
        "s3://example-archive/",
        "s3://example-archive/space in key",
        "s3://example-archive/key#fragment",
        "s3://example-archive/%GG",
        "s3://example-archive/%FF",
        "s3://example-archive/key?versionId=",
        "s3://example-archive/key?versionId=one&versionId=two",
        "s3://example-archive/key?accessKey=fake",
    ],
)
def test_s3_archive_uri_validation(uri):
    with pytest.raises(ValueError):
        _object_parameters(uri)


def test_verified_rows_use_the_existing_versioned_s3_byte_ranges(
    tmp_path, make_endpoint
):
    from torcharchive.rows import TensorRowReader, build_row_index

    source, index = tmp_path / "source.tza", tmp_path / "source.tzr"
    tensor = torch.arange(1024 * 256, dtype=torch.int32).reshape(256, 1024)
    save_state_dict({"rows": tensor}, source)
    page_bytes = 64 << 10
    anchor = build_row_index(source, index, page_bytes=page_bytes)
    client, logged = make_endpoint(source.read_bytes())
    try:
        with ArchiveReader(
            _VERSIONED_URI, s3=True, s3_client=client
        ) as archive:
            rows = TensorRowReader(archive, index, expected_sha256=anchor)
            begin = len(logged)
            torch.testing.assert_close(
                rows.read_rows("rows", 20, 21), tensor[20:21]
            )
            [(method, path, byte_range, condition)] = logged[begin:]
            page_start = archive.info("rows").offset + page_bytes
            assert method == "GET"
            assert (
                byte_range
                == f"bytes={page_start}-{page_start + page_bytes - 1}"
            )
            assert condition == _ETAG
            assert parse_qs(urlsplit(path).query) == {"versionId": [_VERSION]}
    finally:
        client.close()


def test_structured_checkpoint_uses_versioned_s3_ranges_for_typed_selection(
    tmp_path, make_endpoint
):
    from torcharchive import TorchCheckpointReader, save_torch_checkpoint

    source = tmp_path / "training.tza"
    model = torch.arange(64).reshape(8, 8)
    save_torch_checkpoint(
        {
            "model": {0: [model, model]},
            "optimizer": torch.zeros(2 << 20, dtype=torch.uint8),
        },
        source,
    )
    client, logged = make_endpoint(source.read_bytes())
    with ArchiveReader(source) as local:
        info = local.info("storage/0")
    try:
        with TorchCheckpointReader(
            _VERSIONED_URI, s3=True, s3_client=client
        ) as reader:
            begin = len(logged)
            first, repeated = reader.read_many(
                [("model", 0, 0), ("model", 0, 1)]
            )
            assert first is repeated
            torch.testing.assert_close(first, model, rtol=0, atol=0)
            [(method, path, byte_range, condition)] = logged[begin:]
            assert method == "GET"
            assert (
                byte_range
                == f"bytes={info.offset}-{info.offset + info.stored_nbytes - 1}"
            )
            assert condition == _ETAG
            assert parse_qs(urlsplit(path).query) == {"versionId": [_VERSION]}
    finally:
        client.close()


def test_open_versioned_s3_reader_exports_verified_safetensors_stream(
    tmp_path, make_endpoint
):
    from torcharchive import export_safetensors_stream

    safe_torch = pytest.importorskip("safetensors.torch")
    path = tmp_path / "weights.tza"
    selected = torch.arange(47, dtype=torch.float64)
    save_state_dict({"unused": torch.ones(257), "weight": selected}, path)
    client, requests = make_endpoint(path.read_bytes())
    with ArchiveReader(_VERSIONED_URI, s3=True, s3_client=client) as reader:
        info = reader.info("weight")
        requests.clear()
        target = io.BytesIO()
        export_safetensors_stream(reader, target, names="weight")
        assert safe_torch.load(target.getvalue())["weight"].equal(selected)
        assert len(requests) == 2
        for method, route, span, condition in requests:
            assert method == "GET" and condition == _ETAG
            assert parse_qs(urlsplit(route).query) == {"versionId": [_VERSION]}
            assert (
                span == f"bytes={info.offset}-{info.offset + info.nbytes - 1}"
            )
