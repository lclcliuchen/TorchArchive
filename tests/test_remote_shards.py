import hashlib
import json
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
import torch

from torcharchive import ArchiveError, ArchiveReader, IntegrityError
from torcharchive.archive import CHUNK_BYTES, save_state_dict
from torcharchive.remote_shards import RemoteShardedArchiveReader
from torcharchive.shards import ShardedArchiveReader, split_archive

_KEY = bytes(range(32))
_WIDTH = CHUNK_BYTES + 77


class _Model(torch.nn.Module):
    def __init__(self, *, device="cpu"):
        super().__init__()
        self.register_buffer(
            "left", torch.ones(32, dtype=torch.float32, device=device)
        )
        self.register_buffer("scalar", torch.tensor(4, device=device))
        self.register_buffer(
            "big", torch.zeros(_WIDTH, dtype=torch.uint8, device=device)
        )
        self.register_buffer(
            "right", torch.arange(10, dtype=torch.int16, device=device)
        )


def _fixture(folder, key=None):
    model = _Model()
    values = model.state_dict()
    values["left"].mul_(11)
    values["big"].fill_(73)
    values["right"].mul_(3)
    path = folder / "source"
    manifest = folder / "model.tzm"
    save_state_dict(values, path, encryption_key=key)
    split_archive(
        path, manifest, max_shard_bytes=_WIDTH, source_encryption_key=key
    )
    with ShardedArchiveReader(manifest, encryption_key=key) as reader:
        files = reader.shard_files
    assert len(files) == 3
    return manifest, files, values


@contextmanager
def _endpoint(manifest, files, *, s3=False):
    prefix = "/private-bucket/checkpoints" if s3 else "/checkpoints"
    paths = [f"{prefix}/{manifest.name}"]
    paths.extend(f"{prefix}/{path.parent.name}/{path.name}" for path in files)
    data = {
        target: path.read_bytes()
        for target, path in zip(paths, (manifest, *files))
    }
    tags = {
        target: f'"{hashlib.sha256(payload).hexdigest()}"'
        for target, payload in data.items()
    }
    versions = {
        target: f"version-{number}" for number, target in enumerate(paths)
    }
    faults = {}
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_HEAD(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            requests.append((self.command, path, None, None, 0, parsed.query))
            if path not in data:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data[path])))
            self.send_header("ETag", tags[path])
            self.send_header("x-amz-version-id", versions[path])
            self.end_headers()

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            span = self.headers.get("Range")
            condition = self.headers.get("If-Match")
            if (
                path not in data
                or span is None
                or (s3 and condition != tags[path])
            ):
                requests.append(
                    (self.command, path, span, condition, 0, parsed.query)
                )
                self.send_error(404)
                return
            if condition is not None and faults.get(path) == "revision":
                requests.append(
                    (self.command, path, span, condition, 0, parsed.query)
                )
                self.send_error(412)
                return
            if s3 and path == paths[0]:
                assert parse_qs(parsed.query)["versionId"] == [versions[path]]
            payload = data[path]
            start, end = map(int, span.removeprefix("bytes=").split("-"))
            if end >= len(payload):
                self.send_error(416)
                return
            chunk = payload[start : end + 1]
            fault = faults.get(path)
            if fault == ("truncate-once", span):
                del faults[path]
                chunk = chunk[:-1]
            elif fault == "truncate" and len(chunk) > 1:
                chunk = chunk[:-1]
            requests.append(
                (self.command, path, span, condition, len(chunk), parsed.query)
            )
            self.send_response(206)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header(
                "Content-Range", f"bytes {start}-{end}/{len(payload)}"
            )
            self.send_header("ETag", tags[path])
            self.send_header("x-amz-version-id", versions[path])
            self.end_headers()
            self.wfile.write(chunk)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    runner = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    runner.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    try:
        yield origin, paths, data, faults, requests
    finally:
        server.shutdown()
        server.server_close()
        runner.join()


def test_http_manifest_and_accessed_shards_only(tmp_path):
    manifest, files, expected = _fixture(tmp_path)
    with _endpoint(manifest, files) as (origin, paths, objects, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0] + "?selection=fixture", http=True
        ) as reader:
            assert list(reader) == list(expected)
            assert reader.info("big").nbytes == _WIDTH
            assert {item[1] for item in requests} == {paths[0]}
            assert all("?" not in shard for shard in reader.shard_files)
            actual = reader.load_state_dict(["left", "scalar"])
            assert all(
                torch.equal(value, expected[name])
                for name, value in actual.items()
            )
            assert reader.state_metadata == expected._metadata
            position = len(requests)
            assert torch.equal(reader.read("left"), expected["left"])
            assert len(requests) == position
            assert (
                b"".join(reader.iter_bytes("big", chunk_bytes=1221))
                == expected["big"].numpy().tobytes()
            )
            assert {item[1] for item in requests} == set(paths[:3])
            for path in paths[:3]:
                assert (
                    sum(row[4] for row in requests if row[1] == path)
                    == len(objects[path]) + 1
                )
                reads = [row for row in requests if row[1] == path]
                assert reads[0][2] == "bytes=0-0" and reads[0][3] is None
                assert all(row[3] == reads[1][3] for row in reads[1:])
                assert all(row[4] <= CHUNK_BYTES for row in reads)
            assert all(
                (
                    row[5] == "selection=fixture"
                    if row[1] == paths[0]
                    else not row[5]
                )
                for row in requests
            )
        with pytest.raises(ValueError, match="closed"):
            reader.read("left")


@pytest.mark.parametrize("range_only", [False, True])
def test_remote_shards_retry_an_interrupted_body_on_the_same_snapshot(
    tmp_path, range_only
):
    manifest, files, values = _fixture(tmp_path)
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with ArchiveReader(files[1]) as shard:
        info = shard.info("big")
    if range_only:
        start, stop = info.offset + CHUNK_BYTES, info.offset + info.nbytes - 1
    else:
        start, stop = CHUNK_BYTES, files[1].stat().st_size - 1
    span = f"bytes={start}-{stop}"
    with _endpoint(manifest, files) as (origin, paths, _, faults, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            spool_memory_bytes=0,
            range_only=range_only,
            expected_manifest_sha256=pin,
            max_range_retries=1,
        ) as reader:
            requests.clear()
            faults[paths[2]] = ("truncate-once", span)
            actual = reader["big"]
            assert actual.equal(values["big"])
            assert {row[1] for row in requests} == {paths[2]}
            first, retry = [row for row in requests if row[2] == span]
            assert first[3] == retry[3]
            assert first[4] == stop - start
            assert retry[4] == stop - start + 1


@pytest.mark.parametrize("fault", ["revision", "truncate", "digest"])
def test_failed_remote_shard_leaves_module_unchanged_and_retry_succeeds(
    tmp_path, fault
):
    manifest, files, expected = _fixture(tmp_path)
    target = _Model()
    before = {
        name: value.clone() for name, value in target.state_dict().items()
    }
    with _endpoint(manifest, files) as (
        origin,
        paths,
        objects,
        faults,
        requests,
    ):
        with RemoteShardedArchiveReader(
            origin + paths[0], http=True, spool_memory_bytes=0
        ) as reader:
            later = paths[3]
            old = objects[later]
            if fault == "digest":
                objects[later] = old[:-1] + bytes((old[-1] ^ 1,))
            else:
                faults[later] = fault
            with pytest.raises(ArchiveError):
                reader.load_into_module(target, names=["left", "right"])
            assert all(
                torch.equal(tensor, before[name])
                for name, tensor in target.state_dict().items()
            )
            assert paths[2] not in {row[1] for row in requests}
            faults.pop(later, None)
            objects[later] = old
            assert (
                reader.load_into_module(target, names=["left", "right"])
                is target
            )
            assert torch.equal(target.left, expected["left"])
            assert torch.equal(target.right, expected["right"])
            assert torch.equal(target.big, before["big"])


def test_encrypted_remote_hydration_checks_key_and_materializes_only_selected(
    tmp_path,
):
    pytest.importorskip("torcharchive._aead")
    manifest, files, expected = _fixture(tmp_path, _KEY)
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        url = origin + paths[0]
        with pytest.raises(IntegrityError, match="authentication"):
            RemoteShardedArchiveReader(
                url, http=True, encryption_key=bytes(reversed(_KEY))
            )
        with pytest.raises(ArchiveError, match="matching key"):
            RemoteShardedArchiveReader(url, http=True)
        assert {row[1] for row in requests} == {paths[0]}
        with RemoteShardedArchiveReader(
            url, http=True, encryption_key=_KEY
        ) as reader:
            target = _Model(device="meta")
            reader.load_into_module(
                target, names=["left", "scalar"], device="cpu", decode_workers=2
            )
            assert torch.equal(target.left, expected["left"])
            assert torch.equal(target.scalar, expected["scalar"])
            assert target.big.is_meta and target.right.is_meta
        assert {row[1] for row in requests} == {paths[0], paths[1]}


def test_http_limit_and_manifest_validation_precede_shard_download(tmp_path):
    manifest, files, _ = _fixture(tmp_path)
    with _endpoint(manifest, files) as (origin, paths, objects, _, requests):
        reader = RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            max_shard_bytes=files[0].stat().st_size,
        )
        with reader:
            assert reader.read("left").sum() == 352
            with pytest.raises(ArchiveError, match="configured byte limit"):
                reader.read("big")
            assert paths[2] not in {row[1] for row in requests}

    metadata = json.loads(manifest.read_text())
    for field, value, message in (
        ("directory", "../outside", "Unsafe shard directory"),
        ("file", "../outside.tza", "names must match"),
    ):
        altered = json.loads(json.dumps(metadata))
        if field == "directory":
            altered[field] = value
        else:
            altered["shards"][0][field] = value
        manifest.write_text(json.dumps(altered))
        with _endpoint(manifest, files) as (origin, paths, _, _, requests):
            with pytest.raises(ArchiveError, match=message):
                RemoteShardedArchiveReader(origin + paths[0], http=True)
            assert {row[1] for row in requests} == {paths[0]}


def test_remote_size_and_inner_index_agree_with_manifest(tmp_path):
    manifest, files, _ = _fixture(tmp_path)
    with _endpoint(manifest, files) as (origin, paths, data, _, requests):
        old = data[paths[1]]
        data[paths[1]] = old[:-1]
        with RemoteShardedArchiveReader(origin + paths[0], http=True) as reader:
            with pytest.raises(IntegrityError, match="manifest size"):
                reader.verify("left")
        assert [row[4] for row in requests if row[1] == paths[1]] == [1]

    metadata = json.loads(manifest.read_text())
    metadata["shards"][0]["tensors"][0]["dtype"] = "int32"
    manifest.write_text(json.dumps(metadata))
    with _endpoint(manifest, files) as (origin, paths, _, _, _):
        with RemoteShardedArchiveReader(origin + paths[0], http=True) as reader:
            with pytest.raises(
                IntegrityError, match="disagrees with its manifest"
            ):
                reader.verify("left")


def test_bounded_nested_streams_and_spool_cleanup(tmp_path, monkeypatch):
    from torcharchive import remote_shards

    manifest, files, values = _fixture(tmp_path)
    stage = remote_shards.tempfile.TemporaryFile
    handles = []

    def track(*args, **kwargs):
        file = stage(*args, **kwargs)
        handles.append(file)
        return file

    monkeypatch.setattr(remote_shards.tempfile, "TemporaryFile", track)
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0], http=True, spool_memory_bytes=0
        ) as reader:
            with reader._open(reader.info("left").shard):
                big = reader.iter_bytes("big", chunk_bytes=13)
                assert next(big) == bytes([73]) * 13
                with pytest.raises(ArchiveError, match="At most two"):
                    reader.read("right")
                assert paths[3] not in {row[1] for row in requests}
                assert torch.equal(reader.read("left"), values["left"])
                assert next(big) == bytes([73]) * 13
                big.close()
            assert torch.equal(reader.read("right"), values["right"])
            assert len(handles) == 3
        assert all(handle.closed for handle in handles)


@pytest.mark.parametrize("owned", [False, True])
def test_s3_uses_manifest_and_independently_discovered_shard_versions(
    tmp_path, monkeypatch, owned
):
    boto3 = pytest.importorskip("boto3")
    from botocore.config import Config

    from torcharchive import remote_shards

    manifest, files, expected = _fixture(tmp_path)
    with _endpoint(manifest, files, s3=True) as (
        origin,
        paths,
        objects,
        _,
        requests,
    ):
        client = boto3.client(
            "s3",
            endpoint_url=origin,
            region_name="us-east-1",
            aws_access_key_id="fixture",
            aws_secret_access_key="synthetic-test-only",
            config=Config(s3={"addressing_style": "path"}),
        )
        closed = []
        close_client = client.close

        def close():
            closed.append(True)
            close_client()

        monkeypatch.setattr(client, "close", close)
        if owned:
            monkeypatch.setattr(
                remote_shards,
                "_open_s3_client",
                lambda *args: (client, None, None),
            )
        try:
            uri = (
                "s3://private-bucket/checkpoints/model.tzm?versionId=version-0"
            )
            with RemoteShardedArchiveReader(
                uri, s3=True, s3_client=None if owned else client
            ) as reader:
                reader.verify("right")
                assert torch.equal(reader.read("right"), expected["right"])
                assert {item[1] for item in requests} == {paths[0], paths[3]}
                assert all(
                    (
                        item[5] == "versionId=version-0"
                        if item[1] == paths[0]
                        else item[5]
                        == ("versionId=version-3" if item[0] == "GET" else "")
                    )
                    for item in requests
                )
                assert sum(
                    item[4] for item in requests if item[1] == paths[3]
                ) == len(objects[paths[3]])
            assert [item[1] for item in requests if item[0] == "HEAD"] == [
                paths[0],
                paths[3],
            ]
            reader.close()
            assert len(closed) == int(owned)
        finally:
            client.close()


@pytest.mark.parametrize("retry", [False, True])
def test_verify_shards_cli_uses_only_requested_remote_shard(tmp_path, retry):
    manifest, files, _ = _fixture(tmp_path)
    with _endpoint(manifest, files) as (origin, paths, _, faults, requests):
        span = f"bytes=0-{files[-1].stat().st_size - 1}"
        if retry:
            faults[paths[-1]] = ("truncate-once", span)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "torcharchive",
                "verify-shards",
                origin + paths[0],
                "right",
                "--http",
                "--timeout",
                "3",
                "--max-range-retries",
                str(int(retry)),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert json.loads(completed.stdout) == {"verified": 1, "shards": 3}
        assert {row[1] for row in requests} == {paths[0], paths[3]}
        assert (
            len(
                [
                    row
                    for row in requests
                    if row[1] == paths[-1] and row[2] == span
                ]
            )
            == 1 + retry
        )


@pytest.mark.parametrize(
    ("url", "kwargs", "message"),
    [
        ("http://example.test/manifest.tzm", {}, "Choose either HTTP or S3"),
        (
            "http://example.test/manifest.tzm",
            {"http": True, "s3": True},
            "Choose either HTTP or S3",
        ),
        (
            "http://example.test/manifest.tzm",
            {"http": True, "s3_client": object()},
            "requires S3",
        ),
        (
            "http://example.test/a/../manifest.tzm",
            {"http": True},
            "unambiguous",
        ),
        (
            "http://example.test/test%2fpath/manifest.tzm",
            {"http": True},
            "unambiguous",
        ),
        (
            "http://example.test/%FF/manifest.tzm",
            {"http": True},
            "Invalid UTF-8",
        ),
        ("s3://private-bucket/foo/../index.tzm", {"s3": True}, "unambiguous"),
        (
            "http://example.test/index.tzm",
            {"http": True, "max_shard_bytes": 1 << 63},
            "file length",
        ),
        (
            "http://example.test/index.tzm",
            {"http": True, "spool_memory_bytes": (64 << 20) + 1},
            "spool memory",
        ),
        (
            "http://example.test/index.tzm",
            {"http": True, "max_range_retries": -1},
            "nonnegative integer",
        ),
    ],
)
def test_invalid_configuration_rejected_without_requests(url, kwargs, message):
    with pytest.raises(ValueError, match=message):
        RemoteShardedArchiveReader(url, **kwargs)


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("compression", ["raw", "preserve"])
def test_split_cli_streams_only_selected_remote_shard(
    tmp_path, retry, compression
):
    from torcharchive.cli import main

    original, files, values = _fixture(tmp_path)
    destination = tmp_path / "reshard.tzm"
    anchor = hashlib.sha256(original.read_bytes()).hexdigest()
    with ArchiveReader(files[-1]) as source:
        info = source.info("right")
    span = f"bytes={info.offset}-{info.offset + info.stored_nbytes - 1}"
    with _endpoint(original, files) as (origin, paths, data, faults, requests):
        if retry:
            faults[paths[-1]] = ("truncate-once", span)
        result = main(
            [
                "split-archive",
                origin + paths[0],
                str(destination),
                "right",
                "--source-shards",
                "--http",
                "--range-only",
                "--manifest-sha256",
                anchor,
                "--max-shard-bytes",
                "128",
                "--compression",
                compression,
                "--max-range-retries",
                str(int(retry)),
            ]
        )
        assert result in (None, 0)
        assert {record[1] for record in requests} == {paths[0], paths[-1]}
        assert sum(item[4] for item in requests) < sum(map(len, data.values()))
        assert (
            len(
                [
                    row
                    for row in requests
                    if row[1] == paths[-1] and row[2] == span
                ]
            )
            == 1 + retry
        )
    with ShardedArchiveReader(destination) as reader:
        assert list(reader) == ["right"]
        assert torch.equal(reader["right"], values["right"])
