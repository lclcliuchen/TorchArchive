"""Use the actual boto3 SDK with a loopback S3 object/manifest router."""

import hashlib
import json
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

import pytest
import torch

from torcharchive import (
    ArchiveError,
    IntegrityError,
    RemoteShardedArchiveReader,
    S3PublicationCancelled,
    S3PublicationConflict,
    publish_s3_shards,
    save_state_dict,
)
from torcharchive.cli import main
from torcharchive.shards import ShardedArchiveReader, split_archive
from test_s3_publish import Config, _S3Handler, boto3

_MIB = 1 << 20
_DESTINATION = "s3://synthetic-models/local%20checkpoint/model.tzm"
_POINTER = "/synthetic-models/local checkpoint/model.tzm"
_KEY = bytes(range(32))


class _Object:
    def __init__(self):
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
        self.versions[version] = (etag, data)
        self.current = version
        return version, etag

    @property
    def data(self):
        if self.current is None:
            return None
        return self.versions[self.current][1]


class _Handler(_S3Handler):
    def _query(self):
        return parse_qs(urlsplit(self.path).query, keep_blank_values=True)

    def _dispatch(self, operation):
        endpoint = self.server
        path = unquote(urlsplit(self.path).path)
        with endpoint.lock:
            item = endpoint.object(path)
            self.server = item
            start = len(item.requests)
            try:
                endpoint.before(path, self.command, item)
                operation()
                endpoint.after(path, self.command, item)
            finally:
                endpoint.events.extend(
                    (path, *request) for request in item.requests[start:]
                )
                self.server = endpoint

    def do_GET(self):
        def read():
            version = self._query().get("versionId", [self.server.current])[0]
            if version not in self.server.versions:
                self._error(404, "NoSuchKey")
            else:
                super(_Handler, self).do_GET()

        self._dispatch(read)

    def do_HEAD(self):
        self._dispatch(super().do_HEAD)

    def do_PUT(self):
        self._dispatch(super().do_PUT)

    def do_POST(self):
        self._dispatch(super().do_POST)

    def do_DELETE(self):
        self._dispatch(super().do_DELETE)


class _Endpoint(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.RLock()
        self.objects = {}
        self.events = []
        self.before = lambda *args: None
        self.after = lambda *args: None

    def object(self, path):
        return self.objects.setdefault(path, _Object())


@contextmanager
def _loopback():
    with _Endpoint() as server:
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        worker.start()
        client = boto3.client(
            "s3",
            endpoint_url=f"http://127.0.0.1:{server.server_port}",
            region_name="us-east-1",
            aws_access_key_id="synthetic",
            aws_secret_access_key="local-fixture-only",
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


@pytest.fixture
def loopback():
    with _loopback() as things:
        yield things


def _checkpoint(folder, *, key=None, fill=11, width=1024):
    folder.mkdir()
    values = {
        "left": torch.tensor([fill, 3], dtype=torch.float32),
        "large": torch.full((width,), fill, dtype=torch.uint8),
        "right": torch.tensor([0x7FC1, -32768], dtype=torch.int16).view(
            torch.bfloat16
        ),
    }
    archive, manifest = folder / "archive", folder / "model.tzm"
    save_state_dict(values, archive, encryption_key=key)
    split_archive(
        archive, manifest, max_shard_bytes=width, source_encryption_key=key
    )
    with ShardedArchiveReader(manifest, encryption_key=key) as reader:
        files = reader.shard_files
    assert len(files) == 3
    return manifest, files, values


def _keys(files):
    parent = _POINTER.rpartition("/")[0]
    return tuple(f"{parent}/{path.parent.name}/{path.name}" for path in files)


def _bits(value):
    return value.contiguous().reshape(-1).view(torch.uint8)


@pytest.mark.parametrize("encrypt", [False, True])
def test_publish_generation_before_manifest_and_reuse_idempotently(
    tmp_path, loopback, encrypt
):
    if encrypt:
        pytest.importorskip("torcharchive._aead")
    key = _KEY if encrypt else None
    server, client = loopback
    manifest, files, values = _checkpoint(tmp_path / "source", key=key)
    keys = _keys(files)
    result = publish_s3_shards(
        manifest, _DESTINATION, encryption_key=key, s3_client=client
    )
    assert not result.reused_manifest and result.reused_shards == 0
    assert result.manifest.parts == 1
    assert server.object(_POINTER).data == manifest.read_bytes()
    assert (
        result.manifest.sha256
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    for path, location, shard in zip(files, keys, result.shards):
        assert server.object(location).data == path.read_bytes()
        assert shard.version_id == server.object(location).current
        assert shard.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    commits = [event for event in server.events if event[1] == "PUT"]
    assert [event[0] for event in commits] == [*keys, _POINTER]
    assert all(event[2:4] == (None, "*") for event in commits)
    pointer_commit = server.events.index(commits[-1])
    for location in keys:
        assert any(
            event[:2] == (location, "GET")
            for event in server.events[:pointer_commit]
        )

    start = len(server.events)
    uri = (
        _DESTINATION
        + "?versionId="
        + quote(result.manifest.version_id, safe="")
    )
    with RemoteShardedArchiveReader(
        uri, s3=True, s3_client=client, encryption_key=key
    ) as reader:
        assert torch.equal(_bits(reader.read("right")), _bits(values["right"]))
    assert {event[0] for event in server.events[start:]} == {
        _POINTER,
        keys[-1],
    }

    start = len(server.events)
    reused = publish_s3_shards(
        manifest, _DESTINATION, encryption_key=key, s3_client=client
    )
    assert reused.reused_manifest and reused.reused_shards == 3
    assert reused.manifest.version_id == result.manifest.version_id
    assert [shard.version_id for shard in reused.shards] == [
        shard.version_id for shard in result.shards
    ]
    assert all(event[1] in ("HEAD", "GET") for event in server.events[start:])


def test_explicit_replacement_preserves_prior_generation(tmp_path, loopback):
    server, client = loopback
    old, older_files, old_values = _checkpoint(tmp_path / "old")
    new, newer_files, new_values = _checkpoint(tmp_path / "new", fill=23)
    prior = publish_s3_shards(old, _DESTINATION, s3_client=client)
    start = len(server.events)
    with pytest.raises(S3PublicationConflict, match="already exists"):
        publish_s3_shards(new, _DESTINATION, s3_client=client)
    with pytest.raises(
        S3PublicationConflict, match="destination condition failed"
    ):
        publish_s3_shards(
            new, _DESTINATION, if_match='"stale"', s3_client=client
        )
    assert {event[0] for event in server.events[start:]} == {_POINTER}

    replaced = publish_s3_shards(
        new, _DESTINATION, if_match=prior.manifest.etag, s3_client=client
    )
    assert replaced.manifest.version_id != prior.manifest.version_id
    assert server.object(_POINTER).data == new.read_bytes()
    assert all(
        server.object(location).data == path.read_bytes()
        for location, path in zip(_keys(older_files), older_files)
    )
    assert all(
        server.object(location).data == path.read_bytes()
        for location, path in zip(_keys(newer_files), newer_files)
    )
    with RemoteShardedArchiveReader(
        _DESTINATION
        + "?versionId="
        + quote(prior.manifest.version_id, safe=""),
        s3=True,
        s3_client=client,
    ) as historical:
        assert torch.equal(historical.read("left"), old_values["left"])
    with RemoteShardedArchiveReader(
        _DESTINATION, s3=True, s3_client=client
    ) as current:
        assert torch.equal(current.read("left"), new_values["left"])


def test_late_shard_readback_failure_keeps_old_manifest_and_retry_reuses_objects(
    tmp_path, loopback
):
    server, client = loopback
    old, _, _ = _checkpoint(tmp_path / "old")
    fresh, files, _ = _checkpoint(tmp_path / "new", fill=25)
    prior = publish_s3_shards(old, _DESTINATION, s3_client=client)
    last = server.object(_keys(files)[-1])
    last.bad_readback = True
    start = len(server.events)
    with pytest.raises(IntegrityError, match="readback did not verify"):
        publish_s3_shards(
            fresh, _DESTINATION, if_match=prior.manifest.etag, s3_client=client
        )
    assert server.object(_POINTER).current == prior.manifest.version_id
    assert server.object(_POINTER).data == old.read_bytes()
    assert not any(
        event[:2] == (_POINTER, "PUT") for event in server.events[start:]
    )
    assert all(
        server.object(key).data == path.read_bytes()
        for key, path in zip(_keys(files), files)
    )

    last.bad_readback = False
    start = len(server.events)
    good = publish_s3_shards(
        fresh, _DESTINATION, if_match=prior.manifest.etag, s3_client=client
    )
    assert good.reused_shards == 3 and not good.reused_manifest
    assert [
        event[0] for event in server.events[start:] if event[1] == "PUT"
    ] == [_POINTER]


@pytest.mark.parametrize("same_size", [False, True])
def test_conflicting_immutable_shard_is_never_replaced(
    tmp_path, loopback, same_size
):
    server, client = loopback
    manifest, files, _ = _checkpoint(tmp_path / "source")
    wrong = server.object(_keys(files)[1])
    original_version, _ = wrong.store(
        bytes(files[1].stat().st_size) if same_size else b"short"
    )
    with pytest.raises(
        S3PublicationConflict, match="different bytes|different length"
    ):
        publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert server.object(_POINTER).current is None
    assert wrong.current == original_version
    assert all(event[:2] != (_keys(files)[1], "PUT") for event in server.events)


@pytest.mark.parametrize("same_size", [False, True])
def test_late_local_shard_damage_never_updates_manifest(
    tmp_path, loopback, same_size
):
    server, client = loopback
    manifest, files, _ = _checkpoint(tmp_path / "source")
    data = files[-1].read_bytes()
    files[-1].write_bytes(
        data[:-1] + bytes((data[-1] ^ 1,)) if same_size else data[:-1]
    )
    with pytest.raises(IntegrityError, match="manifest size|failed SHA-256"):
        publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert server.object(_POINTER).current is None
    assert [event[0] for event in server.events if event[1] == "PUT"] == list(
        _keys(files)[:2]
    )
    files[-1].write_bytes(data)
    result = publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert result.reused_shards == 2


def test_concurrent_manifest_replacement_is_a_failed_cas(tmp_path, loopback):
    server, client = loopback
    old, _, _ = _checkpoint(tmp_path / "old")
    manifest, files, _ = _checkpoint(tmp_path / "source", fill=29)
    prior = publish_s3_shards(old, _DESTINATION, s3_client=client)
    competing = []

    def before(location, method, item):
        if location == _POINTER and method == "PUT" and not competing:
            competing.append(item.store(b"concurrent publisher's manifest"))

    server.before = before
    with pytest.raises(
        S3PublicationConflict, match="destination condition failed"
    ):
        publish_s3_shards(
            manifest,
            _DESTINATION,
            if_match=prior.manifest.etag,
            s3_client=client,
        )
    assert server.object(_POINTER).current == competing[0][0]
    assert server.object(_POINTER).data == b"concurrent publisher's manifest"
    assert all(
        server.object(key).data == path.read_bytes()
        for key, path in zip(_keys(files), files)
    )


@pytest.mark.parametrize("location", ["shard", "manifest"])
def test_identical_concurrent_create_can_be_verified_and_reused(
    tmp_path, loopback, location
):
    server, client = loopback
    manifest, files, _ = _checkpoint(tmp_path / "source")
    target = _keys(files)[1] if location == "shard" else _POINTER
    body = (
        files[1].read_bytes() if location == "shard" else manifest.read_bytes()
    )
    occurred = []

    def before(path, method, item):
        if path == target and method == "PUT" and not occurred:
            occurred.append(item.store(body))

    server.before = before
    result = publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert len(occurred) == 1
    assert result.reused_shards == (1 if location == "shard" else 0)
    assert result.reused_manifest == (location == "manifest")
    assert server.object(_POINTER).data == manifest.read_bytes()


@pytest.mark.parametrize("location", ["shard", "manifest"])
def test_unresolved_create_conflict_does_not_retry_a_write(
    tmp_path, loopback, location
):
    server, client = loopback
    manifest, files, _ = _checkpoint(tmp_path / "source")
    target = _keys(files)[0] if location == "shard" else _POINTER
    server.object(target).commit_conflict = True
    with pytest.raises(S3PublicationConflict, match="condition failed"):
        publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert sum(entry[:2] == (target, "PUT") for entry in server.events) == 1
    assert server.object(_POINTER).current is None


def test_manifest_byte_limit_precedes_s3_access(
    tmp_path, loopback, monkeypatch
):
    from torcharchive import s3_shards

    server, client = loopback
    manifest, _, _ = _checkpoint(tmp_path / "source")
    monkeypatch.setattr(s3_shards, "MAX_INDEX_BYTES", 16)
    with pytest.raises(
        ArchiveError, match="manifest exceeds its physical size"
    ):
        publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert not server.events


def test_generation_identity_checked_again_before_manifest_commit(
    tmp_path, loopback
):
    server, client = loopback
    manifest, files, _ = _checkpoint(tmp_path / "source")
    first, _, last = _keys(files)
    changed = []

    def after(path, method, item):
        if path == last and method == "GET" and not changed:
            changed.append(server.object(first).store(files[0].read_bytes()))

    server.after = after
    with pytest.raises(
        S3PublicationConflict, match="changed before publishing"
    ):
        publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert server.object(_POINTER).current is None
    assert changed


def test_lost_manifest_response_reconciles_on_explicit_retry(
    tmp_path, loopback
):
    server, client = loopback
    manifest, _, _ = _checkpoint(tmp_path / "source")
    pointer = server.object(_POINTER)
    pointer.lost_commit_response = True
    with pytest.raises(ArchiveError, match="could not confirm"):
        publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert pointer.data == manifest.read_bytes()
    version = pointer.current
    pointer.lost_commit_response = False
    result = publish_s3_shards(manifest, _DESTINATION, s3_client=client)
    assert result.reused_manifest and result.reused_shards == 3
    assert result.manifest.version_id == version


def test_multipart_shard_cancellation_aborts_then_safe_retry(
    tmp_path, loopback
):
    server, client = loopback
    manifest, files, _ = _checkpoint(tmp_path / "source", width=5 * _MIB + 79)
    large = server.object(_keys(files)[1])
    cancel = threading.Event()
    large.on_part = cancel.set
    with pytest.raises(S3PublicationCancelled):
        publish_s3_shards(
            manifest,
            _DESTINATION,
            multipart_threshold=5 * _MIB,
            part_size=5 * _MIB,
            s3_client=client,
            cancel=cancel,
        )
    assert large.current is None and not large.uploads
    assert any(item[0] == "ABORT" for item in large.requests)
    assert server.object(_POINTER).current is None
    result = publish_s3_shards(
        manifest,
        _DESTINATION,
        multipart_threshold=5 * _MIB,
        part_size=5 * _MIB,
        s3_client=client,
    )
    assert result.shards[1].parts == 2 and result.reused_shards == 1
    assert large.data == files[1].read_bytes()
    assert not large.uploads


@pytest.mark.parametrize(
    ("destination", "error"),
    [
        (_DESTINATION + "?versionId=prior", "cannot specify a version ID"),
        (
            "s3://synthetic-models/.torcharchive-shards-abcd1234/model.tzm",
            "inside a shard generation",
        ),
        ("s3://synthetic-models/bad/../model.tzm", "unambiguous"),
        (
            "s3://synthetic-models/" + "a" * 1024 + "/m.tzm",
            "exceeds 1024 bytes",
        ),
    ],
)
def test_destination_validation_precedes_s3_access(
    tmp_path, loopback, destination, error
):
    server, client = loopback
    source, _, _ = _checkpoint(tmp_path / "source")
    with pytest.raises(ValueError, match=error):
        publish_s3_shards(source, destination, s3_client=client)
    assert not server.events


def test_publication_cli_and_verify_cli_use_the_same_native_index(
    tmp_path, loopback, monkeypatch, capsys
):
    server, client = loopback
    source, _, _ = _checkpoint(tmp_path / "source")
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    assert main(["publish-s3-shards", str(source), _DESTINATION]) in (None, 0)
    payload = json.loads(capsys.readouterr().out)
    assert payload["manifest"]["version_id"] == server.object(_POINTER).current
    assert len(payload["shards"]) == 3 and payload["reused_shards"] == 0
    assert main(["verify-shards", _DESTINATION, "right", "--s3"]) in (None, 0)
    assert json.loads(capsys.readouterr().out) == {"verified": 1, "shards": 3}
