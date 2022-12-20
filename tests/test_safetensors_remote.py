import hashlib
import json
import re
import struct
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    RemoteSafetensorsIndexReader,
    SafetensorsShardIdentity,
    import_safetensors_index,
)
from tensorizer.cli import main


@dataclass
class _Object:
    data: bytes
    etag: str
    version: str


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _get_object(self, bounds):
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)
        self.server.requests.append(
            (
                self.command,
                path,
                bounds,
                parsed.query,
                self.headers.get("If-Match"),
            )
        )
        name = path.removeprefix("/fixture-bucket").removeprefix("/checkpoint/")
        item = self.server.objects.get(name)
        version = parse_qs(parsed.query).get("versionId", [None])[0]
        if item is None or (version is not None and version != item.version):
            self.send_error(404)
            return None
        if self.headers.get("If-Match") not in (None, item.etag):
            self.send_error(412)
            return None
        return item

    def _headers(self, item, status, size, content_range=None):
        self.send_response(status)
        self.send_header("Content-Length", str(size))
        self.send_header("ETag", item.etag)
        if self.path.startswith("/fixture-bucket/"):
            self.send_header("x-amz-version-id", item.version)
        if content_range is not None:
            self.send_header("Content-Range", content_range)
        self.end_headers()

    def do_HEAD(self):
        item = self._get_object(None)
        if item is not None:
            self._headers(item, 200, len(item.data))

    def do_GET(self):
        match = re.fullmatch(
            r"bytes=(\d+)-(\d+)", self.headers.get("Range", "")
        )
        if match is None:
            self.send_error(400)
            return
        start, stop = map(int, match.groups())
        item = self._get_object((start, stop))
        if item is None:
            return
        if not 0 <= start <= stop < len(item.data):
            self.send_error(416)
            return
        self.server.before_body(unquote(urlsplit(self.path).path), start, stop)
        self._headers(
            item,
            206,
            stop - start + 1,
            f"bytes {start}-{stop}/{len(item.data)}",
        )
        self.wfile.write(item.data[start : stop + 1])


@pytest.fixture
def storage_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        server.requests = []
        server.objects = {}
        server.before_body = lambda *args: None
        server.url = f"http://127.0.0.1:{server.server_port}"
        server.index = f"{server.url}/checkpoint/model.safetensors.index.json?index-token=only-index"
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


INDEX_NAME = "model.safetensors.index.json"
FIRST = "weights/one.safetensors"
SECOND = "weights/two.safetensors"
THIRD = "weights/three.safetensors"


def _index(server, mapping, metadata=None):
    raw = json.dumps(
        {"weight_map": mapping, "metadata": metadata or {}}
    ).encode()
    server.objects[INDEX_NAME] = _Object(raw, '"manifest-etag"', "manifest-v1")
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def official_checkpoint(storage_server, tmp_path):
    safe_torch = pytest.importorskip("safetensors.torch")
    model = torch.nn.Linear(3, 4)
    expected = {
        "weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "bias": torch.arange(4, dtype=torch.float32),
        "auxiliary": torch.arange(7, dtype=torch.bfloat16),
        "untouched.large": torch.zeros(1 << 20, dtype=torch.uint8),
        "unused.other-shard": torch.ones(1 << 20, dtype=torch.uint8),
    }
    weight_map = {}
    for ordinal, (member, names) in enumerate(
        (
            (FIRST, ["weight", "untouched.large", "bias"]),
            (SECOND, ["auxiliary"]),
            (THIRD, ["unused.other-shard"]),
        ),
        1,
    ):
        path = tmp_path / member
        path.parent.mkdir(exist_ok=True)
        safe_torch.save_file(
            {name: expected[name] for name in names},
            path,
            metadata={"format": "pt"},
        )
        storage_server.objects[member] = _Object(
            path.read_bytes(), f'"shard-{ordinal}"', f"shard-version-{ordinal}"
        )
        for name in names:
            weight_map[name] = member
    anchor = _index(
        storage_server,
        weight_map,
        {
            "total_size": sum(tensor.nbytes for tensor in expected.values()),
            "publisher": "fixture",
        },
    )
    (tmp_path / INDEX_NAME).write_bytes(storage_server.objects[INDEX_NAME].data)
    return expected, model, anchor


def _extent(data, name):
    (length,) = struct.unpack_from("<Q", data)
    prefix = 8 + length
    start, stop = json.loads(data[8:prefix])[name]["data_offsets"]
    return prefix + start, prefix + stop


def _header_digest(data):
    (length,) = struct.unpack_from("<Q", data)
    return hashlib.sha256(data[: 8 + length]).hexdigest()


def _parts(server, member):
    return [
        (start, stop, query, condition)
        for method, path, bounds, query, condition in server.requests
        if method == "GET"
        and path.endswith(f"/checkpoint/{member}")
        and bounds is not None
        for start, stop in (bounds,)
    ]


def test_http_uses_selected_weight_ranges_and_model_state_dict(
    official_checkpoint, storage_server, tmp_path
):
    expected, model, anchor = official_checkpoint
    selection = ["auxiliary", "bias", "weight"]
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, expected_index_sha256=anchor
    ) as archive:
        state = archive.load_state_dict(selection)
        assert list(state) == selection
        for name in selection:
            torch.testing.assert_close(
                state[name], expected[name], rtol=0, atol=0
            )
        outcome = model.load_state_dict(
            {name: state[name] for name in ("weight", "bias")}
        )
        assert not outcome.missing_keys and not outcome.unexpected_keys
        torch.testing.assert_close(
            model(torch.ones(3)), expected["weight"].sum(1) + expected["bias"]
        )
        untouched_start, untouched_stop = _extent(
            storage_server.objects[FIRST].data, "untouched.large"
        )
        assert not any(
            start < untouched_stop and stop >= untouched_start
            for start, stop, *_ in _parts(storage_server, FIRST)
        )
        for member in (FIRST, SECOND):
            assert all(
                not query for _, _, query, _ in _parts(storage_server, member)
            )
        assert not _parts(storage_server, THIRD)
    assert all(
        "index-token" not in query
        for _, path, _, query, _ in storage_server.requests
        if not path.endswith(INDEX_NAME)
    )

    local, remote = tmp_path / "local.tza", tmp_path / "remote.tza"
    import_safetensors_index(
        tmp_path / INDEX_NAME,
        local,
        names=selection,
        expected_index_sha256=anchor,
    )
    main(
        [
            "import-safetensors-index",
            storage_server.index,
            str(remote),
            *selection,
            "--http",
            "--index-sha256",
            anchor,
        ]
    )
    assert local.read_bytes() == remote.read_bytes()
    with ArchiveReader(remote) as restored:
        assert list(restored) == selection
        assert restored.state_metadata["__tensorizer_safetensors__"][
            "strings"
        ] == {
            "format": "pt",
            "publisher": "fixture",
        }


def test_versioned_s3_and_trusted_digests_are_checked(
    official_checkpoint, storage_server
):
    boto3 = pytest.importorskip("boto3")
    config = pytest.importorskip("botocore.config")
    expected, _, anchor = official_checkpoint
    client = boto3.session.Session(
        aws_access_key_id="fixture-only",
        aws_secret_access_key="fixture-only",
        region_name="us-east-1",
    ).client(
        "s3",
        endpoint_url=storage_server.url,
        config=config.Config(
            s3={"addressing_style": "path"},
            proxies={},
            retries={"total_max_attempts": 1},
        ),
    )
    uri = f"s3://fixture-bucket/checkpoint/{INDEX_NAME}?versionId=manifest-v1"
    identities = {
        FIRST: SafetensorsShardIdentity(
            '"shard-1"',
            "shard-version-1",
            _header_digest(storage_server.objects[FIRST].data),
        ),
        SECOND: SafetensorsShardIdentity('"shard-2"'),
    }
    digests = {
        name: hashlib.sha256(
            expected[name].reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        for name in ("weight", "auxiliary")
    }
    try:
        with RemoteSafetensorsIndexReader(
            uri,
            s3=True,
            s3_client=client,
            expected_index_sha256=anchor,
            shard_identities=identities,
            tensor_sha256=digests,
        ) as archive:
            state = archive.load_state_dict(["auxiliary", "weight"])
            assert list(state) == ["auxiliary", "weight"]
            for name in state:
                torch.testing.assert_close(
                    state[name], expected[name], rtol=0, atol=0
                )
            for number, member in enumerate((FIRST, SECOND), 1):
                assert _parts(storage_server, member)
                for _, _, query, condition in _parts(storage_server, member):
                    assert parse_qs(query) == {
                        "versionId": [f"shard-version-{number}"]
                    }
                    assert condition == f'"shard-{number}"'
            before = len(storage_server.requests)
            with pytest.raises(
                IntegrityError, match="cover every selected tensor"
            ):
                archive.read("unused.other-shard")
            assert len(storage_server.requests) == before
    finally:
        client.close()


def test_mutation_after_admission_and_bad_checksum_preserve_existing_target(
    official_checkpoint, storage_server, tmp_path
):
    expected, _, anchor = official_checkpoint
    destination = tmp_path / "keep.tza"
    destination.write_bytes(b"previous destination")
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True
    ) as reader:
        torch.testing.assert_close(reader.read("weight"), expected["weight"])
        original = storage_server.objects[FIRST]
        storage_server.objects[FIRST] = _Object(
            original.data, '"updated-etag"', original.version
        )
        with pytest.raises(
            IntegrityError, match="changed from its expected identity"
        ):
            reader.write_archive(destination, names=["weight"])
        assert destination.read_bytes() == b"previous destination"

    start, _ = _extent(original.data, "weight")
    corrupt = bytearray(original.data)
    corrupt[start] ^= 1
    storage_server.objects[FIRST] = _Object(
        bytes(corrupt), original.etag, original.version
    )
    checksum = hashlib.sha256(expected["weight"].numpy().tobytes()).hexdigest()
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        expected_index_sha256=anchor,
        tensor_sha256={"weight": checksum},
    ) as reader:
        with pytest.raises(IntegrityError, match="weight.*SHA-256"):
            reader.read("weight")
        with pytest.raises(IntegrityError, match="weight.*SHA-256"):
            reader.write_archive(destination, names=["weight"])
    assert destination.read_bytes() == b"previous destination"
    assert not list(tmp_path.glob(".tensorizer-*"))


def test_late_mutation_aborts_conversion_after_streaming_earlier_shard(
    official_checkpoint, storage_server, tmp_path
):
    _, _, anchor = official_checkpoint
    destination = tmp_path / "existing.tza"
    destination.write_bytes(b"previous archive")
    first_offset, _ = _extent(storage_server.objects[FIRST].data, "weight")
    updated = []

    def replace_second(path, start, stop):
        if path.endswith(f"/checkpoint/{FIRST}") and start == first_offset:
            updated.append((start, stop))
            earlier = storage_server.objects[SECOND]
            storage_server.objects[SECOND] = _Object(
                earlier.data, '"late-update"', earlier.version
            )

    storage_server.before_body = replace_second
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, expected_index_sha256=anchor
    ) as reader:
        with pytest.raises(IntegrityError, match="two.safetensors.*changed"):
            reader.write_archive(destination, names=["weight", "auxiliary"])
    assert updated and destination.read_bytes() == b"previous archive"
    assert not list(tmp_path.glob(".tensorizer-*"))


def test_bad_index_mismatched_shard_inventory_and_external_identity(
    official_checkpoint, storage_server
):
    with pytest.raises(IntegrityError, match="index SHA-256"):
        RemoteSafetensorsIndexReader(
            storage_server.index, http=True, expected_index_sha256="a" * 64
        )
    assert not _parts(storage_server, FIRST)
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        shard_identities={FIRST: SafetensorsShardIdentity('"different"')},
    ) as reader:
        with pytest.raises(
            IntegrityError, match="changed from its expected identity"
        ):
            reader.read("weight")
    expected = SafetensorsShardIdentity('"shard-1"', header_sha256="a" * 64)
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, shard_identities={FIRST: expected}
    ) as reader:
        with pytest.raises(IntegrityError, match="header SHA-256"):
            reader.read("weight")
    storage_server.objects[SECOND] = storage_server.objects[FIRST]
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True
    ) as reader:
        with pytest.raises(ArchiveError, match="weight_map disagrees"):
            reader.load_state_dict(["weight", "auxiliary"])


@pytest.mark.parametrize(
    "member",
    [
        "../x.safetensors",
        "https://host/x.safetensors",
        "x/%2e%2e/y.safetensors",
        "x%2fy.safetensors",
        "weights/bad?.safetensors",
        "double//x.safetensors",
    ],
)
def test_unsafe_remote_paths_fail_before_any_member_request(
    storage_server, member
):
    _index(storage_server, {"weight": member})
    with pytest.raises(
        ArchiveError, match="[Uu]nsafe Safetensors|Unsafe remote Safetensors"
    ):
        RemoteSafetensorsIndexReader(storage_server.index, http=True)
    assert all(
        path.endswith(INDEX_NAME) for _, path, *_ in storage_server.requests
    )


def test_metadata_and_selection_budgets_precede_payload_and_index_fetch(
    official_checkpoint, storage_server
):
    with pytest.raises(ArchiveError, match="index exceeds"):
        RemoteSafetensorsIndexReader(
            storage_server.index, http=True, max_index_bytes=8
        )
    assert [
        (start, stop) for start, stop, *_ in _parts(storage_server, INDEX_NAME)
    ] == [(0, 0)]
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, max_header_bytes=8
    ) as reader:
        with pytest.raises(ArchiveError, match="headers exceed"):
            reader.read("weight")
    assert [
        (start, stop) for start, stop, *_ in _parts(storage_server, FIRST)
    ] == [(0, 0), (0, 7)]

    storage_server.requests.clear()
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, max_selection_bytes=60
    ) as reader:
        with pytest.raises(ArchiveError, match="materialization byte limit"):
            reader.load_state_dict(["weight", "bias"])
    payload_start = _extent(storage_server.objects[FIRST].data, "weight")[0]
    assert all(
        stop < payload_start for _, stop, *_ in _parts(storage_server, FIRST)
    )


def test_remote_header_overflow_fails_before_payload(storage_server):
    _index(storage_server, {"overflow": FIRST})
    header = json.dumps(
        {
            "overflow": {
                "dtype": "F64",
                "shape": [(1 << 63) - 1, 3],
                "data_offsets": [0, 0],
            }
        }
    ).encode()
    storage_server.objects[FIRST] = _Object(
        struct.pack("<Q", len(header)) + header, '"first"', "remote-v1"
    )
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True
    ) as reader:
        with pytest.raises(ArchiveError, match="length|bounds|overflow"):
            reader.read("overflow")
    assert len(_parts(storage_server, FIRST)) == 3
