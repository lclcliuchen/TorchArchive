import hashlib
import json
import re
import struct
from contextlib import ExitStack, closing
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    RemoteSafetensorsIndexReader,
    SafetensorsShardIdentity,
    _module_select,
    import_safetensors_index,
)
from torcharchive.cli import main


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
        path = unquote(urlsplit(self.path).path)
        self.server.before_body(path, start, stop)
        self._headers(
            item,
            206,
            stop - start + 1,
            f"bytes {start}-{stop}/{len(item.data)}",
        )
        end = stop if self.server.truncate_body(path, start, stop) else stop + 1
        self.wfile.write(item.data[start:end])


@pytest.fixture
def storage_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        server.requests = []
        server.objects = {}
        server.before_body = lambda *args: None
        server.truncate_body = lambda *args: False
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
FOURTH = "weights/four.safetensors"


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


class _TiedModel(torch.nn.Module):
    def __init__(self, *, meta=True, tied=True, encoder_dtype=torch.float32):
        super().__init__()
        device = "meta" if meta else "cpu"
        self.encoder = torch.nn.Linear(3, 2, dtype=encoder_dtype)
        self.embedding = torch.nn.Embedding(4, 2, device=device)
        self.lm_head = torch.nn.Linear(2, 4, bias=False, device=device)
        if tied:
            self.lm_head.weight = self.embedding.weight
        self.register_buffer("unused", torch.empty(17, device=device))


def _module_checkpoint(server, tmp_path, *, duplicate=False, conflicting=False):
    safe_torch = pytest.importorskip("safetensors.torch")
    source = _TiedModel(meta=False)
    with torch.no_grad():
        for index, tensor in enumerate(source.state_dict().values()):
            tensor.copy_(
                torch.arange(tensor.numel()).reshape(tensor.shape) + index
            )
    state = source.state_dict()
    groups = {
        FIRST: {
            "encoder.weight": state["encoder.weight"],
            "encoder.bias": state["encoder.bias"],
        },
        SECOND: {"embedding.weight": state["embedding.weight"]},
        FOURTH: {"unused": state["unused"]},
    }
    if duplicate:
        groups[THIRD] = {
            "lm_head.weight": state["embedding.weight"].clone()
            + int(conflicting)
        }
    weights, total, digests = {}, 0, {}
    for count, (member, tensors) in enumerate(groups.items(), 1):
        path = tmp_path / member
        path.parent.mkdir(exist_ok=True)
        safe_torch.save_file(tensors, path, metadata={"format": "pt"})
        server.objects[member] = _Object(
            path.read_bytes(), f'"weights-{count}"', f"source-v{count}"
        )
        for name, tensor in tensors.items():
            weights[name] = member
            total += tensor.nbytes
            digests[name] = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    anchor = _index(server, weights, {"total_size": total})
    (tmp_path / INDEX_NAME).write_bytes(server.objects[INDEX_NAME].data)
    return source, anchor, digests


def test_http_direct_hydration_of_existing_and_meta_state_resolves_omitted_tie(
    storage_server, tmp_path
):
    source, anchor, digests = _module_checkpoint(storage_server, tmp_path)
    target = _TiedModel(encoder_dtype=torch.float64)
    original = target.encoder.weight
    unused = target.unused
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        expected_index_sha256=anchor,
        tensor_sha256=digests,
    ) as reader:
        reader.load_into_module(
            target,
            prefixes=["encoder", "lm_head"],
            dtype_policy="floating",
            device_map={"embedding": "cpu"},
        )
    assert target.encoder.weight is original
    assert target.embedding.weight is target.lm_head.weight
    assert target.unused is unused and unused.is_meta
    torch.testing.assert_close(
        target.encoder.weight, source.encoder.weight.double(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        target.embedding.weight, source.embedding.weight, rtol=0, atol=0
    )
    assert _parts(storage_server, SECOND) and not _parts(storage_server, FOURTH)
    inputs = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    torch.testing.assert_close(
        target.encoder(inputs),
        source.encoder(inputs.float()).double(),
        rtol=0,
        atol=0,
    )


def test_full_hydration_checks_missing_tied_keys_and_byte_budget(
    storage_server, tmp_path
):
    source, _, _ = _module_checkpoint(storage_server, tmp_path)
    tied, untied = _TiedModel(), _TiedModel(tied=False)
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True
    ) as reader:
        with pytest.raises(ArchiveError, match="lm_head.weight"):
            reader.load_into_module(tied, allow_missing_tied=False)
        with pytest.raises(ArchiveError, match="lm_head.weight"):
            reader.load_into_module(untied)
        assert not _parts(storage_server, FIRST)
        reader.load_into_module(tied)
    assert tied.embedding.weight is tied.lm_head.weight
    assert tied.unused.device.type == "cpu"
    torch.testing.assert_close(tied.unused, source.unused)

    larger = _TiedModel(encoder_dtype=torch.float64)
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, max_selection_bytes=32
    ) as reader:
        with pytest.raises(ArchiveError, match="combined byte limit"):
            reader.load_into_module(
                larger, prefixes="encoder", dtype_policy="floating"
            )


@pytest.mark.parametrize("conflicting", [False, True])
def test_unpinned_duplicate_payloads_are_checked_even_outside_selection(
    storage_server, tmp_path, conflicting
):
    source, _, _ = _module_checkpoint(
        storage_server, tmp_path, duplicate=True, conflicting=conflicting
    )
    target = _TiedModel()
    original = target.embedding.weight
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True
    ) as reader:
        if conflicting:
            with pytest.raises(
                IntegrityError, match="different payload.*tied group"
            ):
                reader.load_into_module(target, names="embedding.weight")
        else:
            reader.load_into_module(target, names="embedding.weight")
    assert _parts(storage_server, SECOND) and _parts(storage_server, THIRD)
    assert target.embedding.weight is target.lm_head.weight
    if conflicting:
        assert target.embedding.weight is original and original.is_meta
    else:
        torch.testing.assert_close(
            target.embedding.weight, source.embedding.weight, rtol=0, atol=0
        )


def test_bad_late_payload_does_not_mutate_existing_or_meta_state(
    storage_server, tmp_path
):
    _, anchor, digests = _module_checkpoint(storage_server, tmp_path)
    target = _TiedModel()
    prior_weight, prior_bias = (
        target.encoder.weight.detach().clone(),
        target.encoder.bias.detach().clone(),
    )
    weight_ref, bias_ref, tied_ref = (
        target.encoder.weight,
        target.encoder.bias,
        target.embedding.weight,
    )
    offset, _ = _extent(storage_server.objects[SECOND].data, "embedding.weight")
    previous = storage_server.objects[SECOND]
    malformed = bytearray(previous.data)
    malformed[offset] ^= 1
    storage_server.objects[SECOND] = _Object(
        bytes(malformed), previous.etag, previous.version
    )
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        expected_index_sha256=anchor,
        tensor_sha256=digests,
    ) as reader:
        with pytest.raises(IntegrityError, match="embedding.weight.*SHA-256"):
            reader.load_into_module(target, prefixes=["encoder", "lm_head"])
    assert _parts(storage_server, FIRST)
    assert (
        target.encoder.weight is weight_ref and target.encoder.bias is bias_ref
    )
    assert (
        target.embedding.weight is target.lm_head.weight is tied_ref
        and tied_ref.is_meta
    )
    torch.testing.assert_close(
        target.encoder.weight, prior_weight, rtol=0, atol=0
    )
    torch.testing.assert_close(target.encoder.bias, prior_bias, rtol=0, atol=0)


def test_in_place_publication_failure_rolls_back_remote_module(
    storage_server, tmp_path, monkeypatch
):
    _module_checkpoint(storage_server, tmp_path)
    target = _TiedModel()
    weight_ref, bias_ref, tied_ref = (
        target.encoder.weight,
        target.encoder.bias,
        target.embedding.weight,
    )
    prior_weight, prior_bias = (
        weight_ref.detach().clone(),
        bias_ref.detach().clone(),
    )
    original_copy = _module_select._copy_into
    failed = False

    def inject_failure(tensor, chunks):
        nonlocal failed
        if tensor is bias_ref and not failed:
            failed = True
            tensor[0] = -210
            raise OSError("synthetic remote module publication failure")
        return original_copy(tensor, chunks)

    monkeypatch.setattr(_module_select, "_copy_into", inject_failure)
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True
    ) as reader:
        with pytest.raises(
            OSError, match="synthetic remote module publication failure"
        ):
            reader.load_into_module(target, prefixes=["encoder", "lm_head"])
    assert (
        target.encoder.weight is weight_ref and target.encoder.bias is bias_ref
    )
    assert (
        target.lm_head.weight is target.embedding.weight is tied_ref
        and tied_ref.is_meta
    )
    torch.testing.assert_close(
        target.encoder.weight, prior_weight, rtol=0, atol=0
    )
    torch.testing.assert_close(target.encoder.bias, prior_bias, rtol=0, atol=0)


def test_versioned_s3_direct_module_hydration_matches_native_selected_state(
    storage_server, tmp_path
):
    boto3 = pytest.importorskip("boto3")
    config = pytest.importorskip("botocore.config")
    source, anchor, digests = _module_checkpoint(storage_server, tmp_path)
    reference, remote = _TiedModel(), _TiedModel()
    physical = ["encoder.weight", "encoder.bias", "embedding.weight"]
    native = import_safetensors_index(
        tmp_path / INDEX_NAME, tmp_path / "reference.tza", names=physical
    )
    with ArchiveReader(native) as archive:
        archive.load_into_module(reference, names=physical)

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
    try:
        uri = (
            f"s3://fixture-bucket/checkpoint/{INDEX_NAME}?versionId=manifest-v1"
        )
        with RemoteSafetensorsIndexReader(
            uri,
            s3=True,
            s3_client=client,
            expected_index_sha256=anchor,
            tensor_sha256=digests,
        ) as reader:
            reader.load_into_module(remote, prefixes=["encoder", "lm_head"])
            for path in (FIRST, SECOND):
                item = storage_server.objects[path]
                for _, _, query, condition in _parts(storage_server, path):
                    assert parse_qs(query) == {"versionId": [item.version]}
                    assert condition == item.etag
            assert not _parts(storage_server, FOURTH)
    finally:
        client.close()
    for name in physical:
        torch.testing.assert_close(
            remote.state_dict()[name],
            reference.state_dict()[name],
            rtol=0,
            atol=0,
        )
    assert (
        remote.lm_head.weight is remote.embedding.weight
        and remote.unused.is_meta
    )
    inputs = torch.tensor([[1.0, 0.0, 2.0]], dtype=torch.float32)
    torch.testing.assert_close(
        remote.encoder(inputs), source.encoder(inputs), rtol=0, atol=0
    )


@pytest.mark.parametrize("retry", [False, True])
def test_interrupted_late_http_payload_respects_hydration_retry_budget(
    storage_server, tmp_path, retry
):
    source, anchor, digests = _module_checkpoint(storage_server, tmp_path)
    target = _TiedModel()
    prior = target.encoder.weight.detach().clone()
    prior_meta = target.embedding.weight
    offset, _ = _extent(storage_server.objects[SECOND].data, "embedding.weight")
    interrupted = []

    def truncate(path, start, stop):
        if path.endswith(SECOND) and start == offset and not interrupted:
            interrupted.append((start, stop))
            return True
        return False

    storage_server.truncate_body = truncate
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        expected_index_sha256=anchor,
        tensor_sha256=digests,
        max_range_retries=int(retry),
    ) as reader:
        if retry:
            reader.load_into_module(target, prefixes=["encoder", "lm_head"])
            assert target.embedding.weight is target.lm_head.weight
            assert target.embedding.weight.equal(source.embedding.weight)
            assert target.encoder.weight.equal(source.encoder.weight)
        else:
            with pytest.raises(
                ArchiveError, match="body length|IncompleteRead"
            ):
                reader.load_into_module(target, prefixes=["encoder", "lm_head"])
            assert (
                target.embedding.weight is target.lm_head.weight is prior_meta
            )
            assert prior_meta.is_meta
            assert target.encoder.weight.equal(prior)
    attempts = [
        item for item in _parts(storage_server, SECOND) if item[0] == offset
    ]
    assert len(attempts) == 1 + retry
    assert len(set(attempts)) == 1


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
    offset, _ = _extent(storage_server.objects[SECOND].data, "auxiliary")
    shortened = []

    def drop_last_byte(path, start, stop):
        if path.endswith(SECOND) and start == offset and not shortened:
            shortened.append(stop - start + 1)
            return True
        return False

    storage_server.truncate_body = drop_last_byte
    storage_server.requests.clear()
    main(
        [
            "import-safetensors-index",
            storage_server.index,
            str(remote),
            *selection,
            "--http",
            "--index-sha256",
            anchor,
            "--max-range-retries",
            "1",
        ]
    )
    assert shortened == [expected["auxiliary"].nbytes]
    attempts = [
        item for item in _parts(storage_server, SECOND) if item[0] == offset
    ]
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert local.read_bytes() == remote.read_bytes()
    with ArchiveReader(remote) as restored:
        assert list(restored) == selection
        assert restored.state_metadata["__torcharchive_safetensors__"][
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
    assert not list(tmp_path.glob(".torcharchive-*"))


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
    assert not list(tmp_path.glob(".torcharchive-*"))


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


def test_http_byte_iterator_bounds_payload_and_rechecks_changed_etag(
    storage_server, official_checkpoint
):
    values, _, anchor = official_checkpoint
    raw = values["weight"].numpy().tobytes()
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        expected_index_sha256=anchor,
        tensor_sha256={"weight": hashlib.sha256(raw).hexdigest()},
    ) as reader:
        reader.info("weight")
        storage_server.requests.clear()
        iterator = reader.iter_bytes("weight", chunk_bytes=12)
        assert next(iterator) == raw[:12]
        iterator.close()
        start, _ = _extent(storage_server.objects[FIRST].data, "weight")
        assert [request[:2] for request in _parts(storage_server, FIRST)] == [
            (0, 0),  # Opening the HTTP cursor probes range support.
            (start, start + 11),
        ]
        assert b"".join(reader.iter_bytes("weight", chunk_bytes=12)) == raw
        storage_server.objects[FIRST].etag = '"later-etag"'
        with pytest.raises(IntegrityError, match="changed"):
            next(reader.iter_bytes("weight", chunk_bytes=12))


@pytest.mark.parametrize("s3", [False, True])
@pytest.mark.parametrize(
    "transactional,stage_payloads", [(True, True), (True, False), (False, True)]
)
def test_batch_safetensors_restores_only_selected_pinned_bytes(
    storage_server, official_checkpoint, s3, transactional, stage_payloads
):
    values, _, anchor = official_checkpoint
    names = ("bias", "auxiliary", "weight")
    digests = {
        name: hashlib.sha256(
            values[name].reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        for name in names
    }
    options = {"http": True}
    location = storage_server.index
    client = None
    if s3:
        boto3 = pytest.importorskip("boto3")
        config = pytest.importorskip("botocore.config")
        client = boto3.client(
            "s3",
            region_name="us-east-1",
            aws_access_key_id="fixture-only",
            aws_secret_access_key="fixture-only",
            endpoint_url=storage_server.url,
            config=config.Config(
                s3={"addressing_style": "path"},
                proxies={},
                retries={"total_max_attempts": 1},
            ),
        )
        location = (
            f"s3://fixture-bucket/checkpoint/{INDEX_NAME}?versionId=manifest-v1"
        )
        options = {"s3": True, "s3_client": client}
    destinations = {name: torch.full_like(values[name], -9) for name in names}
    try:
        with RemoteSafetensorsIndexReader(
            location,
            expected_index_sha256=anchor,
            tensor_sha256=digests,
            max_tensor_bytes=1,
            max_selection_bytes=1,
            **options,
        ) as reader:
            for name in names:
                reader.info(name)
            storage_server.requests.clear()
            assert (
                reader.read_into_many(
                    destinations,
                    stage_payloads=stage_payloads,
                    transactional=transactional,
                    max_journal_bytes=None if transactional else 0,
                )
                is destinations
            )
            for name in names:
                assert torch.equal(destinations[name], values[name])
            for member, selected in (
                (FIRST, ("weight", "bias")),
                (SECOND, ("auxiliary",)),
            ):
                obj = storage_server.objects[member]
                extents = [_extent(obj.data, name) for name in selected]
                start = min(begin for begin, _ in extents)
                stop = max(end for _, end in extents)
                ranges = [
                    (begin, end, query, condition)
                    for begin, end, query, condition in _parts(
                        storage_server, member
                    )
                    if begin >= start
                ]
                assert len(ranges) == (1 if stage_payloads else 2)
                for low, high, query, condition in ranges:
                    assert (low, high + 1) == (start, stop)
                    assert condition == obj.etag
                    if s3:
                        assert parse_qs(query) == {"versionId": [obj.version]}
            assert not _parts(storage_server, THIRD)

            corrupted = storage_server.objects[SECOND]
            bytes_ = bytearray(corrupted.data)
            start, _ = _extent(bytes_, "auxiliary")
            bytes_[start] ^= 1
            saw_previous_write = []
            if stage_payloads:
                corrupted.data = bytes(bytes_)
            else:
                reads = 0

                def corrupt_on_replay(path, offset, _stop):
                    nonlocal reads
                    if path.endswith(SECOND) and offset == start:
                        reads += 1
                        if reads == 2:
                            saw_previous_write.append(
                                destinations["bias"].equal(values["bias"])
                            )
                            corrupted.data = bytes(bytes_)

                storage_server.before_body = corrupt_on_replay
            for target in destinations.values():
                target.fill_(-9)
            with pytest.raises(IntegrityError, match="auxiliary.*SHA-256"):
                reader.read_into_many(
                    destinations,
                    stage_payloads=stage_payloads,
                    transactional=transactional,
                    max_journal_bytes=None if transactional else 0,
                )
            if not stage_payloads:
                assert saw_previous_write == [True]
            if transactional:
                assert all(
                    torch.all(value == -9) for value in destinations.values()
                )
            else:
                assert destinations["bias"].equal(values["bias"])
                assert destinations["weight"].equal(values["weight"])
    finally:
        if client is not None:
            client.close()


@pytest.mark.parametrize("s3", [False, True])
def test_numpy_buffers_read_only_selected_safetensors_extents(
    storage_server, official_checkpoint, tmp_path, s3
):
    values, _, anchor = official_checkpoint
    wire = {}
    for name, piece in (
        ("weight", FIRST),
        ("bias", FIRST),
        ("auxiliary", SECOND),
    ):
        data = storage_server.objects[piece].data
        start, stop = _extent(data, name)
        wire[name] = data[start:stop]
    digests = {
        name: hashlib.sha256(raw).hexdigest() for name, raw in wire.items()
    }
    mapped = np.lib.format.open_memmap(
        tmp_path / "state.npy", mode="w+", dtype=">f4", shape=(18,)
    )
    mapped.fill(-5)
    opaque = np.empty(values["auxiliary"].shape, dtype="V2")
    destinations = {
        "weight": mapped[1:13].reshape(4, 3),
        "auxiliary": opaque,
        "bias": mapped[13:17],
    }
    with ExitStack() as resources:
        if s3:
            boto3 = pytest.importorskip("boto3")
            from botocore.config import Config

            client = resources.enter_context(
                closing(
                    boto3.client(
                        "s3",
                        region_name="us-east-1",
                        aws_access_key_id="fixture-only",
                        aws_secret_access_key="fixture-only",
                        endpoint_url=storage_server.url,
                        config=Config(
                            s3={"addressing_style": "path"}, proxies={}
                        ),
                    )
                )
            )
            location = f"s3://fixture-bucket/checkpoint/{INDEX_NAME}?versionId=manifest-v1"
            transport = {"s3": True, "s3_client": client}
        else:
            location = storage_server.index
            transport = {"http": True}

        with RemoteSafetensorsIndexReader(
            location,
            expected_index_sha256=anchor,
            tensor_sha256=digests,
            max_tensor_bytes=1,
            max_selection_bytes=1,
            **transport,
        ) as reader:
            for name in destinations:
                reader.info(name)
            storage_server.requests.clear()
            with pytest.raises(ArchiveError, match="overlap"):
                reader.read_numpy_into_many(
                    {**destinations, "bias": mapped[5:9]}, allow_opaque=True
                )
            with pytest.raises(ArchiveError, match="requires allow_opaque"):
                reader.read_numpy_into("auxiliary", opaque)
            assert not storage_server.requests
            assert (
                reader.read_numpy_into_many(destinations, allow_opaque=True)
                is destinations
            )

            for member, selected in (
                (FIRST, ("weight", "bias")),
                (SECOND, ("auxiliary",)),
            ):
                obj = storage_server.objects[member]
                extents = [_extent(obj.data, name) for name in selected]
                start, stop = min(low for low, _ in extents), max(
                    high for _, high in extents
                )
                (request,) = [
                    item
                    for item in _parts(storage_server, member)
                    if item[0] >= start
                ]
                assert request[:2] == (start, stop - 1)
                assert request[3] == obj.etag
                if s3:
                    assert parse_qs(request[2]) == {"versionId": [obj.version]}
            assert not _parts(storage_server, THIRD)

            obj = storage_server.objects[SECOND]
            original = obj.data
            corrupted = bytearray(original)
            offset, _ = _extent(original, "auxiliary")
            corrupted[offset] ^= 1
            obj.data = corrupted
            with pytest.raises(IntegrityError, match="auxiliary.*SHA-256"):
                reader.read_numpy_into("auxiliary", opaque, allow_opaque=True)
            obj.data = original
            assert (
                reader.read_numpy_into("auxiliary", opaque, allow_opaque=True)
                is opaque
            )

    assert mapped[0] == mapped[-1] == -5
    assert opaque.tobytes() == wire["auxiliary"]
    for name in ("weight", "bias"):
        np.testing.assert_array_equal(destinations[name], values[name].numpy())


def test_remote_index_import_checks_independent_header_pins_without_provider_etags(
    tmp_path,
    storage_server,
    official_checkpoint,
):
    from torcharchive import fingerprint_safetensors_index

    expected, _, _ = official_checkpoint
    names = ("weight", "auxiliary")
    pins = fingerprint_safetensors_index(tmp_path / INDEX_NAME, names=names)
    archive_path = tmp_path / "trusted.tza"
    import_safetensors_index(
        storage_server.index, archive_path, http=True, names=names, **pins
    )
    prior = archive_path.read_bytes()
    with ArchiveReader(archive_path) as archive:
        assert all(archive[name].equal(expected[name]) for name in names)
    pristine = storage_server.objects[SECOND].data
    changed = pristine.replace(b'"pt"', b'"rx"', 1)
    assert len(changed) == len(pristine) and changed != pristine
    storage_server.objects[SECOND].data = changed
    storage_server.requests.clear()
    with pytest.raises(IntegrityError, match="header SHA-256"):
        import_safetensors_index(
            storage_server.index, archive_path, http=True, names=names, **pins
        )
    assert archive_path.read_bytes() == prior
    begin, _ = _extent(pristine, "auxiliary")
    assert all(start < begin for start, *_ in _parts(storage_server, SECOND))


def test_http_import_cli_accepts_a_fingerprint_file_for_selected_weights(
    tmp_path, storage_server, official_checkpoint, capsys
):
    expected, _, _ = official_checkpoint
    report, output = tmp_path / "fingerprint.json", tmp_path / "known.tza"
    main(
        [
            "fingerprint-safetensors",
            str(tmp_path / INDEX_NAME),
            "auxiliary",
            "--sharded",
        ]
    )
    report.write_text(capsys.readouterr().out)
    main(
        [
            "import-safetensors-index",
            storage_server.index,
            str(output),
            "auxiliary",
            "--http",
            "--fingerprint-file",
            str(report),
        ]
    )
    with ArchiveReader(output) as archive:
        assert archive["auxiliary"].equal(expected["auxiliary"])
    assert not _parts(storage_server, FIRST)
