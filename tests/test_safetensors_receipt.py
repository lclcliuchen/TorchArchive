import hashlib
import json
import struct
from urllib.parse import unquote, urlsplit

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    load_s3_safetensors_receipt,
    publish_s3_safetensors,
    restore_s3_safetensors,
    safetensors_publish,
    safetensors_remote,
    save_state_dict,
)
from torcharchive.cli import main
from test_s3_publish import _S3Handler
from test_s3_shards import _loopback
from test_safetensors_publish import INDEX, INDEX_PATH, OBJECT_ROOT, _fixture
from test_safetensors_remote import _extent


class _TiedModel(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4, device=device)
        self.head = torch.nn.Linear(4, 8, bias=False, device=device)
        self.head.weight = self.embedding.weight
        self.register_buffer("unused", torch.empty(1024, device=device))

    def forward(self, token):
        return self.head(self.embedding(token))


@pytest.fixture
def loopback():
    with _loopback() as endpoint:
        yield endpoint


@pytest.fixture
def published(tmp_path, loopback):
    _, client = loopback
    native = tmp_path / "source.tza"
    state = _fixture(native, width=4096)
    result = publish_s3_safetensors(
        native, INDEX, max_shard_bytes=4096, s3_client=client
    )
    path = tmp_path / "published.receipt.json"
    checksum = result.write_receipt(path)
    return path, checksum, result, state


def _gets(server, path=None):
    return [
        entry
        for entry in server.events
        if entry[1] == "GET" and (path is None or entry[0] == path)
    ]


def test_historical_receipt_pins_index_shard_and_tied_model(tmp_path, loopback):
    official = pytest.importorskip("safetensors.torch")
    source = _TiedModel("cpu")
    with torch.no_grad():
        source.embedding.weight.copy_(torch.arange(32).reshape(8, 4) / 16)
        source.unused.copy_(torch.arange(1024))
    state = {
        "embedding.weight": source.embedding.weight,
        "unused": source.unused,
    }
    native = tmp_path / "source.tza"
    save_state_dict(state, native)
    server, client = loopback
    published = publish_s3_safetensors(
        native, INDEX, max_shard_bytes=4096, s3_client=client
    )
    receipt_path = tmp_path / "historical.receipt.json"
    trusted_digest = published.write_receipt(receipt_path)
    assert (
        trusted_digest == hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    )
    assert receipt_path.read_bytes() == published.receipt_bytes()
    with server.lock:
        index = server.object(INDEX_PATH)
        bound_index = json.loads(index.data)
        new_pointer, _ = index.store(b'{"arbitrary": "later pointer"}')
        member = bound_index["weight_map"]["embedding.weight"]
        skipped = bound_index["weight_map"]["unused"]
        shard = next(item for item in published.shards if item.member == member)
        path = f"{OBJECT_ROOT}/{member}"
        obj = server.object(path)
        accepted_wire = obj.data
        new_shard, _ = obj.store(b"later payload at same key")
        server.object(f"{OBJECT_ROOT}/{skipped}").store(b"later unused payload")
    assert new_pointer != published.index.version_id
    assert new_shard != shard.publication.version_id
    downloaded = tmp_path / "official.safetensors"
    downloaded.write_bytes(accepted_wire)
    assert torch.equal(
        official.load_file(downloaded)["embedding.weight"],
        state["embedding.weight"],
    )

    server.events.clear()
    loaded = load_s3_safetensors_receipt(
        receipt_path, expected_sha256=trusted_digest
    )
    assert published == loaded
    assert not server.events
    with loaded.open_reader(s3_client=client) as reader:
        target = _TiedModel("meta")
        untouched = target.unused
        reader.load_into_module(target, prefixes="head")
        assert target.head.weight is target.embedding.weight
        assert target.unused is untouched and target.unused.is_meta
        torch.testing.assert_close(
            target(torch.tensor([1, 7])),
            source(torch.tensor([1, 7])),
            rtol=0,
            atol=0,
        )
    restored = tmp_path / "selected.tza"
    restore_s3_safetensors(
        receipt_path,
        restored,
        names=["embedding.weight"],
        expected_receipt_sha256=trusted_digest,
        s3_client=client,
        chunk_bytes=32,
    )
    with ArchiveReader(restored) as reader:
        assert list(reader) == ["embedding.weight"]
        assert torch.equal(
            reader.read("embedding.weight"), state["embedding.weight"]
        )
    assert _gets(server)
    assert {(entry[0], entry[2]) for entry in _gets(server)} == {
        (INDEX_PATH, published.index.version_id),
        (path, shard.publication.version_id),
    }
    assert not any(
        entry[0] == f"{OBJECT_ROOT}/{skipped}" for entry in server.events
    )


def test_legacy_receipt_stdout_is_accepted_and_full_restore_is_ordered(
    tmp_path, loopback, published
):
    path, _, expected, state = published
    body = json.loads(path.read_bytes())
    del body["format"], body["version"]
    path.write_text(json.dumps(body) + "\n")
    assert load_s3_safetensors_receipt(path) == expected
    _, client = loopback
    destination = tmp_path / "ordered.tza"
    names = ["z.large", "b.bias", "a.weight"]
    restore_s3_safetensors(path, destination, names=names, s3_client=client)
    with ArchiveReader(destination) as archive:
        assert list(archive) == names
        for name in archive:
            actual = archive.read(name).reshape(-1).view(torch.uint8)
            assert torch.equal(
                actual, state[name].reshape(-1).view(torch.uint8)
            )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda body: body.update(version=2), "Unsupported"),
        (lambda body: body["index"].update(version_id="null"), "non-null"),
        (lambda body: body["index"].update(parts=True), "multipart count"),
        (
            lambda body: body["shards"][0].update(uri="s3://other-bucket/path"),
            "shard key",
        ),
        (
            lambda body: body["shards"][0]["publication"].update(
                sha256="0" * 64
            ),
            "shard key",
        ),
        (
            lambda body: body.update(index_version_uri=INDEX),
            "derived identities",
        ),
    ],
)
def test_receipt_rejects_malformed_identities_offline(published, edit, message):
    path, _, _, _ = published
    body = json.loads(path.read_bytes())
    edit(body)
    path.write_text(json.dumps(body))
    with pytest.raises(ArchiveError, match=message):
        load_s3_safetensors_receipt(path)


def test_receipt_trusted_digest_rejects_edits_before_parsing(
    tmp_path, loopback, published
):
    path, trusted, _, _ = published
    server, client = loopback
    server.events.clear()
    original = path.read_bytes()
    destination = tmp_path / "prior.tza"
    destination.write_bytes(b"prior")
    path.write_bytes(original + b" ")
    with pytest.raises(IntegrityError, match="trusted fingerprint"):
        restore_s3_safetensors(
            path,
            destination,
            expected_receipt_sha256=trusted,
            s3_client=client,
        )
    assert destination.read_bytes() == b"prior"
    assert not server.events
    path.write_bytes(b'{"version":1,' + original[1:])
    with pytest.raises(ArchiveError, match="Duplicate.*version"):
        load_s3_safetensors_receipt(path)


def test_complete_receipt_checks_cover_unselected_members_before_payloads(
    loopback, published
):
    path, _, _, _ = published
    server, client = loopback
    body = json.loads(path.read_bytes())
    del body["tensor_sha256"]["z.large"]
    path.write_text(json.dumps(body))
    loaded = load_s3_safetensors_receipt(path)
    server.events.clear()
    with pytest.raises(IntegrityError, match="every index member and tensor"):
        loaded.open_reader(s3_client=client)
    assert _gets(server, INDEX_PATH)
    assert all(entry[0] == INDEX_PATH for entry in server.events)


def test_index_and_selected_shard_sizes_fail_before_body_reads(
    loopback, published
):
    path, _, _, _ = published
    server, client = loopback
    original = path.read_bytes()
    body = json.loads(original)
    body["index"]["size"] += 1
    path.write_text(json.dumps(body))
    server.events.clear()
    with pytest.raises(IntegrityError, match="index does not match"):
        load_s3_safetensors_receipt(path).open_reader(s3_client=client)
    assert not _gets(server)

    body = json.loads(original)
    shard = body["shards"][0]
    shard["publication"]["size"] += 1
    path.write_text(json.dumps(body))
    reader = load_s3_safetensors_receipt(path).open_reader(s3_client=client)
    with reader:
        weights = json.loads(server.object(INDEX_PATH).data)["weight_map"]
        selected = next(
            name
            for name, member in weights.items()
            if member == shard["member"]
        )
        server.events.clear()
        with pytest.raises(IntegrityError, match="expected size"):
            reader.read(selected)
        assert not _gets(server)


def test_truncated_or_corrupt_selected_payload_preserves_prior_and_stream_closes(
    tmp_path, loopback, published
):
    receipt, _, result, _ = published
    server, client = loopback
    weight_map = json.loads(server.object(INDEX_PATH).data)["weight_map"]
    member = weight_map["z.large"]
    shard = next(shard for shard in result.shards if shard.member == member)
    path = f"{OBJECT_ROOT}/{member}"
    with server.lock:
        obj = server.object(path)
        etag, old_wire = obj.versions[shard.publication.version_id]
        prefix = 8 + struct.unpack_from("<Q", old_wire)[0]
        obj.versions[shard.publication.version_id] = (
            etag,
            old_wire[:-1] + bytes([old_wire[-1] ^ 1]),
        )
    with result.open_reader(s3_client=client) as reader:
        reader.info("z.large")
        server.events.clear()
        stream = reader.iter_bytes("z.large", chunk_bytes=16)
        assert next(stream) == old_wire[prefix : prefix + 16]
        stream.close()
        assert len(_gets(server)) == 1
        assert _gets(server)[0][3:5] == (prefix, prefix + 15)
        assert not reader._streams
        with pytest.raises(IntegrityError, match="SHA-256"):
            b"".join(reader.iter_bytes("z.large", chunk_bytes=1024))
        assert not reader._streams
        stream = reader.iter_bytes("z.large", chunk_bytes=16)
        next(stream)
        reader.close()
        assert not reader._streams
        with pytest.raises(ValueError, match="closed"):
            next(stream)

    destination = tmp_path / "prior.tza"
    destination.write_bytes(b"prior")
    with pytest.raises(IntegrityError, match="SHA-256"):
        restore_s3_safetensors(receipt, destination, s3_client=client)
    assert destination.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".torcharchive-*"))
    with server.lock:
        obj.versions[shard.publication.version_id] = (etag, old_wire[:-1])
    with pytest.raises(IntegrityError, match="expected size"):
        restore_s3_safetensors(receipt, destination, s3_client=client)
    assert destination.read_bytes() == b"prior"
    with pytest.raises(ValueError, match="separate files"):
        restore_s3_safetensors(receipt, receipt, s3_client=client)


def test_receipt_retries_only_the_interrupted_historical_tensor_range(
    tmp_path, loopback, published, monkeypatch
):
    receipt, digest, publication, values = published
    server, client = loopback
    name = "a.weight"
    member = json.loads(server.object(INDEX_PATH).data)["weight_map"][name]
    path = f"{OBJECT_ROOT}/{member}"
    shard = next(
        shard for shard in publication.shards if shard.member == member
    )
    with server.lock:
        obj = server.object(path)
        wire = obj.data
        obj.store(b"later object at the same key")
    start, stop = _extent(wire, name)
    broken_range = f"bytes {start}-{stop - 1}/{len(wire)}"
    shortened = []
    send = _S3Handler._send

    def interrupt(handler, status, data=b"", **headers):
        if (
            unquote(urlsplit(handler.path).path) == path
            and headers.get("Content-Range") == broken_range
            and not shortened
        ):
            shortened.append(len(data))
            headers["Content-Length"] = str(len(data))
            headers["Connection"] = "close"
            handler.close_connection = True
            data = data[:-1]
        return send(handler, status, data, **headers)

    monkeypatch.setattr(_S3Handler, "_send", interrupt)
    destination = tmp_path / "restored.tza"
    destination.write_bytes(b"prior destination")
    for budget in (0, 1):
        server.events.clear()
        shortened.clear()
        options = {
            "names": [name],
            "expected_receipt_sha256": digest,
            "s3_client": client,
            "max_range_retries": budget,
        }
        if budget:
            restore_s3_safetensors(receipt, destination, **options)
        else:
            with pytest.raises(ArchiveError, match="range body"):
                restore_s3_safetensors(receipt, destination, **options)
            assert destination.read_bytes() == b"prior destination"
        attempts = [
            row for row in _gets(server, path) if row[3:5] == (start, stop - 1)
        ]
        assert len(attempts) == budget + 1 and shortened == [stop - start]
        assert all(row[2] == shard.publication.version_id for row in attempts)
        assert all(row[-1] == shard.publication.etag for row in attempts)
    with ArchiveReader(destination) as reader:
        assert list(reader) == [name]
        assert reader[name].equal(values[name])


def test_cli_saves_inspects_and_restores_receipt(
    tmp_path, loopback, monkeypatch, capsys
):
    source = tmp_path / "source.tza"
    expected = _fixture(source)
    server, client = loopback
    for module in (safetensors_publish, safetensors_remote):

        def use_fixture(
            timeout, ignored, opener=module._open_s3_client, **options
        ):
            return opener(timeout, client, **options)

        monkeypatch.setattr(module, "_open_s3_client", use_fixture)

    receipt = tmp_path / "published.json"
    publication_args = [
        "publish-s3-safetensors",
        str(source),
        INDEX,
        "--max-shard-bytes",
        "1024",
        "--receipt",
    ]
    with pytest.raises(SystemExit, match="1"):
        main([*publication_args, str(source)])
    assert not server.events
    assert "separate files" in capsys.readouterr().err
    main([*publication_args, str(receipt)])
    data = receipt.read_bytes()
    assert capsys.readouterr().out.encode() == data
    digest = hashlib.sha256(data).hexdigest()
    assert json.loads(data)["version"] == 1
    server.events.clear()
    main(
        [
            "inspect-s3-safetensors-receipt",
            str(receipt),
            "--receipt-sha256",
            digest,
        ]
    )
    inspection = json.loads(capsys.readouterr().out)
    assert inspection["receipt_sha256"] == digest
    assert inspection["tensor_count"] == 3
    assert not server.events
    destination = tmp_path / "result.tza"
    main(
        [
            "restore-s3-safetensors",
            str(receipt),
            str(destination),
            "a.weight",
            "--receipt-sha256",
            digest,
            "--compression",
            "zlib",
            "--max-range-retries",
            "1",
        ]
    )
    with ArchiveReader(destination) as actual:
        assert list(actual) == ["a.weight"]
        assert torch.equal(actual.read("a.weight"), expected["a.weight"])


def test_published_receipt_maps_selected_cached_shards_without_remote_reads(
    tmp_path, loopback, published
):
    official = pytest.importorskip("safetensors.torch")
    receipt_path, checksum, _, expected = published
    receipt = load_s3_safetensors_receipt(
        receipt_path, expected_sha256=checksum
    )
    local = tmp_path / "cached"
    local.mkdir()
    server, _ = loopback
    cached_index = local / "model.safetensors.index.json"
    with server.lock:
        index = server.object(INDEX_PATH)
        historical_index = index.versions[receipt.index.version_id][1]
        index.store(b"new current index")
        paths = json.loads(historical_index)["weight_map"]
        cached_index.write_bytes(historical_index)
        name = "a.weight"
        member = paths[name]
        selected = next(
            item for item in receipt.shards if item.member == member
        )
        cache_file = local / member
        cache_file.parent.mkdir()
        obj = server.object(f"{OBJECT_ROOT}/{member}")
        cache_file.write_bytes(obj.versions[selected.publication.version_id][1])
        obj.store(b"new current object")

    prior = cache_file.read_bytes()
    server.events.clear()
    with pytest.raises(ArchiveError, match="total mapping limit"):
        receipt.map_local_state_dict(
            cached_index, names=[name], max_total_mapping_bytes=0
        )
    mapped = receipt.map_local_state_dict(
        cached_index, names=[name], max_shard_mapping_bytes=1 << 16
    )
    assert list(mapped) == [name]
    assert mapped[name].equal(expected[name])
    assert mapped[name].equal(official.load_file(cache_file)[name])
    mapped[name].fill_(10)
    assert cache_file.read_bytes() == prior
    del mapped
    assert not server.events

    cached_index.write_bytes(b"invalid new index")
    with pytest.raises(IntegrityError, match="index SHA-256"):
        receipt.map_local_state_dict(cached_index, names=[name])
    assert not server.events
