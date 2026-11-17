import hashlib
import json
import struct
from threading import Event
from urllib.parse import parse_qs, urlsplit

import pytest
import torch

from torcharchive import (
    IntegrityError,
    RemoteSafetensorsIndexReader,
    S3PublicationCancelled,
    S3PublicationConflict,
    publish_s3_safetensors,
    save_state_dict,
)
from torcharchive.cli import main
from test_s3_shards import _loopback

INDEX = "s3://synthetic-models/with%20spaces/model.safetensors.index.json"
INDEX_PATH = "/synthetic-models/with spaces/model.safetensors.index.json"
OBJECT_ROOT = INDEX_PATH.rpartition("/")[0]
MIB = 1 << 20


@pytest.fixture
def loopback():
    with _loopback() as endpoint:
        yield endpoint


def _fixture(path, *, fill=7, width=1024, key=None):
    state = {
        "a.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "b.bias": torch.tensor([0x7FC1, -32768], dtype=torch.int16).view(
            torch.bfloat16
        ),
        "z.large": torch.full((width,), fill, dtype=torch.uint8),
    }
    save_state_dict(state, path, encryption_key=key)
    return state


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _bits(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def _open(result, client):
    return RemoteSafetensorsIndexReader(
        result.index_version_uri,
        s3=True,
        s3_client=client,
        expected_index_sha256=result.index.sha256,
        shard_identities=result.shard_identities,
        tensor_sha256=result.tensor_sha256,
    )


def test_publish_selected_official_shards_before_manifest_and_reuse(
    tmp_path, loopback
):
    safe_torch = pytest.importorskip("safetensors.torch")
    source = tmp_path / "source.tza"
    state = _fixture(source)
    server, client = loopback
    names = ["b.bias", "a.weight"]

    result = publish_s3_safetensors(
        source, INDEX, names=names, max_shard_bytes=48, s3_client=client
    )
    assert result.reused_shards == 0 and len(result.shards) == 2
    index = server.object(INDEX_PATH)
    assert result.index.version_id == index.current
    assert parse_qs(urlsplit(result.index_version_uri).query) == {
        "versionId": [index.current]
    }
    assert result.index.sha256 == _sha(index.data)
    mapping = json.loads(index.data)
    assert list(mapping["weight_map"]) == sorted(names)
    assert mapping["metadata"] == {"total_size": 52}
    assert set(mapping["weight_map"].values()) == {
        shard.member for shard in result.shards
    }
    for number, shard in enumerate(result.shards):
        obj = server.object(f"{OBJECT_ROOT}/{shard.member}")
        assert shard.member == f"safetensors-blobs/{_sha(obj.data)}.safetensors"
        assert obj.current == shard.publication.version_id
        prefix = 8 + struct.unpack_from("<Q", obj.data)[0]
        assert shard.header_sha256 == _sha(obj.data[:prefix])
        path = tmp_path / f"download-{number}.safetensors"
        path.write_bytes(obj.data)
        loaded = safe_torch.load_file(path)
        assert all(
            torch.equal(_bits(tensor), _bits(state[name]))
            for name, tensor in loaded.items()
        )
    commits = [event for event in server.events if event[1] == "PUT"]
    assert [event[0] for event in commits] == [
        *(f"{OBJECT_ROOT}/{shard.member}" for shard in result.shards),
        INDEX_PATH,
    ]
    assert all(event[2:4] == (None, "*") for event in commits)
    before_index = server.events[: server.events.index(commits[-1])]
    for shard in result.shards:
        assert any(
            event[:3]
            == (
                f"{OBJECT_ROOT}/{shard.member}",
                "GET",
                shard.publication.version_id,
            )
            for event in before_index
        )
    with _open(result, client) as reader:
        loaded = reader.load_state_dict(names)
        assert list(loaded) == names
        assert all(
            torch.equal(_bits(tensor), _bits(state[name]))
            for name, tensor in loaded.items()
        )

    server.events.clear()
    repeated = publish_s3_safetensors(
        source, INDEX, names=names, max_shard_bytes=48, s3_client=client
    )
    assert (
        repeated.index.version_id == result.index.version_id
        and repeated.index.parts == 0
    )
    assert repeated.reused_shards == 2
    assert not any(
        event[1] in {"PUT", "CREATE", "COMPLETE"} for event in server.events
    )


def test_replacement_keeps_old_exact_index_and_shards_readable(
    tmp_path, loopback
):
    server, client = loopback
    first, second = tmp_path / "first.tza", tmp_path / "second.tza"
    prior = _fixture(first, fill=7)
    updated = _fixture(second, fill=25)
    old = publish_s3_safetensors(
        first, INDEX, max_shard_bytes=1024, s3_client=client
    )
    current = publish_s3_safetensors(
        second,
        INDEX,
        max_shard_bytes=1024,
        s3_client=client,
        if_match=old.index.etag,
    )
    assert old.index.version_id != current.index.version_id
    assert current.reused_shards == 1
    old_only = next(
        shard
        for shard in old.shards
        if shard.member not in {item.member for item in current.shards}
    )
    server.object(f"{OBJECT_ROOT}/{old_only.member}").store(
        b"later object version at same key"
    )
    with _open(old, client) as reader:
        torch.testing.assert_close(reader.read("z.large"), prior["z.large"])
    with _open(current, client) as reader:
        torch.testing.assert_close(reader.read("z.large"), updated["z.large"])
    assert server.object(INDEX_PATH).current == current.index.version_id


def test_late_current_shard_change_prevents_conditional_index_write(
    tmp_path, loopback
):
    server, client = loopback
    first, update = tmp_path / "old.tza", tmp_path / "update.tza"
    _fixture(first, fill=5)
    _fixture(update, fill=11)
    prior = publish_s3_safetensors(
        first, INDEX, max_shard_bytes=1024, s3_client=client
    )
    original = server.object(INDEX_PATH).data
    changed = []

    def mutate_after_readback(path, method, obj):
        if (
            method == "GET"
            and path != INDEX_PATH
            and "/safetensors-blobs/" in path
            and not changed
        ):
            changed.append(path)
            obj.store(b"changed after exact-version readback")

    server.after = mutate_after_readback
    server.events.clear()
    with pytest.raises(
        S3PublicationConflict, match="changed before publishing"
    ):
        publish_s3_safetensors(
            update,
            INDEX,
            max_shard_bytes=1024,
            if_match=prior.index.etag,
            s3_client=client,
        )
    assert changed and server.object(INDEX_PATH).data == original
    assert not any(event[:2] == (INDEX_PATH, "PUT") for event in server.events)


def test_source_change_before_manifest_commit_preserves_index(
    tmp_path, loopback
):
    server, client = loopback
    source, updated = tmp_path / "old.tza", tmp_path / "new.tza"
    _fixture(source)
    _fixture(updated, fill=55)
    original = publish_s3_safetensors(
        source, INDEX, max_shard_bytes=1024, s3_client=client
    )
    previous = server.object(INDEX_PATH).data
    changed = False

    def change_native_source(path, method, obj):
        nonlocal changed
        if method == "GET" and path != INDEX_PATH and not changed:
            changed = True
            with updated.open("ab") as file:
                file.write(b"source replaced during readback")

    server.after = change_native_source
    with pytest.raises(IntegrityError, match="Input file changed"):
        publish_s3_safetensors(
            updated,
            INDEX,
            max_shard_bytes=1024,
            if_match=original.index.etag,
            s3_client=client,
        )
    assert changed and server.object(INDEX_PATH).data == previous


def test_multipart_abort_keeps_index_and_retry_reuses_completed_blob(
    tmp_path, loopback
):
    server, client = loopback
    source = tmp_path / "big.tza"
    width = 5 * MIB + 19
    expected = _fixture(source, width=width)
    cancel = Event()

    def cancel_after_part(path, method, obj):
        if method == "PUT":
            obj.on_part = cancel.set

    server.before = cancel_after_part
    with pytest.raises(S3PublicationCancelled):
        publish_s3_safetensors(
            source,
            INDEX,
            max_shard_bytes=width,
            s3_client=client,
            multipart_threshold=MIB,
            part_size=5 * MIB,
            cancel=cancel,
        )
    assert server.object(INDEX_PATH).data is None
    assert any(event[1] == "ABORT" for event in server.events)
    assert all(not obj.uploads for obj in server.objects.values())
    server.before = lambda *args: None
    result = publish_s3_safetensors(
        source,
        INDEX,
        max_shard_bytes=width,
        s3_client=client,
        multipart_threshold=MIB,
        part_size=5 * MIB,
    )
    assert result.reused_shards == 1
    big = next(shard for shard in result.shards if shard.publication.parts == 2)
    assert big.publication.size > width
    with _open(result, client) as reader:
        torch.testing.assert_close(reader.read("z.large"), expected["z.large"])


def test_conflicting_final_index_replacement_keeps_concurrent_writer(
    tmp_path, loopback
):
    server, client = loopback
    source, changed = tmp_path / "source.tza", tmp_path / "changed.tza"
    _fixture(source)
    _fixture(changed, fill=19)
    prior = publish_s3_safetensors(
        source, INDEX, max_shard_bytes=1024, s3_client=client
    )

    def replace_index(path, method, item):
        if path == INDEX_PATH and method == "PUT":
            item.store(b"some other writer published first")

    server.before = replace_index
    with pytest.raises(S3PublicationConflict, match="condition failed"):
        publish_s3_safetensors(
            changed,
            INDEX,
            max_shard_bytes=1024,
            if_match=prior.index.etag,
            s3_client=client,
        )
    assert (
        server.object(INDEX_PATH).data == b"some other writer published first"
    )


def test_missing_real_object_version_stops_before_index_put(tmp_path, loopback):
    server, client = loopback
    source = tmp_path / "source.tza"
    _fixture(source)

    def unversioned(path, method, item):
        if method != "PUT" or path == INDEX_PATH:
            return

        def store(data):
            tag = f'"{_sha(data)[:32]}"'
            item.versions["null"] = (tag, data)
            item.current = "null"
            return "null", tag

        item.store = store

    server.before = unversioned
    with pytest.raises(IntegrityError, match="non-null object version ID"):
        publish_s3_safetensors(
            source, INDEX, max_shard_bytes=1024, s3_client=client
        )
    assert server.object(INDEX_PATH).data is None
    assert not any(event[1] == "GET" for event in server.events)


def test_cli_publication_receipt_and_plaintext_authorization(
    tmp_path, loopback, monkeypatch, capsys
):
    pytest.importorskip("torcharchive._aead")
    from torcharchive import safetensors_publish

    _, client = loopback
    source, keyfile = tmp_path / "protected.tze", tmp_path / "key"
    key = bytes(range(32))
    keyfile.write_bytes(key)
    _fixture(source, key=key)
    original = safetensors_publish._open_s3_client

    def via_loopback(timeout, ignored, **options):
        return original(timeout, client, **options)

    monkeypatch.setattr(safetensors_publish, "_open_s3_client", via_loopback)
    command = [
        "publish-s3-safetensors",
        str(source),
        INDEX,
        "a.weight",
        "--max-shard-bytes",
        "1024",
        "--key-file",
        str(keyfile),
    ]
    with pytest.raises(SystemExit) as error:
        main(command)
    assert error.value.code == 1 and "plaintext" in capsys.readouterr().err
    main([*command, "--plaintext-output"])
    receipt = json.loads(capsys.readouterr().out)
    assert "?versionId=version%2B1%3D" in receipt["index_version_uri"]
    assert list(receipt["tensor_sha256"]) == ["a.weight"]
    assert (
        list(receipt["shard_identities"].values())[0]["version_id"]
        == "version+1="
    )
