"""Run archive transport tests against a disposable Redis Unix socket."""

import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    load_state_dict,
    publish_redis_archive,
    repack_archive,
    save_state_dict,
)
from torcharchive._redis import (
    _BLOCK_BYTES,
    _PUBLISH,
    _READ_BLOCKS,
    _location,
    open_redis_archive,
)
from torcharchive.cli import main

redis = pytest.importorskip("redis")
URI = "redis://localhost:6379/0/models%2Fweights"


@pytest.fixture(scope="module")
def redis_server():
    executable = shutil.which("redis-server")
    if executable is None:
        if os.environ.get("TORCHARCHIVE_REQUIRE_REDIS") == "1":
            pytest.fail("redis-server is required by this test run")
        pytest.skip("redis-server is required for isolated transport tests")
    with tempfile.TemporaryDirectory(prefix="tzredis-", dir="/tmp") as folder:
        socket = Path(folder) / "redis.sock"
        with (Path(folder) / "redis.log").open("w+b") as log:
            server = subprocess.Popen(
                [
                    executable,
                    "--port",
                    "0",
                    "--unixsocket",
                    str(socket),
                    "--unixsocketperm",
                    "700",
                    "--save",
                    "",
                    "--appendonly",
                    "no",
                    "--dir",
                    folder,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            client = redis.Redis(unix_socket_path=str(socket), socket_timeout=2)
            try:
                deadline = time.monotonic() + 5
                while server.poll() is None and time.monotonic() < deadline:
                    try:
                        client.ping()
                    except redis.exceptions.ConnectionError:
                        time.sleep(0.01)
                    else:
                        break
                else:
                    log.seek(0)
                    pytest.fail(
                        f"Redis test process did not start: {log.read().decode(errors='replace')}"
                    )
                yield client
            finally:
                client.close()
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=3)


@pytest.fixture
def client(redis_server):
    redis_server.flushdb()
    return redis_server


def test_seekable_redis_archive_preserves_values_and_dtypes(client, tmp_path):
    source = tmp_path / "inputs.tza"
    expected = {
        "large": torch.arange(_BLOCK_BYTES + 31, dtype=torch.int32),
        "small": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "empty": torch.empty(0, dtype=torch.int16),
    }
    save_state_dict(expected, source)
    publish_redis_archive(source, URI, redis_client=client)
    with ArchiveReader(URI, redis=True, redis_client=client) as reader:
        assert list(reader) == list(expected)
        for name, tensor in expected.items():
            torch.testing.assert_close(reader[name], tensor)
        reader.verify()
    actual = load_state_dict(URI, redis=True, redis_client=client)
    assert tuple(actual) == tuple(expected)
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor)


def test_reads_can_unpack_encrypted_redis_payloads(client, tmp_path):
    pytest.importorskip("cryptography")
    key = bytes(range(32))
    source, result = tmp_path / "inputs.tze", tmp_path / "chosen.tze"
    first = torch.arange(20, dtype=torch.bfloat16)
    save_state_dict(
        {"first": first, "second": torch.ones(4)}, source, encryption_key=key
    )
    publish_redis_archive(source, URI, redis_client=client, encryption_key=key)
    stream = open_redis_archive(URI, client=client)
    try:
        assert stream.read(source.stat().st_size) == source.read_bytes()
    finally:
        stream.close()
    repack_archive(
        URI,
        result,
        redis=True,
        redis_client=client,
        names=["first"],
        source_encryption_key=key,
    )
    with ArchiveReader(result, encryption_key=key) as reader:
        assert list(reader) == ["first"]
        torch.testing.assert_close(reader["first"], first)


def test_refresh_never_mixes_archive_generations(client, tmp_path):
    first = tmp_path / "older.tza"
    second = tmp_path / "newer.tza"
    save_state_dict({"x": torch.zeros(9)}, first)
    save_state_dict({"x": torch.ones(9)}, second)
    publish_redis_archive(first, URI, redis_client=client)
    with ArchiveReader(URI, redis=True, redis_client=client) as reader:
        with pytest.raises(ArchiveError, match="already exists"):
            publish_redis_archive(second, URI, redis_client=client)
        torch.testing.assert_close(reader["x"], torch.zeros(9))
        publish_redis_archive(second, URI, overwrite=True, redis_client=client)
        with pytest.raises(IntegrityError, match="changed"):
            reader.read("x")
    actual = load_state_dict(URI, redis=True, redis_client=client)
    torch.testing.assert_close(actual["x"], torch.ones(9))
    assert not client.keys("torcharchive:*:staging:*")


def test_invalid_staged_payload_leaves_the_prior_publication_intact(
    client, tmp_path
):
    source = tmp_path / "good.tza"
    replacement = tmp_path / "bad.tza"
    save_state_dict({"x": torch.arange(9)}, source)
    publish_redis_archive(source, URI, redis_client=client)
    corrupt = bytearray(source.read_bytes())
    with ArchiveReader(source) as reader:
        corrupt[reader.info("x").offset] ^= 1
    replacement.write_bytes(corrupt)
    with pytest.raises(IntegrityError, match="SHA-256"):
        publish_redis_archive(
            replacement, URI, overwrite=True, redis_client=client
        )
    with ArchiveReader(URI, redis=True, redis_client=client) as reader:
        torch.testing.assert_close(reader["x"], torch.arange(9))
    assert not client.keys("torcharchive:*:staging:*")


def test_missing_block_reports_corruption_without_advancing_the_reader(
    client, tmp_path
):
    source = tmp_path / "good.tza"
    save_state_dict({"x": torch.arange(9)}, source)
    publish_redis_archive(source, URI, redis_client=client)
    key, _ = _location(URI)
    stream = open_redis_archive(URI, client=client)
    try:
        client.hdel(key, "b:0")
        with pytest.raises(IntegrityError, match="Missing or truncated"):
            stream.read(2)
        assert stream.tell() == 0
    finally:
        stream.close()


def test_publication_recovers_after_lost_commit_reply(
    client, tmp_path, monkeypatch
):
    source = tmp_path / "good.tza"
    save_state_dict({"x": torch.arange(3)}, source)
    evaluate = client.eval
    lost_replies = []

    def lose_publish_reply(command, *args):
        result = evaluate(command, *args)
        if command == _PUBLISH:
            lost_replies.append(result)
            raise redis.exceptions.ConnectionError("injected lost reply")
        return result

    monkeypatch.setattr(client, "eval", lose_publish_reply)
    publish_redis_archive(source, URI, redis_client=client)
    assert lost_replies == [1]
    torch.testing.assert_close(
        load_state_dict(URI, redis=True, redis_client=client)["x"],
        torch.arange(3),
    )


def test_concurrent_publishers_cannot_overwrite_each_other_by_default(
    client, tmp_path
):
    paths = []
    for index in range(2):
        source = tmp_path / f"{index}.tza"
        save_state_dict({"x": torch.tensor([index])}, source)
        paths.append(source)

    def publish(archive):
        try:
            publish_redis_archive(archive, URI, redis_client=client)
        except ArchiveError as error:
            assert "already exists" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(publish, paths))
    assert results.count(True) == 1
    actual = load_state_dict(URI, redis=True, redis_client=client)["x"]
    assert actual.item() == results.index(True)
    assert not client.keys("torcharchive:*:staging:*")


def test_redis_cli_can_cache_verify_and_extract(
    client, tmp_path, monkeypatch, capsys
):
    source = tmp_path / "good.tza"
    result = tmp_path / "result.pt"
    save_state_dict({"x": torch.arange(3)}, source)
    monkeypatch.setattr(
        "torcharchive._redis._redis_client", lambda **options: client
    )
    monkeypatch.setattr(client, "close", lambda: None)
    main(["publish-redis", str(source), URI])
    assert "Published verified Redis archive" in capsys.readouterr().out
    main(["verify", URI, "--redis"])
    assert "Verified 1 tensor(s)" in capsys.readouterr().out
    main(["unpack", URI, str(result), "--redis"])
    torch.testing.assert_close(
        torch.load(result, weights_only=True)["x"], torch.arange(3)
    )


@pytest.mark.parametrize(
    "uri",
    [
        "http://localhost/0/archive",
        "redis://localhost/archive",
        "redis://localhost/zero/archive",
        "redis://localhost/0/",
        "redis://localhost:0/0/archive",
        "redis://localhost/0/archive?ssl_cert_reqs=none",
        "redis://localhost/0/%GG",
    ],
)
def test_invalid_redis_locations_fail_before_connecting(uri):
    with pytest.raises(ValueError):
        _location(uri)


def test_tls_uri_decodes_credentials_without_mixing_them_into_the_storage_key():
    key, options = _location(
        "rediss://user:sample%40token@localhost:6380/3/model"
    )
    assert key == _location("redis://localhost/0/model")[0]
    assert options == {
        "host": "localhost",
        "port": 6380,
        "db": 3,
        "username": "user",
        "password": "sample@token",
        "ssl": True,
        "decode_responses": False,
    }


@pytest.mark.parametrize("encrypted", [False, True])
def test_redis_prefetch_workers_share_a_generation_on_independent_cursors(
    client, tmp_path, monkeypatch, encrypted
):
    if encrypted:
        pytest.importorskip("cryptography")
    key = b"r" * 32 if encrypted else None
    source = tmp_path / "checkpoint"
    values = {
        "large": torch.arange(_BLOCK_BYTES * 9 + 57, dtype=torch.uint8),
        "tail": torch.arange(12, dtype=torch.int16),
    }
    save_state_dict(values, source, encryption_key=key)
    publish_redis_archive(source, URI, redis_client=client, encryption_key=key)
    evaluate = client.eval
    barrier = threading.Barrier(2, timeout=3)
    lock = threading.Lock()
    manifests = []
    threads = set()

    def observe(script, *args):
        if script != _READ_BLOCKS:
            return evaluate(script, *args)
        with lock:
            manifests.append(args[2])
            threads.add(threading.get_ident())
            wait = len(manifests) <= 2
        if wait:
            barrier.wait()
        return evaluate(script, *args)

    with ArchiveReader(
        URI,
        redis=True,
        redis_client=client,
        encryption_key=key,
        prefetch_workers=2,
    ) as archive:
        monkeypatch.setattr(client, "eval", observe)
        output = archive.load_state_dict()
        assert not archive._tensor_streams
    assert len(threads) == 2 and len(set(manifests)) == 1
    assert list(output) == list(values)
    assert all(output[name].equal(value) for name, value in values.items())


def test_redis_prefetch_cannot_adopt_the_replacement_generation(
    client, tmp_path
):
    older, newer = tmp_path / "older.tza", tmp_path / "newer.tza"
    save_state_dict(
        {"first": torch.zeros(_BLOCK_BYTES * 5, dtype=torch.uint8)}, older
    )
    save_state_dict(
        {"first": torch.ones(_BLOCK_BYTES * 5, dtype=torch.uint8)}, newer
    )
    publish_redis_archive(older, URI, redis_client=client)
    with ArchiveReader(
        URI, redis=True, redis_client=client, prefetch_workers=2
    ) as pinned:
        publish_redis_archive(newer, URI, redis_client=client, overwrite=True)
        with pytest.raises(IntegrityError, match="changed"):
            pinned.load_state_dict()
        assert pinned._active_payload_read is None
        with pytest.raises(IntegrityError, match="changed"):
            dict(pinned.iter_tensors())
        assert not pinned._tensor_streams
    with ArchiveReader(
        URI, redis=True, redis_client=client, prefetch_workers=2
    ) as current:
        assert torch.all(current.load_state_dict()["first"] == 1)


def test_closing_prefetched_redis_stream_closes_owned_client_once(
    client, tmp_path, monkeypatch
):
    from torcharchive import _redis

    source = tmp_path / "weights.tza"
    first = torch.arange(_BLOCK_BYTES * 4 + 32, dtype=torch.uint8)
    save_state_dict({"first": first, "second": first.clone()}, source)
    publish_redis_archive(source, URI, redis_client=client)
    closes = []
    monkeypatch.setattr(_redis, "_redis_client", lambda **_options: client)
    monkeypatch.setattr(client, "close", lambda: closes.append(True))

    with ArchiveReader(URI, redis=True, prefetch_workers=2) as archive:
        stream = archive.iter_tensors()
        try:
            name, value = next(stream)
            assert name == "first" and value.equal(first)
            assert not closes and archive._tensor_streams
            archive.close()
            assert closes == [True] and not archive._tensor_streams
            with pytest.raises(ValueError, match="closed"):
                next(stream)
        finally:
            stream.close()
    assert closes == [True]


def test_redis_returns_only_requested_bytes_across_block_boundaries(
    client, tmp_path, monkeypatch
):
    source = tmp_path / "range.tza"
    values = torch.arange(_BLOCK_BYTES * 2 + 29, dtype=torch.uint8)
    save_state_dict({"values": values}, source)
    publish_redis_archive(source, URI, redis_client=client)
    raw = source.read_bytes()
    evaluate = client.eval
    payload_lengths = []

    def observe(script, *args):
        result = evaluate(script, *args)
        if script == _READ_BLOCKS:
            payload_lengths.append([len(part) for part in result])
        return result

    monkeypatch.setattr(client, "eval", observe)
    with closing(open_redis_archive(URI, client=client)) as stream:
        stream.seek(_BLOCK_BYTES - 2)
        assert stream.read(7) == raw[_BLOCK_BYTES - 2 : _BLOCK_BYTES + 5]
        assert payload_lengths.pop() == [2, 5]
        stream.seek(-11, os.SEEK_END)
        assert stream.read(12) == raw[-11:]
        assert payload_lengths.pop() == [11]


def test_redis_subrange_still_rejects_a_truncated_source_block(
    client, tmp_path
):
    source = tmp_path / "range.tza"
    save_state_dict(
        {"weights": torch.arange(_BLOCK_BYTES, dtype=torch.uint8)}, source
    )
    publish_redis_archive(source, URI, redis_client=client)
    key, _ = _location(URI)
    original = client.hget(key, "b:0")
    with closing(open_redis_archive(URI, client=client)) as stream:
        client.hset(key, "b:0", original[:-1])
        with pytest.raises(
            IntegrityError, match="Missing or truncated Redis archive block"
        ):
            stream.read(1)
        assert stream.tell() == 0
        client.hset(key, "b:0", original)
        assert stream.read(1) == original[:1]


def test_sequential_redis_tensor_stream_groups_adjacent_selected_ranges(
    client, tmp_path, monkeypatch
):
    source = tmp_path / "weights.tza"
    values = {
        "a": torch.arange(195, dtype=torch.float32),
        "b": torch.arange(299, dtype=torch.int16),
        "unused": torch.zeros(_BLOCK_BYTES * 2, dtype=torch.uint8),
        "tail": torch.arange(9, dtype=torch.float16),
    }
    save_state_dict(values, source)
    publish_redis_archive(source, URI, redis_client=client)
    evaluate = client.eval
    replies = []

    def observe(script, *args):
        result = evaluate(script, *args)
        if script == _READ_BLOCKS:
            replies.append(sum(len(part) for part in result))
        return result

    with ArchiveReader(URI, redis=True, redis_client=client) as archive:
        monkeypatch.setattr(client, "eval", observe)
        result = dict(
            archive.iter_tensors(("a", "b", "tail"), prefetch_workers=1)
        )
        assert not archive._tensor_streams
        streamed = replies.copy()
        replies.clear()
        archive.verify(("a", "b", "tail"))
    assert list(result) == ["a", "b", "tail"]
    assert all(result[name].equal(values[name]) for name in result)
    assert (
        streamed
        == replies
        == [
            values["a"].nbytes + values["b"].nbytes,
            values["tail"].nbytes,
        ]
    )


def test_encrypted_redis_state_loads_merge_authenticated_ciphertext_frames(
    client, tmp_path, monkeypatch
):
    framing = pytest.importorskip("torcharchive._aead")
    from torcharchive.format import HEADER

    source = tmp_path / "ciphertext.tze"
    key = b"q" * 32
    frame = framing.BLOCK_BYTES
    values = {
        "first": torch.arange(frame - HEADER.size, dtype=torch.uint8),
        "second": torch.arange(frame * 3, dtype=torch.uint8),
        "unselected": torch.zeros(frame, dtype=torch.uint8),
    }
    save_state_dict(values, source, encryption_key=key)
    publish_redis_archive(source, URI, redis_client=client, encryption_key=key)
    evaluate = client.eval
    replies = []

    def observe(script, *args):
        result = evaluate(script, *args)
        if script == _READ_BLOCKS:
            replies.append(sum(len(part) for part in result))
        return result

    with ArchiveReader(
        URI, redis=True, redis_client=client, encryption_key=key
    ) as archive:
        monkeypatch.setattr(client, "eval", observe)
        result = archive.load_state_dict(("first", "second"))
    assert all(result[name].equal(values[name]) for name in result)
    assert replies == [
        (frame + framing.TAG_BYTES) * 3,
        frame + framing.TAG_BYTES,
    ]
