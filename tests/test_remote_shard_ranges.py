import hashlib
from urllib.parse import quote

import pytest
import torch

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    RemoteShardedArchiveReader,
    ShardedArchiveReader,
    merge_sharded_archive,
    save_state_dict,
    split_archive,
)
from torcharchive.archive import CHUNK_BYTES
from torcharchive.cli import main
from test_remote_shards import _endpoint
from test_s3_shards import _loopback

_KEY = bytes(range(32))


def _checkpoint(folder, key=None):
    selected = torch.arange(3, dtype=torch.float32)
    large = torch.full((3 * CHUNK_BYTES + 777,), 19, dtype=torch.uint8)
    source = folder / "checkpoint.tza"
    manifest = folder / "model.tzm"
    save_state_dict({"selected": selected, "large": large}, source)
    split_archive(
        source,
        manifest,
        max_shard_bytes=4 * CHUNK_BYTES,
        destination_encryption_key=key,
    )
    with ShardedArchiveReader(manifest, encryption_key=key) as reader:
        files = reader.shard_files
    assert len(files) == 1
    fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return manifest, files, fingerprint, selected


@pytest.mark.parametrize("key", [None, _KEY])
def test_http_reads_selected_native_ranges_and_merges(key, tmp_path):
    if key is not None:
        pytest.importorskip("cryptography")
    manifest, files, fingerprint, expected = _checkpoint(tmp_path, key)
    output = tmp_path / "output.tza"
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            encryption_key=key,
            range_only=True,
            expected_manifest_sha256=fingerprint,
        ) as reader:
            merge_sharded_archive(reader, output, names="selected")
        selected_bytes = sum(
            item[4] for item in requests if item[1] == paths[1]
        )
        assert 0 < selected_bytes < files[0].stat().st_size * 0.5
        if key is None:
            assert selected_bytes < 1024
    with ArchiveReader(output, encryption_key=key) as restored:
        assert list(restored) == ["selected"]
        assert torch.equal(restored["selected"], expected)


def test_http_rejects_bad_manifest_and_payload_before_output_publication(
    tmp_path,
):
    manifest, files, fingerprint, expected = _checkpoint(tmp_path)
    with ArchiveReader(files[0]) as archive:
        chosen_at = archive.info("selected").offset
        unused_at = archive.info("large").offset
    output = tmp_path / "prior.tza"
    output.write_bytes(b"prior")
    with _endpoint(manifest, files) as (origin, paths, data, _, requests):
        location = origin + paths[0]
        with pytest.raises(ValueError, match="trusted manifest"):
            RemoteShardedArchiveReader(location, http=True, range_only=True)
        assert not requests
        with pytest.raises(IntegrityError, match="trusted fingerprint"):
            RemoteShardedArchiveReader(
                location,
                http=True,
                range_only=True,
                expected_manifest_sha256="0" * 64,
            )
        assert {request[1] for request in requests} == {paths[0]}
        shard = data[paths[1]]
        data[paths[1]] = shard[:unused_at] + b"\x00" + shard[unused_at + 1 :]
        args = [
            "merge-shards",
            location,
            str(output),
            "selected",
            "--http",
            "--range-only",
            "--manifest-sha256",
            fingerprint,
        ]
        main(args)
        with ArchiveReader(output) as restored:
            assert torch.equal(restored["selected"], expected)
        previous = output.read_bytes()
        data[paths[1]] = shard[:chosen_at] + b"\x01" + shard[chosen_at + 1 :]
        with pytest.raises(SystemExit, match="1"):
            main(args)
        assert output.read_bytes() == previous
        assert not list(tmp_path.glob(".torcharchive-merge-*"))
        with pytest.raises(IntegrityError, match="SHA-256"):
            with RemoteShardedArchiveReader(location, http=True) as reader:
                reader.read("selected")


def test_range_reader_closes_open_payload_cursor(tmp_path):
    manifest, files, fingerprint, _ = _checkpoint(tmp_path)
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=fingerprint,
        ) as reader:
            stream = reader.iter_bytes("large", chunk_bytes=16)
            assert next(stream) == bytes([19]) * 16
            reader.close()
            before = len(requests)
            with pytest.raises(ValueError, match="closed"):
                next(stream)
            assert len(requests) == before


def test_trusted_manifest_rejects_a_substituted_shard_index(tmp_path):
    manifest, files, fingerprint, expected = _checkpoint(tmp_path)
    replacement = tmp_path / "replaced.tza"
    with ArchiveReader(files[0]) as original:
        payload = original.read("large")
        first = original.info("selected").offset
    save_state_dict({"selected": expected + 1, "large": payload}, replacement)
    assert replacement.stat().st_size == files[0].stat().st_size
    with _endpoint(manifest, files) as (origin, paths, data, _, requests):
        data[paths[1]] = replacement.read_bytes()
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=fingerprint,
        ) as reader:
            with pytest.raises(
                IntegrityError, match="disagrees with its manifest"
            ):
                reader.read("selected")
        assert all(
            entry[2] != f"bytes={first}-{first + expected.nbytes - 1}"
            for entry in requests
            if entry[1] == paths[1]
        )


def test_versioned_s3_selected_ranges_reuse_observed_exact_version(tmp_path):
    manifest, files, fingerprint, expected = _checkpoint(tmp_path)
    file = files[0]
    root = "/synthetic-models/checkpoint"
    manifest_path = f"{root}/{manifest.name}"
    shard_path = f"{root}/{file.parent.name}/{file.name}"
    with _loopback() as (server, client):
        version, _ = server.object(manifest_path).store(manifest.read_bytes())
        shard_obj = server.object(shard_path)
        prior_version, _ = shard_obj.store(file.read_bytes())
        manifest_url = (
            f"s3:/{manifest_path}?versionId={quote(version, safe='')}"
        )
        with RemoteShardedArchiveReader(
            manifest_url,
            s3=True,
            s3_client=client,
            range_only=True,
            expected_manifest_sha256=fingerprint,
        ) as reader:
            assert torch.equal(reader.read("selected"), expected)
            shard_obj.store(b"another current version")
            server.events.clear()
            assert torch.equal(reader.read("selected"), expected)
            gets = [entry for entry in server.events if entry[1] == "GET"]
            assert gets and all(
                entry[:3] == (shard_path, "GET", prior_version)
                for entry in gets
            )
            assert sum(entry[4] - entry[3] + 1 for entry in gets) < 1024
