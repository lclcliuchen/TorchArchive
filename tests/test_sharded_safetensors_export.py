import hashlib
import json
from contextlib import contextmanager
from urllib.parse import quote

import pytest
import torch

from torcharchive import (
    ArchiveError,
    IntegrityError,
    RemoteShardedArchiveReader,
    ShardedArchiveReader,
    export_safetensors_index,
    remote_shards,
    save_state_dict,
    split_archive,
)
from torcharchive.cli import main
from test_remote_shards import _endpoint
from test_s3_shards import _loopback


def _fixture(folder, key=None):
    path = folder / "native.tza"
    manifest = folder / "native.tzm"
    values = {
        "alpha": torch.arange(3, dtype=torch.float32),
        "beta": torch.arange(3, dtype=torch.float32) + 7,
        "extra": torch.ones(24, dtype=torch.uint8),
    }
    save_state_dict(values, path)
    split_archive(
        path, manifest, max_shard_bytes=24, destination_encryption_key=key
    )
    with ShardedArchiveReader(manifest, encryption_key=key) as source:
        files = source.shard_files
        assert len(files) == 2
    return path, manifest, files, values


def _official_values(index):
    safetensors = pytest.importorskip("safetensors.torch")
    weight_map = json.loads(index.read_bytes())["weight_map"]
    return {
        name: safetensors.load_file(index.parent / file)[name]
        for name, file in weight_map.items()
    }


def test_sharded_export_keeps_one_input_open_across_output_boundaries(
    tmp_path, monkeypatch
):
    path, manifest, _, expected = _fixture(tmp_path)
    output = tmp_path / "sharded.safetensors.index.json"
    reference = tmp_path / "single.safetensors.index.json"
    names = ["alpha", "beta"]
    export_safetensors_index(path, reference, names=names, max_shard_bytes=12)

    with ShardedArchiveReader(manifest) as source:
        opened = []
        original = source._open

        @contextmanager
        def tracked(filename, **kwargs):
            opened.append(filename)
            with original(filename, **kwargs) as reader:
                yield reader

        monkeypatch.setattr(source, "_open", tracked)
        export_safetensors_index(
            source, output, names=names, max_shard_bytes=12
        )
        assert opened == [source.info("alpha").shard]
        assert not source._open_archives
        source.verify("alpha")

    assert output.read_bytes() == reference.read_bytes()
    values = _official_values(output)
    assert list(values) == names
    assert all(
        torch.equal(value, expected[name]) for name, value in values.items()
    )


def test_late_failure_keeps_prior_index_and_does_not_publish_generation(
    tmp_path,
):
    _, manifest, files, _ = _fixture(tmp_path)
    output = tmp_path / "selected.json"
    with ShardedArchiveReader(manifest) as source:
        export_safetensors_index(
            source, output, names="alpha", max_shard_bytes=12
        )
    previous = output.read_bytes()
    previous_dirs = set(tmp_path.glob("model-shards-*"))
    data = files[1].read_bytes()
    files[1].write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with ShardedArchiveReader(manifest) as source:
        with pytest.raises(IntegrityError, match="size or SHA-256"):
            export_safetensors_index(
                source, output, names=["alpha", "extra"], max_shard_bytes=24
            )
    assert output.read_bytes() == previous
    assert set(tmp_path.glob("model-shards-*")) == previous_dirs
    assert not list(tmp_path.glob(".torcharchive-safetensors-*"))


def test_sharded_export_rejects_input_alias_and_needs_encryption_consent(
    tmp_path,
):
    pytest.importorskip("cryptography")
    key = bytes(range(32))
    _, manifest, files, expected = _fixture(tmp_path, key)
    output = tmp_path / "selected.json"
    with ShardedArchiveReader(manifest, encryption_key=key) as source:
        with pytest.raises(ValueError, match="plaintext_output=True"):
            export_safetensors_index(source, output, max_shard_bytes=24)
        with pytest.raises(
            ArchiveError, match="outside the source shard directory"
        ):
            export_safetensors_index(
                source,
                files[0].parent / "index.json",
                max_shard_bytes=24,
                plaintext_output=True,
            )
        assert not output.exists()
        export_safetensors_index(
            source,
            output,
            names="beta",
            max_shard_bytes=12,
            plaintext_output=True,
        )
    assert torch.equal(_official_values(output)["beta"], expected["beta"])


def test_remote_native_shards_export_only_selected_checked_payloads(tmp_path):
    _, manifest, files, expected = _fixture(tmp_path)
    output = tmp_path / "model.safetensors.index.json"
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=anchor,
        ) as source:
            export_safetensors_index(
                source, output, names=["beta", "alpha"], max_shard_bytes=12
            )
            assert not source._range_archives
        assert {row[1] for row in requests} == {paths[0], paths[1]}
        assert (
            sum(row[2] == "bytes=0-0" for row in requests if row[1] == paths[1])
            == 1
        )
    official = _official_values(output)
    assert set(official) == {"alpha", "beta"}
    assert all(
        torch.equal(value, expected[name]) for name, value in official.items()
    )


def test_cli_exports_local_and_remote_native_shards(tmp_path):
    _, manifest, files, expected = _fixture(tmp_path)
    local = tmp_path / "local.safetensors.index.json"
    remote = tmp_path / "remote.safetensors.index.json"
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    command = "export-safetensors-index"
    options = [
        "--sharded-source",
        "--max-shard-bytes",
        "12",
        "--manifest-sha256",
        anchor,
    ]
    main([command, str(manifest), str(local), "beta", *options])
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with pytest.raises(SystemExit, match="1"):
            main(
                [
                    command,
                    origin + paths[0],
                    str(remote),
                    "beta",
                    "--http",
                    "--max-shard-bytes",
                    "12",
                    "--manifest-sha256",
                    anchor,
                ]
            )
        assert not requests
        main(
            [
                command,
                origin + paths[0],
                str(remote),
                "beta",
                *options,
                "--http",
                "--range-only",
            ]
        )
        assert {row[1] for row in requests} == {paths[0], paths[1]}
    assert local.read_bytes() == remote.read_bytes()
    assert torch.equal(_official_values(remote)["beta"], expected["beta"])


def test_cli_exports_native_shards_through_the_s3_sdk(tmp_path, monkeypatch):
    _, manifest, files, values = _fixture(tmp_path)
    output = tmp_path / "s3.safetensors.index.json"
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    origin = "/synthetic-models/checkpoints"
    with _loopback() as (server, client):
        stored_manifest = f"{origin}/{manifest.name}"
        manifest_version, _ = server.object(stored_manifest).store(
            manifest.read_bytes()
        )
        uri = f"s3:/{stored_manifest}?versionId={quote(manifest_version, safe='')}"
        path = f"{origin}/{files[0].parent.name}/{files[0].name}"
        source_version, _ = server.object(path).store(files[0].read_bytes())
        original = remote_shards._open_s3_client
        monkeypatch.setattr(
            remote_shards,
            "_open_s3_client",
            lambda timeout, _: original(timeout, client),
        )
        main(
            [
                "export-safetensors-index",
                uri,
                str(output),
                "alpha",
                "--sharded-source",
                "--s3",
                "--range-only",
                "--manifest-sha256",
                anchor,
                "--max-shard-bytes",
                "12",
            ]
        )
        assert {
            (entry[0], entry[2]) for entry in server.events if entry[1] == "GET"
        } == {(stored_manifest, manifest_version), (path, source_version)}
    assert torch.equal(_official_values(output)["alpha"], values["alpha"])
