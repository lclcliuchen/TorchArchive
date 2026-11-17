import hashlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from torcharchive import ArchiveReader, save_state_dict


def _run(arguments, payload, *, check=True):
    return subprocess.run(
        [sys.executable, "-m", "torcharchive", *arguments],
        input=payload,
        capture_output=True,
        check=check,
        timeout=15,
    )


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "source.tza"
    values = {
        "weight": torch.arange(19, dtype=torch.float32),
        "unused": torch.ones(4),
    }
    save_state_dict(values, path)
    return path, values


def test_verify_and_list_use_stdin_cap_and_exact_length(archive, tmp_path):
    path, _ = archive
    wire = path.read_bytes()
    size = str(len(wire))
    digest = hashlib.sha256(wire).hexdigest()
    verified = _run(
        [
            "verify",
            "-",
            "weight",
            "--max-stream-bytes",
            size,
            "--stream-sha256",
            digest,
            "--spool-dir",
            str(tmp_path),
        ],
        wire,
    )
    assert verified.stdout == b"Verified 1 tensor(s)\n"
    listed = _run(
        [
            "list",
            "-",
            "--index-digest",
            "--stream-bytes",
            size,
            "--stream-sha256",
            digest,
        ],
        wire + b"next frame",
    )
    with ArchiveReader(path) as direct:
        assert listed.stdout.decode().strip() == direct.index_sha256


def test_numpy_and_pytorch_cli_publish_verified_stdin_outputs(
    archive, tmp_path
):
    path, values = archive
    wire = path.read_bytes()
    target = tmp_path / "weight.npy"
    incumbent = b"existing output"
    target.write_bytes(incumbent)
    failed = _run(
        [
            "export-numpy",
            "-",
            str(target),
            "weight",
            "--max-stream-bytes",
            str(len(wire) - 1),
        ],
        wire,
        check=False,
    )
    assert failed.returncode == 1 and b"byte limit" in failed.stderr
    assert target.read_bytes() == incumbent
    digest = hashlib.sha256(wire).hexdigest()
    _run(
        [
            "export-numpy",
            "-",
            str(target),
            "weight",
            "--stream-bytes",
            str(len(wire)),
            "--stream-sha256",
            digest,
        ],
        wire,
    )
    restored = np.load(target, mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(restored, values["weight"].numpy())

    checkpoint = tmp_path / "restored.pt"
    _run(
        [
            "unpack",
            "-",
            str(checkpoint),
            "weight",
            "--max-stream-bytes",
            str(len(wire)),
        ],
        wire,
    )
    selected = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert list(selected) == ["weight"] and selected["weight"].equal(
        values["weight"]
    )


def test_stream_flags_require_standard_input_and_an_explicit_bound(archive):
    path, _ = archive
    unbounded = _run(["verify", "-"], b"", check=False)
    assert (
        unbounded.returncode == 1
        and b"byte limit or an exact length" in unbounded.stderr
    )
    wrong_source = _run(
        ["verify", str(path), "--stream-bytes", str(path.stat().st_size)],
        b"",
        check=False,
    )
    assert (
        wrong_source.returncode == 1 and b"require '-'" in wrong_source.stderr
    )


def test_pack_stdout_and_unpack_stdin_preserve_encrypted_state(
    archive, tmp_path
):
    pytest.importorskip("cryptography")
    _, state = archive
    checkpoint, restored, key = [
        tmp_path / name for name in ("input.pt", "restored.pt", "state.key")
    ]
    torch.save(state, checkpoint)
    key.write_bytes(bytes(range(32)))
    output = _run(
        [
            "pack",
            str(checkpoint),
            "-",
            "--compression",
            "zlib",
            "--encode-workers",
            "2",
            "--key-file",
            str(key),
        ],
        b"",
    )
    assert output.stdout.startswith(b"TZE") and not output.stderr
    _run(
        [
            "unpack",
            "-",
            str(restored),
            "--stream-bytes",
            str(len(output.stdout)),
            "--stream-sha256",
            hashlib.sha256(output.stdout).hexdigest(),
            "--key-file",
            str(key),
        ],
        output.stdout,
    )
    result = torch.load(restored, map_location="cpu", weights_only=True)
    assert result.keys() == state.keys()
    assert all(result[name].equal(value) for name, value in state.items())


def test_pack_stdout_rejects_invalid_state_and_input_descriptor(
    archive, tmp_path
):
    _, state = archive
    source = tmp_path / "state.pt"
    torch.save(list(state.values()), source)
    bad = _run(["pack", str(source), "-"], b"", check=False)
    assert bad.returncode == 1 and not bad.stdout
    assert b"Expected a mapping" in bad.stderr

    torch.save(state, source)
    original = source.read_bytes()
    with source.open("ab") as output:
        failed = subprocess.run(
            [sys.executable, "-m", "torcharchive", "pack", str(source), "-"],
            stdout=output,
            stderr=subprocess.PIPE,
            timeout=15,
        )
    assert failed.returncode == 1 and b"separate files" in failed.stderr
    assert source.read_bytes() == original


def test_convert_bounded_native_stdin_to_safetensors_stdout(archive, tmp_path):
    safe_torch = pytest.importorskip("safetensors.torch")
    path, values = archive
    wire = path.read_bytes()
    digest = hashlib.sha256(wire).hexdigest()
    with ArchiveReader(path) as reader:
        index = reader.index_sha256
    verified = _run(
        [
            "export-safetensors",
            "-",
            "-",
            "weight",
            "--stream-bytes",
            str(len(wire)),
            "--stream-sha256",
            digest,
            "--expected-index-sha256",
            index,
        ],
        wire + b"later frame",
    )
    result = safe_torch.load(verified.stdout)
    assert list(result) == ["weight"] and result["weight"].equal(
        values["weight"]
    )
    target = tmp_path / "preserved.safetensors"
    target.write_bytes(verified.stdout)
    failed = _run(
        [
            "export-safetensors",
            "-",
            str(target),
            "--max-stream-bytes",
            str(len(wire) - 1),
        ],
        wire,
        check=False,
    )
    assert failed.returncode == 1 and b"byte limit" in failed.stderr
    assert target.read_bytes() == verified.stdout


def test_convert_native_stdin_to_hugging_face_safetensors_index(
    archive, tmp_path
):
    safe_torch = pytest.importorskip("safetensors.torch")
    import json

    source, weights = archive
    wire = source.read_bytes()
    index = tmp_path / "model.safetensors.index.json"
    _run(
        [
            "export-safetensors-index",
            "-",
            str(index),
            "--max-shard-bytes",
            "80",
            "--max-stream-bytes",
            str(len(wire)),
        ],
        wire,
    )
    files = json.loads(index.read_bytes())["weight_map"]
    assert set(files) == set(weights) and len(set(files.values())) == 2
    assert all(
        safe_torch.load_file(index.parent / file)[name].equal(weights[name])
        for name, file in files.items()
    )


def test_repack_stream_cli_uses_exported_index_and_verifies_one_frame(
    archive,
    tmp_path,
):
    source, values = archive
    sidecar = tmp_path / "native.index"
    destination = tmp_path / "selected.tza"
    digest = (
        _run(["export-archive-index", str(source), str(sidecar)], b"")
        .stdout.decode()
        .strip()
    )
    with ArchiveReader(source) as original:
        assert digest == original.index_sha256
    wire = source.read_bytes()
    physical = hashlib.sha256(wire).hexdigest()
    command = [
        "repack-stream",
        str(sidecar),
        str(destination),
        "weight",
        "--expected-index-sha256",
        digest,
        "--max-stream-bytes",
        str(len(wire)),
        "--compression",
        "zlib",
    ]
    _run([*command, "--stream-sha256", physical], wire + b"following record")
    prior = destination.read_bytes()
    with ArchiveReader(destination) as restored:
        assert list(restored) == ["weight"]
        assert restored["weight"].equal(values["weight"])
    invalid = _run([*command, "--stream-sha256", "0" * 64], wire, check=False)
    assert invalid.returncode == 1
    assert b"Archive stream SHA-256" in invalid.stderr
    assert destination.read_bytes() == prior


@pytest.mark.parametrize("compression", ["raw", "preserve"])
def test_repack_stream_stdout_can_feed_an_independent_consumer(
    archive, tmp_path, compression
):
    import io

    from torcharchive import ArchiveError

    source, values = archive
    index = tmp_path / "published.index"
    anchor = (
        _run(["export-archive-index", str(source), str(index)], b"")
        .stdout.decode()
        .strip()
    )
    command = [
        "repack-stream",
        str(index),
        "-",
        "weight",
        "--expected-index-sha256",
        anchor,
        "--compression",
        compression,
    ]
    upstream = source.read_bytes()
    delivered = _run(command, upstream)
    assert not delivered.stderr
    with ArchiveReader.from_stream(
        io.BytesIO(delivered.stdout), length=len(delivered.stdout)
    ) as reader:
        assert list(reader) == ["weight"]
        assert reader["weight"].equal(values["weight"])

    failed = _run(
        command, upstream[:-1] + bytes([upstream[-1] ^ 1]), check=False
    )
    assert failed.returncode == 1 and b"footer differs" in failed.stderr
    with pytest.raises(ArchiveError):
        ArchiveReader.from_stream(
            io.BytesIO(failed.stdout), length=len(failed.stdout)
        )


def test_cli_export_and_verify_plaintext_stdin_from_a_trusted_native_index(
    archive, tmp_path
):
    safe = pytest.importorskip("safetensors.torch")
    source, expected = archive
    snapshot = tmp_path / "source.index"
    index = (
        _run(["export-archive-index", str(source), str(snapshot)], b"")
        .stdout.decode()
        .strip()
    )
    wire = source.read_bytes()
    options = [
        "--index-file",
        str(snapshot),
        "--expected-index-sha256",
        index,
        "--stream-sha256",
        hashlib.sha256(wire).hexdigest(),
    ]
    result = _run(["verify", "-", "weight", *options], wire)
    assert result.stdout == b"Verified 1 tensor(s)\n"
    output = _run(
        [
            "export-safetensors",
            "-",
            "-",
            "weight",
            *options,
            "--stream-bytes",
            str(len(wire)),
        ],
        wire + b"next",
    )
    assert safe.load(output.stdout)["weight"].equal(expected["weight"])

    target = tmp_path / "preserved.safetensors"
    target.write_bytes(output.stdout)
    rejected = _run(
        [
            "export-safetensors",
            "-",
            str(target),
            "weight",
            *options,
            "--stream-bytes",
            str(len(wire) - 1),
        ],
        wire,
        check=False,
    )
    assert rejected.returncode == 1 and b"expected length" in rejected.stderr
    assert target.read_bytes() == output.stdout


def test_cli_snapshots_and_verifies_an_encrypted_stdin_frame(tmp_path):
    pytest.importorskip("torcharchive._aead")
    source, snapshot, key_file = (
        tmp_path / name for name in ("source.tze", "source.index", "key")
    )
    key = bytes(range(32))
    key_file.write_bytes(key)
    save_state_dict(
        {"weight": torch.arange(20), "unused": torch.zeros(270000)},
        source,
        encryption_key=key,
    )
    anchor = (
        _run(
            [
                "export-archive-index",
                str(source),
                str(snapshot),
                "--key-file",
                str(key_file),
            ],
            b"",
        )
        .stdout.decode()
        .strip()
    )
    assert anchor == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    frame = source.read_bytes()
    args = [
        "verify",
        "-",
        "weight",
        "--index-file",
        str(snapshot),
        "--expected-index-sha256",
        anchor,
        "--key-file",
        str(key_file),
        "--stream-bytes",
        str(len(frame)),
    ]
    assert _run(args, frame + b"next").stdout == b"Verified 1 tensor(s)\n"
    damaged = frame[:-1] + bytes((frame[-1] ^ 1,))
    rejected = _run(args, damaged, check=False)
    assert rejected.returncode == 1
    assert b"footer authentication failed" in rejected.stderr

    rekeyed, next_key = tmp_path / "selection.tze", tmp_path / "next-key"
    different_key = b"\x31" * 32
    next_key.write_bytes(different_key)
    _run(
        [
            "repack-stream",
            str(snapshot),
            str(rekeyed),
            "weight",
            "--expected-index-sha256",
            anchor,
            "--key-file",
            str(key_file),
            "--output-key-file",
            str(next_key),
        ],
        frame,
    )
    with ArchiveReader(rekeyed, encryption_key=different_key) as reader:
        assert list(reader) == ["weight"]
        assert reader["weight"].equal(torch.arange(20))


def test_encrypted_index_stdin_export_requires_explicit_plaintext(tmp_path):
    safe = pytest.importorskip("safetensors.torch")
    pytest.importorskip("torcharchive._aead")

    from torcharchive import export_archive_index

    path, index, key_file = (
        tmp_path / name for name in ("source.tze", "source.index.tze", "key")
    )
    key = bytes(range(32))
    key_file.write_bytes(key)
    weights = torch.arange(14)
    save_state_dict({"weight": weights}, path, encryption_key=key)
    anchor = export_archive_index(path, index, source_encryption_key=key)
    command = [
        "export-safetensors",
        "-",
        "-",
        "weight",
        "--index-file",
        str(index),
        "--expected-index-sha256",
        anchor,
        "--key-file",
        str(key_file),
    ]
    frame = path.read_bytes()
    rejected = _run(command, frame, check=False)
    assert rejected.returncode == 1 and not rejected.stdout
    assert b"plaintext_output=True" in rejected.stderr
    output = _run([*command, "--plaintext-output"], frame)
    assert safe.load(output.stdout)["weight"].equal(weights)


def test_cli_splits_pinned_stdin_and_preserves_publication_on_failure(
    archive, tmp_path
):
    from torcharchive import ShardedArchiveReader, export_archive_index

    source, weights = archive
    index, manifest = tmp_path / "trusted.index", tmp_path / "model.tzm"
    anchor = export_archive_index(source, index)
    arguments = [
        "split-stream",
        str(index),
        str(manifest),
        "weight",
        "unused",
        "--max-shard-bytes",
        str(weights["weight"].nbytes),
        "--expected-index-sha256",
        anchor,
        "--compression",
        "preserve",
    ]
    complete = source.read_bytes()
    faulty = complete[:-1] + bytes((complete[-1] ^ 1,))
    result = _run(arguments, faulty, check=False)
    assert result.returncode == 1 and b"footer differs" in result.stderr
    assert not manifest.exists() and not list(
        tmp_path.glob(".torcharchive-shards-*")
    )
    result = _run(arguments, complete + b"following record")
    assert not result.stdout
    with ShardedArchiveReader(manifest) as reader:
        assert len(reader.shard_files) == 2
        assert list(reader) == ["weight", "unused"]
        assert all(reader[name].equal(weights[name]) for name in reader)
