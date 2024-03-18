import hashlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from tensorizer import ArchiveReader, save_state_dict


def _run(arguments, payload, *, check=True):
    return subprocess.run(
        [sys.executable, "-m", "tensorizer", *arguments],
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
