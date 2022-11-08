import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorizer import ArchiveReader, save_state_dict
from tensorizer.cli import main


def test_command_line_pack_inspect_verify_and_unpack(tmp_path, capsys):
    source = tmp_path / "source.pt"
    archive = tmp_path / "model.tza"
    destination = tmp_path / "restored.pt"
    torch.save({"model.weight": torch.arange(6).reshape(2, 3)}, source)

    main(["pack", str(source), str(archive), "--compression", "zlib"])
    main(["list", str(archive), "--json"])
    (details,) = json.loads(capsys.readouterr().out)
    assert details["shape"] == [2, 3] and details["name"] == "model.weight"
    main(["verify", str(archive), "model.weight"])
    assert "Verified 1 tensor" in capsys.readouterr().out
    main(["unpack", str(archive), str(destination), "model.weight"])
    loaded = torch.load(destination, map_location="cpu", weights_only=True)
    torch.testing.assert_close(
        loaded["model.weight"], torch.arange(6).reshape(2, 3)
    )


def test_cli_does_not_replace_input_or_leave_partial_output(tmp_path, capsys):
    source = tmp_path / "source.pt"
    destination = tmp_path / "output.tza"
    torch.save({"weights": torch.ones(2), "unsupported": 42}, source)
    before = source.read_bytes()

    with pytest.raises(SystemExit, match="1"):
        main(["pack", str(source), str(source)])
    assert "separate files" in capsys.readouterr().err
    assert source.read_bytes() == before

    with pytest.raises(SystemExit, match="1"):
        main(["pack", str(source), str(destination)])
    assert "materialized dense" in capsys.readouterr().err
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == [source]


def test_cli_repack_selects_and_transcodes(tmp_path):
    source = tmp_path / "source.tza"
    destination = tmp_path / "destination.tza"
    weights = torch.zeros(128)
    save_state_dict({"weights": weights, "unused": torch.ones(1)}, source)

    main(
        [
            "repack",
            str(source),
            str(destination),
            "weights",
            "--compression",
            "zlib",
        ]
    )

    with ArchiveReader(destination) as result:
        assert list(result) == ["weights"]
        assert result.info("weights").codec == "zlib"
        torch.testing.assert_close(result["weights"], weights)


def test_module_command_entrypoint():
    result = subprocess.run(
        [sys.executable, "-m", "tensorizer", "--version"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "tensorizer 3.0.0a1"
