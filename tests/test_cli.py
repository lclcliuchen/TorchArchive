import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from torcharchive import (
    __version__,
    ArchiveReader,
    LegacyArchiveReader,
    ShardedArchiveReader,
    compare_sharded_archives,
    save_sharded_state_dict,
    save_state_dict,
)
from torcharchive.cli import main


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


def test_list_summary_counts_stored_and_decoded_bytes(tmp_path, capsys):
    path = tmp_path / "weights.tza"
    values = {
        "z": torch.zeros(512, dtype=torch.float32),
        "a": torch.zeros(512, dtype=torch.float32),
        "empty": torch.empty(0, dtype=torch.uint8),
        **{f"small{i}": torch.ones(i, dtype=torch.int32) for i in range(1, 5)},
    }
    save_state_dict(
        values, path, compression="zlib", tensor_compression={"small4": "raw"}
    )
    main(["list", str(path), "--summary"])
    report = json.loads(capsys.readouterr().out)
    with ArchiveReader(path) as reader:
        assert report["index_sha256"] == reader.index_sha256
        stored = sum(reader.info(n).stored_nbytes for n in reader)
        assert reader.index_summary(largest=0)["largest"] == []
        assert (
            reader.index_summary(largest=1)["largest"] == report["largest"][:1]
        )
        for invalid in (-1, True, 0.5):
            with pytest.raises(ValueError, match="largest"):
                reader.index_summary(largest=invalid)
    assert report["tensors"] == 7
    assert report["nbytes"] == 4136
    assert report["stored_nbytes"] == stored < 4136
    assert report["by_dtype"]["float32"]["nbytes"] == 4096
    assert report["by_dtype"]["uint8"]["nbytes"] == 0
    assert report["by_codec"]["raw"] == {
        "tensors": 2,  # Empty tensors are always stored raw.
        "nbytes": 16,
        "stored_nbytes": 16,
    }
    assert report["by_codec"]["zlib"]["stored_nbytes"] == stored - 16
    assert [t["name"] for t in report["largest"]] == [
        "a",
        "z",
        "small4",
        "small3",
        "small2",
    ]


def test_list_shards_summarizes_and_lists_manifest_entries(tmp_path, capsys):
    source = tmp_path / "source.pt"
    manifest = tmp_path / "model.tzm"
    torch.save(
        {
            "large": torch.zeros(8, dtype=torch.float32),
            "small": torch.ones(2, dtype=torch.int16),
        },
        source,
    )
    main(
        [
            "pack-shards",
            str(source),
            str(manifest),
            "--max-shard-bytes",
            "32",
        ]
    )

    main(["list-shards", str(manifest), "--summary"])
    report = json.loads(capsys.readouterr().out)
    assert report["tensors"] == 2
    assert report["nbytes"] == 36
    assert report["shards"] == 2
    assert report["shard_file_bytes"] > 0
    assert report["by_dtype"]["float32"] == {"tensors": 1, "nbytes": 32}
    assert report["by_dtype"]["int16"] == {"tensors": 1, "nbytes": 4}
    assert [entry["name"] for entry in report["largest"]] == [
        "large",
        "small",
    ]
    assert all(entry["shard"] for entry in report["largest"])
    with ShardedArchiveReader(manifest) as reader:
        assert reader.index_summary() == report
        assert reader.index_summary(largest=0)["largest"] == []
        for invalid in (-1, True, 0.5):
            with pytest.raises(ValueError, match="largest"):
                reader.index_summary(largest=invalid)

    main(["list-shards", str(manifest), "--json"])
    entries = {entry["name"]: entry for entry in json.loads(capsys.readouterr().out)}
    assert set(entries) == {"large", "small"}
    assert entries["large"]["nbytes"] == 32
    assert entries["small"]["shape"] == [2]

    main(["list-shards", str(manifest)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert any("'large'" in line and "float32" in line for line in lines)
    assert any("'small'" in line and "int16" in line for line in lines)


def test_diff_shards_reports_tensor_and_shard_changes(tmp_path, capsys):
    baseline = tmp_path / "baseline.tzm"
    candidate = tmp_path / "candidate.tzm"
    before = OrderedDict(
        kept=torch.arange(4, dtype=torch.float32),
        removed=torch.ones(4, dtype=torch.float32),
        moved=torch.zeros(8, dtype=torch.float32),
        changed=torch.ones(2, dtype=torch.int16),
    )
    before._metadata = {"": {"version": 1}}
    after = OrderedDict(
        kept=torch.arange(4, dtype=torch.float32),
        moved=torch.zeros(8, dtype=torch.float32),
        changed=torch.full((2,), 2, dtype=torch.int16),
        added=torch.ones(1, dtype=torch.uint8),
    )
    after._metadata = {"": {"version": 2}}
    save_sharded_state_dict(
        before, baseline, max_shard_bytes=52, compression="raw"
    )
    save_sharded_state_dict(
        after, candidate, max_shard_bytes=52, compression="raw"
    )

    main(["diff-shards", str(baseline), str(candidate)])
    report = json.loads(capsys.readouterr().out)
    assert report["baseline"]["tensors"] == 4
    assert report["baseline"]["nbytes"] == 68
    assert report["baseline"]["shards"] == 2
    assert report["baseline"]["shard_file_bytes"] > 0
    assert report["candidate"]["tensors"] == 4
    assert report["candidate"]["nbytes"] == 53
    assert report["candidate"]["shards"] == 2
    assert report["metadata_changed"] is True
    assert report["identical"] is False
    assert [entry["name"] for entry in report["added"]] == ["added"]
    assert [entry["name"] for entry in report["removed"]] == ["removed"]
    assert [entry["name"] for entry in report["moved"]] == ["moved"]
    assert report["moved"][0]["baseline_shard"] != report["moved"][0]["candidate_shard"]
    assert [entry["name"] for entry in report["changed"]] == ["changed"]
    assert set(report["changed"][0]["changes"]) == {"sha256", "shard"}
    assert report["unchanged"] == 1

    with (
        ShardedArchiveReader(baseline) as before_reader,
        ShardedArchiveReader(candidate) as after_reader,
    ):
        assert compare_sharded_archives(before_reader, after_reader) == report

    main(["diff-shards", str(baseline), str(baseline)])
    same = json.loads(capsys.readouterr().out)
    assert same["identical"] is True
    assert same["metadata_changed"] is False
    assert same["added"] == same["removed"] == same["changed"] == same["moved"] == []
    assert same["unchanged"] == 4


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
        [sys.executable, "-m", "torcharchive", "--version"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == f"torcharchive {__version__}"


def test_cli_exports_legacy_and_verifies_sharded_archive(tmp_path, capsys):
    source = tmp_path / "source.tza"
    destination = tmp_path / "checkpoint.tensors"
    manifest = tmp_path / "model.shards"
    weights = {"first": torch.arange(3), "second": torch.ones(5)}
    save_state_dict(weights, source)
    main(["export-legacy", str(source), str(destination)])
    with LegacyArchiveReader(destination) as reader:
        reader.verify()
        for name, tensor in weights.items():
            torch.testing.assert_close(reader.read(name), tensor)
    main(
        ["split-archive", str(source), str(manifest), "--max-shard-bytes", "24"]
    )
    main(["verify-shards", str(manifest)])
    assert json.loads(capsys.readouterr().out) == {"verified": 2, "shards": 2}
    with ShardedArchiveReader(manifest) as reader:
        for name, tensor in weights.items():
            torch.testing.assert_close(reader[name], tensor)
    assembled = tmp_path / "assembled.tza"
    main(
        [
            "merge-shards",
            str(manifest),
            str(assembled),
            "second",
            "first",
            "--compression",
            "zlib",
        ]
    )
    with ArchiveReader(assembled) as reader:
        assert list(reader) == ["second", "first"]
        reader.verify()
        for name, tensor in weights.items():
            torch.testing.assert_close(reader[name], tensor)


def test_cli_unpack_selection_budget_preserves_prior_output_on_failure(
    tmp_path, capsys
):
    source = tmp_path / "source.tza"
    destination = tmp_path / "selected.pt"
    values = {
        "first": torch.zeros(10, dtype=torch.float32),
        "second": torch.zeros(9, dtype=torch.int16),
    }
    save_state_dict(values, source, compression="zlib")
    destination.write_bytes(b"prior export")
    before = ["unpack", str(source), str(destination)]
    with pytest.raises(SystemExit, match="1"):
        main([*before, "--max-selection-bytes", "57"])
    assert "requires 58 bytes" in capsys.readouterr().err
    assert destination.read_bytes() == b"prior export"

    main([*before, "first", "--max-selection-bytes", "40"])
    selected = torch.load(destination, map_location="cpu", weights_only=True)
    assert list(selected) == ["first"]
    assert selected["first"].equal(values["first"])


def test_cli_index_pin_checks_existing_output_and_preserves_listing(
    tmp_path, capsys
):
    archive, previous, output = (
        tmp_path / name for name in ("model.tza", "previous.tza", "weights.pt")
    )
    expected = torch.arange(10, dtype=torch.float32)
    save_state_dict({"weight": expected}, archive)
    save_state_dict({"weight": expected + 1}, previous)
    main(["list", str(archive), "--index-digest"])
    anchor = capsys.readouterr().out.strip()
    assert len(anchor) == 64
    with ArchiveReader(archive) as native:
        assert native.index_sha256 == anchor
    main(["list", str(archive), "--json", "--expected-index-sha256", anchor])
    assert json.loads(capsys.readouterr().out)[0]["name"] == "weight"
    main(["verify", str(archive), "weight", "--expected-index-sha256", anchor])

    output.write_bytes(b"existing export")
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "unpack",
                str(previous),
                str(output),
                "--expected-index-sha256",
                anchor,
            ]
        )
    assert output.read_bytes() == b"existing export"
    assert "trusted SHA-256" in capsys.readouterr().err
    main(
        [
            "unpack",
            str(archive),
            str(output),
            "weight",
            "--expected-index-sha256",
            anchor,
        ]
    )
    assert torch.load(output, weights_only=True)["weight"].equal(expected)
