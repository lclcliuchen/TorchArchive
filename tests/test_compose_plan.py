import hashlib
import json

import pytest
import torch

from torcharchive import ArchiveReader, save_state_dict, split_archive
from torcharchive.cli import main


def _plan(folder, key=None):
    first, second, shards = (
        folder / name for name in ("base.tza", "head.tza", "head.tzm")
    )
    save_state_dict(
        {"parameter": torch.arange(4, dtype=torch.float32)},
        first,
        encryption_key=key,
    )
    save_state_dict({"offset": torch.tensor([3.5, 7.5])}, second)
    split_archive(second, shards, max_shard_bytes=8)
    data = {
        "version": 1,
        "sources": {
            "base": {"format": "archive", "path": first.name},
            "head": {
                "format": "shards",
                "path": shards.name,
                "manifest_sha256": hashlib.sha256(
                    shards.read_bytes()
                ).hexdigest(),
            },
        },
        "tensors": [
            {"source": "head", "tensor": "offset", "output": "bias"},
            {"source": "base", "tensor": "parameter", "output": "weight"},
        ],
        "state_metadata": {"": {"version": 2}},
    }
    path = folder / "plan.json"
    path.write_text(json.dumps(data))
    return path, data


def test_cli_composes_portable_plan_with_native_shard_and_key(tmp_path, capsys):
    key, new_key = bytes(range(32)), bytes(range(1, 33))
    plan, _ = _plan(tmp_path, key)
    input_key, output_key = tmp_path / "source.key", tmp_path / "output.key"
    input_key.write_bytes(key)
    output_key.write_bytes(new_key)
    output = tmp_path / "result.tze"
    base = [
        "compose-archive",
        str(plan),
        str(output),
        "--source-key",
        "base",
        str(input_key),
    ]
    with pytest.raises(SystemExit, match="1"):
        main(base)
    assert "output encryption key" in capsys.readouterr().err
    assert not output.exists()

    main([*base, "--output-key-file", str(output_key), "--compression", "zlib"])
    with ArchiveReader(output, encryption_key=new_key) as reader:
        assert list(reader) == ["bias", "weight"]
        assert reader.state_metadata == {"": {"version": 2}}
        assert reader["bias"].tolist() == [3.5, 7.5]
        assert reader["weight"].tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("kind", ["parent", "symlink", "manifest", "duplicate"])
def test_cli_bad_plan_leaves_previous_archive_intact(tmp_path, capsys, kind):
    plan_dir = tmp_path / "inputs"
    plan_dir.mkdir()
    plan, data = _plan(plan_dir)
    previous = tmp_path / "result.tza"
    save_state_dict({"intact": torch.tensor([4])}, previous)
    original = previous.read_bytes()
    if kind in ("parent", "symlink"):
        source = tmp_path / "outside.tza"
        save_state_dict({"parameter": torch.ones(4)}, source)
        if kind == "parent":
            data["sources"]["base"]["path"] = "../outside.tza"
        else:
            (plan_dir / "alias.tza").symlink_to(source)
            data["sources"]["base"]["path"] = "alias.tza"
        message = "plan directory"
    elif kind == "manifest":
        data["sources"]["head"]["manifest_sha256"] = "0" * 64
        message = "trusted fingerprint"
    else:
        message = "Duplicate index field"
    text = json.dumps(data)
    if kind == "duplicate":
        text = '{"version": 1, ' + text[1:]
    plan.write_text(text)
    with pytest.raises(SystemExit, match="1"):
        main(["compose-archive", str(plan), str(previous)])
    assert message in capsys.readouterr().err
    assert previous.read_bytes() == original
    assert not list(tmp_path.glob(".torcharchive-compose-*"))


def test_compose_plan_uses_native_index_pin_before_copying_sources(
    tmp_path, capsys, monkeypatch
):
    from torcharchive import ShardedArchiveReader

    plan, data = _plan(tmp_path)
    source = tmp_path / data["sources"]["base"]["path"]
    with ArchiveReader(source) as archive:
        data["sources"]["base"]["index_sha256"] = archive.index_sha256
    plan.write_text(json.dumps(data))
    out = tmp_path / "result.tza"
    args = ["compose-archive", str(plan), str(out)]
    main(args)
    with ArchiveReader(out) as archive:
        assert archive.read("weight").equal(
            torch.arange(4, dtype=torch.float32)
        )

    previous = out.read_bytes()
    save_state_dict({"parameter": torch.ones(4)}, source)

    def refuse_payload(*args, **kwargs):
        pytest.fail("Composition payloads must wait for all source pins")

    monkeypatch.setattr(ShardedArchiveReader, "_open", refuse_payload)
    with pytest.raises(SystemExit, match="1"):
        main(args)
    assert "trusted SHA-256" in capsys.readouterr().err
    assert out.read_bytes() == previous
