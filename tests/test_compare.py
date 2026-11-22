import json

import torch

from torcharchive import ArchiveReader, ArchiveWriter, compare_archives
from torcharchive.cli import main


def _write(path, tensors, *, metadata=None, compression="raw", codecs=None):
    with ArchiveWriter(
        path, compression=compression, state_metadata=metadata
    ) as writer:
        for name, tensor in tensors.items():
            writer.add(name, tensor, compression=(codecs or {}).get(name))


def test_compare_archives_reports_added_removed_and_changed_tensors(tmp_path):
    baseline = tmp_path / "baseline.tza"
    candidate = tmp_path / "candidate.tza"
    _write(
        baseline,
        {
            "same": torch.arange(4, dtype=torch.float32),
            "changed": torch.arange(3, dtype=torch.int32),
            "removed": torch.ones(2),
        },
        metadata={"module": {"version": 1}},
    )
    _write(
        candidate,
        {
            "same": torch.arange(4, dtype=torch.float32),
            "changed": torch.arange(4, dtype=torch.int32),
            "added": torch.ones(2),
        },
        metadata={"module": {"version": 2}},
    )
    report = compare_archives(baseline, candidate)
    assert report["metadata_changed"] is True
    assert report["unchanged"] == 1
    assert [entry["name"] for entry in report["added"]] == ["added"]
    assert [entry["name"] for entry in report["removed"]] == ["removed"]
    (changed,) = report["changed"]
    assert changed["name"] == "changed"
    assert changed["changes"] == ["shape", "nbytes", "stored_nbytes", "sha256"]
    assert changed["baseline"]["shape"] == [3]
    assert changed["candidate"]["shape"] == [4]
    assert report["baseline"]["tensors"] == 3
    assert report["candidate"]["tensors"] == 3
    assert report["baseline"]["nbytes"] == 36
    assert report["candidate"]["nbytes"] == 40

    identical = compare_archives(baseline, baseline)
    assert identical["added"] == []
    assert identical["removed"] == []
    assert identical["changed"] == []
    assert identical["unchanged"] == 3
    assert identical["metadata_changed"] is False
    assert identical["baseline"] == identical["candidate"]


def test_compare_archives_reports_codec_changes(tmp_path):
    baseline = tmp_path / "baseline.tza"
    candidate = tmp_path / "candidate.tza"
    values = torch.zeros(1024, dtype=torch.float32)
    _write(baseline, {"weight": values}, compression="raw")
    _write(candidate, {"weight": values}, compression="zlib")
    (changed,) = compare_archives(baseline, candidate)["changed"]
    assert changed["changes"] == ["stored_nbytes", "codec"]
    assert changed["baseline"]["sha256"] == changed["candidate"]["sha256"]


def test_compare_archives_accepts_open_readers_and_cli(tmp_path, capsys):
    baseline = tmp_path / "baseline.tza"
    candidate = tmp_path / "candidate.tza"
    _write(baseline, {"weight": torch.ones(4)})
    _write(candidate, {"weight": torch.zeros(4)})
    with ArchiveReader(baseline) as left, ArchiveReader(candidate) as right:
        report = compare_archives(left, right)
    assert [entry["name"] for entry in report["changed"]] == ["weight"]
    main(["diff", str(baseline), str(candidate)])
    assert json.loads(capsys.readouterr().out) == report
