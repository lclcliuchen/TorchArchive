"""Check stored and restored data against little-endian byte vectors."""

import hashlib
import json
import zlib
from pathlib import Path

import pytest
import torch

from torcharchive import ArchiveReader, save_state_dict

DATA = Path(__file__).with_name("payload_vectors.jsonl")
CASES = [json.loads(line) for line in DATA.read_text("utf-8").splitlines()]


def source_tensor(case):
    values = case["values"]
    if case["dtype"].startswith("complex"):
        values = [complex(*pair) for pair in values]
    value = torch.tensor(
        values, dtype=getattr(torch, case["dtype"]), device="cpu"
    )
    shape = case["shape"]
    if case.get("transpose"):
        return value.reshape(shape[::-1]).T
    return value.reshape(shape)


@pytest.fixture(scope="module", params=["raw", "zlib"])
def archive(tmp_path_factory, request):
    codec = request.param
    path = tmp_path_factory.mktemp("vectors") / "vectors.tza"
    state = {case["id"]: source_tensor(case) for case in CASES}
    assert len(state) == len(CASES) > 0
    save_state_dict(state, path, compression=codec)
    with ArchiveReader(path) as reader:
        yield reader, path.read_bytes(), codec


def test_payload_totals(archive):
    reader, _, _ = archive
    summary = reader.index_summary()
    assert summary["tensors"] == len(CASES)
    sizes = {}
    for row in CASES:
        name = row["dtype"]
        sizes[name] = sizes.get(name, 0) + len(bytes.fromhex(row["hex"]))
    assert summary["nbytes"] == sum(sizes.values())
    assert {k: v["nbytes"] for k, v in summary["by_dtype"].items()} == sizes


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_payload_encoding(archive, case):
    reader, data, codec = archive
    name = case["id"]
    info = reader.info(name)
    expected = bytes.fromhex(case["hex"])
    assert info.dtype == case["dtype"]
    assert info.shape == tuple(case["shape"])
    assert info.nbytes == len(expected)
    assert info.sha256 == hashlib.sha256(expected).hexdigest()
    assert info.codec == (codec if expected else "raw")
    stored = data[info.offset : info.offset + info.stored_nbytes]
    decoded = zlib.decompress(stored) if info.codec == "zlib" else stored
    assert decoded == expected

    restored = reader.read(name)
    assert restored.dtype == getattr(torch, info.dtype)
    assert tuple(restored.shape) == info.shape
    # Request little-endian lanes explicitly, including both parts of complex values.
    native = restored.numpy()
    assert (
        native.astype(native.dtype.newbyteorder("<"), copy=False).tobytes()
        == expected
    )
