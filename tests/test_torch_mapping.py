import hashlib
import mmap
from collections import OrderedDict

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)


def test_mapped_state_dict_runs_a_meta_model_and_keeps_mutations_private(
    tmp_path, monkeypatch
):
    torch.manual_seed(10)
    model = torch.nn.Sequential(
        torch.nn.Linear(7, 3, dtype=torch.float64),
        torch.nn.LayerNorm(3, dtype=torch.float64),
    )
    model.eval()
    weights = model.state_dict()
    names = tuple(weights)
    values = OrderedDict(
        [("leading", torch.tensor([7], dtype=torch.uint8)), *weights.items()]
    )
    values._metadata = weights._metadata
    checkpoint = tmp_path / "model.tza"
    save_state_dict(values, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    features = torch.arange(35, dtype=torch.float64).reshape(5, 7)
    predictions = model(features).detach()
    mappings = []
    implementation = mmap.mmap

    def observe(descriptor, length, *, access, offset):
        mappings.append((length, access, offset))
        return implementation(descriptor, length, access=access, offset=offset)

    monkeypatch.setattr(mmap, "mmap", observe)
    with ArchiveReader(checkpoint, max_tensor_bytes=1) as archive:
        assert archive.info(names[0]).offset % 8 != 0
        state = archive.map_state_dict(names, max_mapping_bytes=65536)
        assert state._metadata == weights._metadata
        assert list(state) == list(names)
    assert len(mappings) == 1 and mappings[0][1] == mmap.ACCESS_COPY
    copied = torch.nn.Sequential(
        torch.nn.Linear(7, 3, dtype=torch.float64, device="meta"),
        torch.nn.LayerNorm(3, dtype=torch.float64, device="meta"),
    )
    copied.load_state_dict(state, assign=True)
    copied.eval()
    assert copied[0].weight.data_ptr() == state["0.weight"].data_ptr()
    assert copied(features).detach().equal(predictions)
    assert copied[0].weight.device.type == "cpu"

    with torch.no_grad():
        copied[0].weight[0].fill_(117)
    assert state["0.weight"][0].eq(117).all()
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    with ArchiveReader(checkpoint) as reopened:
        assert reopened["0.weight"].equal(weights["0.weight"])


def test_mapped_tensors_validate_byte_limit_and_unmaterialized_payloads(
    tmp_path,
):
    path = tmp_path / "types.tza"
    values = {
        "scalar": torch.tensor(300, dtype=torch.int64),
        "empty": torch.empty((0, 3), dtype=torch.bool),
        "bfloat": torch.arange(40, dtype=torch.bfloat16),
    }
    save_state_dict(values, path)
    with ArchiveReader(path, max_tensor_bytes=1) as archive:
        assert archive.map_tensor("scalar").item() == 300
        empty = archive.map_tensor("empty", max_mapping_bytes=0)
        assert empty.shape == (0, 3) and empty.dtype == torch.bool
        bfloat = archive.map_tensor("bfloat")
        assert bfloat.dtype == torch.bfloat16 and bfloat.equal(values["bfloat"])
        with pytest.raises(ArchiveError, match="exceeding the limit"):
            archive.map_tensor("bfloat", max_mapping_bytes=1)
        with pytest.raises(ArchiveError, match="more than once"):
            archive.map_state_dict(("scalar", "scalar"))

    packed = tmp_path / "encoded.tza"
    save_state_dict(values, packed, compression="zlib")
    with ArchiveReader(packed) as reader:
        with pytest.raises(ArchiveError, match="unencrypted raw"):
            reader.map_state_dict()


def test_copy_on_write_mapping_fails_when_last_selected_payload_is_damaged(
    tmp_path,
):
    source = tmp_path / "model.tza"
    state = {"first": torch.arange(30), "last": torch.arange(45)}
    save_state_dict(state, source)
    with ArchiveReader(source) as archive:
        last = archive.info("last")
        with source.open("r+b") as writer:
            writer.seek(last.offset + last.nbytes - 1)
            actual = writer.read(1)
            writer.seek(last.offset + last.nbytes - 1)
            writer.write(bytes([actual[0] ^ 1]))
        with pytest.raises(IntegrityError, match="last.*SHA-256"):
            archive.map_state_dict(("first", "last"))
        assert archive.map_tensor("first").equal(state["first"])
