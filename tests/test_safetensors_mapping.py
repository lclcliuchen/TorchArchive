import hashlib

import pytest
import torch

from tensorizer import ArchiveError, IntegrityError, map_safetensors_state_dict
from tensorizer.safetensors_io import _read_header


def _checkpoint(path):
    official = pytest.importorskip("safetensors.torch")
    torch.manual_seed(19)
    original = torch.nn.Linear(12, 4, dtype=torch.bfloat16)
    state = original.state_dict()
    official.save_file(
        {**state, "unused": torch.zeros(1 << 16, dtype=torch.uint8)},
        path,
        metadata={"format": "pt"},
    )
    with path.open("rb") as file:
        records, _, base, header = _read_header(
            file, path.stat().st_size, include_sha256=True
        )
        digests = {}
        for name, record in records.items():
            file.seek(base + record.start)
            digests[name] = hashlib.sha256(
                file.read(record.end - record.start)
            ).hexdigest()
    return original, records, base, header, digests


def test_verified_safetensors_mapping_hydrates_meta_model_and_keeps_file_unchanged(
    tmp_path,
):
    source = tmp_path / "official.safetensors"
    original, _, _, header, digests = _checkpoint(source)
    before = source.read_bytes()
    values = map_safetensors_state_dict(
        source,
        names=("weight", "bias"),
        expected_header_sha256=header.upper(),
        tensor_sha256={name: digests[name] for name in ("weight", "bias")},
        max_mapping_bytes=1 << 16,
    )
    assert list(values) == ["weight", "bias"]
    model = torch.nn.Linear(12, 4, dtype=torch.bfloat16, device="meta")
    model.load_state_dict(values, assign=True)
    assert model.weight.data_ptr() == values["weight"].data_ptr()
    inputs = torch.arange(24, dtype=torch.bfloat16).reshape(2, 12)
    assert model(inputs).equal(original(inputs))
    with torch.no_grad():
        model.weight.add_(3)
    assert source.read_bytes() == before


def test_mapping_selected_safetensors_checks_header_and_required_digest_before_mapping(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "official.safetensors"
    _, _, _, header, digests = _checkpoint(source)

    def not_called(*args, **kwargs):
        pytest.fail("failed Safetensors preflight reached the mapper")

    monkeypatch.setattr("tensorizer.safetensors_io.map_raw_torch", not_called)
    with pytest.raises(IntegrityError, match="header SHA-256"):
        map_safetensors_state_dict(
            source,
            names="weight",
            expected_header_sha256="0" * 64,
            tensor_sha256=digests,
        )
    with pytest.raises(IntegrityError, match="missing for 'weight'"):
        map_safetensors_state_dict(
            source,
            names="weight",
            expected_header_sha256=header,
            tensor_sha256={"bias": digests["bias"]},
        )
    with pytest.raises(ValueError, match="trusted Safetensors header"):
        map_safetensors_state_dict(
            source, expected_header_sha256=None, tensor_sha256=digests
        )


def test_safetensors_mapping_checks_selected_bytes_and_skips_damaged_unused_payload(
    tmp_path,
):
    source = tmp_path / "official.safetensors"
    reference, records, base, header, digests = _checkpoint(source)
    state = reference.state_dict()
    with source.open("r+b") as file:
        file.seek(base + records["unused"].start)
        file.write(b"\x09")
    selected = map_safetensors_state_dict(
        source,
        names="weight",
        expected_header_sha256=header,
        tensor_sha256=digests,
    )
    assert selected["weight"].equal(state["weight"])
    del selected
    with pytest.raises(IntegrityError, match="unused.*SHA-256"):
        map_safetensors_state_dict(
            source, expected_header_sha256=header, tensor_sha256=digests
        )
    with pytest.raises(ArchiveError, match="exceeding the limit"):
        map_safetensors_state_dict(
            source,
            names="weight",
            expected_header_sha256=header,
            tensor_sha256=digests,
            max_mapping_bytes=1,
        )
