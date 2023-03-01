from collections import OrderedDict

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    DeltaArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    create_delta,
    save_state_dict,
    split_archive,
    verify_module,
)


class _Model(torch.nn.Module):
    def __init__(self, *, device="cpu"):
        super().__init__()
        self.encoder = torch.nn.Module()
        data = torch.arange(84, dtype=torch.float32, device=device).reshape(
            7, 12
        )
        self.encoder.weight = torch.nn.Parameter(data.transpose(0, 1))
        self.encoder.tied = self.encoder.weight
        self.encoder.register_buffer(
            "empty", torch.empty((0, 2), device=device)
        )
        self.encoder.register_buffer(
            "temporary", torch.zeros(1, device=device), persistent=False
        )
        self.register_buffer("independent", torch.zeros(256, device=device))


def _checkpoint(path, model):
    saved = model.state_dict()
    # Independent dense reference for non-contiguous registered state.
    reference = OrderedDict(
        (name, tensor.contiguous().clone()) for name, tensor in saved.items()
    )
    reference._metadata = saved._metadata
    save_state_dict(reference, path)


def _status(result):
    return {item.name: item.status for item in result.tensors}


def _damage(path, name):
    with ArchiveReader(path) as reader:
        offset = reader.info(name).offset
    with path.open("r+b") as file:
        file.seek(offset)
        before = file.read(1)
        file.seek(offset)
        file.write(bytes((before[0] ^ 1,)))


def test_verifies_selected_strided_tied_state_in_bounded_blocks(
    tmp_path, monkeypatch
):
    from tensorizer import module_verification

    path, model = tmp_path / "model.tza", _Model()
    _checkpoint(path, model)
    original = model.encoder.weight
    chunks, hashes = [], []
    little_endian = module_verification._little_endian_chunks
    value_digest = module_verification._value_digest

    def watch_chunks(block, lane):
        chunks.append(block.numel() * block.element_size())
        yield from little_endian(block, lane)

    def watch_hash(tensor, dtype):
        hashes.append(id(tensor))
        return value_digest(tensor, dtype)

    monkeypatch.setattr(module_verification, "CHUNK_BYTES", 16)
    monkeypatch.setattr(
        module_verification, "_little_endian_chunks", watch_chunks
    )
    monkeypatch.setattr(module_verification, "_value_digest", watch_hash)
    with ArchiveReader(path, max_tensor_bytes=1) as reader:
        result = reader.verify_module(model, prefixes="encoder")
    assert (
        result.matches and result.metadata_matches and result.payloads_verified
    )
    assert _status(result) == dict.fromkeys(
        ("encoder.weight", "encoder.tied", "encoder.empty"), "match"
    )
    assert chunks and max(chunks) == 16
    assert hashes.count(id(original)) == 1
    assert model.encoder.weight is model.encoder.tied is original
    assert original.stride() == (1, 12)


def test_reports_shape_dtype_value_and_membership_separately(tmp_path):
    path, model = tmp_path / "model.tza", _Model()
    state = OrderedDict(
        (
            ("encoder.weight", torch.zeros((7, 12))),
            ("encoder.tied", torch.zeros((12, 7), dtype=torch.float64)),
            ("encoder.empty", torch.empty((0, 2))),
            ("independent", torch.ones(256)),
            ("unregistered", torch.zeros(1)),
        )
    )
    model.register_buffer("extra", torch.zeros(2))
    model.register_buffer("meta", torch.zeros(2, device="meta"))
    state["meta"] = torch.zeros(2)
    save_state_dict(state, path)
    with ArchiveReader(path) as reader:
        result = verify_module(reader, model)
        assert not result.matches
        assert result.metadata_matches is None
        assert result.payloads_verified
        assert _status(result) == {
            "encoder.weight": "shape",
            "encoder.tied": "dtype",
            "encoder.empty": "match",
            "independent": "value",
            "unregistered": "missing_model",
            "meta": "unsupported",
            "extra": "missing_archive",
        }
        with pytest.raises(ValueError, match="Choose"):
            verify_module(
                reader, model, names="independent", prefixes="encoder"
            )
        with pytest.raises(ArchiveError, match="Unknown"):
            verify_module(reader, model, prefixes="encode")

    with pytest.raises(ValueError, match="closed"):
        verify_module(reader, model)


def test_bit_exact_and_complex_conjugate_values(tmp_path):
    path, model = tmp_path / "checkpoint.tza", torch.nn.Module()
    model.register_buffer("complex", torch.tensor([1 + 2j, -3 + 11j]).conj())
    model.register_buffer("sign", torch.tensor([-0.0]))
    save_state_dict(
        {"complex": model.complex.resolve_conj(), "sign": torch.tensor([0.0])},
        path,
    )
    with ArchiveReader(path) as reader:
        result = verify_module(reader, model)
    assert _status(result) == {"complex": "match", "sign": "value"}


def test_shards_payload_selection_and_corruption_are_explicit(tmp_path):
    path, manifest, model = (
        tmp_path / "model.tza",
        tmp_path / "model.tzm",
        _Model(),
    )
    _checkpoint(path, model)
    split_archive(path, manifest, max_shard_bytes=1024)
    with ShardedArchiveReader(manifest) as reader:
        independent = next(
            file
            for file in reader.shard_files
            if file.name == reader.info("independent").shard
        )
        _damage(independent, "independent")
        assert reader.verify_module(model, prefixes="encoder").matches
        with pytest.raises(IntegrityError):
            verify_module(reader, model)
        compare = verify_module(reader, model, verify_payloads=False)
        assert compare.matches and not compare.payloads_verified


def test_delta_overlay_and_selected_metadata(tmp_path):
    base, target, delta = (
        tmp_path / f"{name}.tza" for name in ("base", "target", "delta")
    )
    model = _Model()
    _checkpoint(base, model)
    with torch.no_grad():
        model.encoder.weight.add_(5)
    _checkpoint(target, model)
    create_delta(base, target, delta)
    with DeltaArchiveReader(base, delta) as reader:
        assert reader.verify_module(model).matches
        model._version += 1
        result = verify_module(reader, model, names="encoder.weight")
        assert not result.matches and result.metadata_matches is False
        assert _status(result) == {"encoder.weight": "match"}


def test_rejects_model_changes_during_archive_read_without_mutating_registrations(
    tmp_path, monkeypatch
):
    path, model = tmp_path / "model.tza", _Model()
    _checkpoint(path, model)
    original = model.encoder.weight
    with ArchiveReader(path) as reader:
        verify = reader.verify

        def concurrent_change(names):
            verify(names)
            with torch.no_grad():
                original.add_(1)

        monkeypatch.setattr(reader, "verify", concurrent_change)
        with pytest.raises(ArchiveError, match="state changed"):
            verify_module(reader, model)
    assert model.encoder.weight is model.encoder.tied is original
