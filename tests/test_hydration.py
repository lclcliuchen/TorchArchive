import os

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    load_state_dict,
    save_state_dict,
)


class SmallLanguageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = torch.nn.Embedding(11, 6)
        self.block = torch.nn.Linear(6, 6)
        self.shared_block = self.block
        self.block.bias.requires_grad_(False)
        self.norm = torch.nn.LayerNorm(6)
        self.head = torch.nn.Linear(6, 11, bias=False)
        self.head.weight = self.tokens.weight
        self.register_buffer("scale", torch.tensor(0.25))
        self.register_buffer("scale_alias", self.scale, persistent=False)
        self.register_buffer(
            "scratch", torch.arange(2, device="cpu"), persistent=False
        )

    def forward(self, ids):
        features = self.tokens(ids.to(self.tokens.weight.device))
        features = features.to(self.block.weight.device)
        features = self.norm(torch.tanh(self.block(features)))
        logits = self.head(features.to(self.head.weight.device))
        return logits * self.scale.to(logits.device)


def _meta_model():
    with torch.device("meta"):
        return SmallLanguageModel().eval()


def _assert_unchanged(module, original):
    assert module.state_dict(keep_vars=True).keys() == original.keys()
    for name, tensor in module.state_dict(keep_vars=True).items():
        assert tensor is original[name]


def test_hydration_preserves_weights_registrations_and_model_outputs(
    tmp_path, monkeypatch
):
    path = tmp_path / "language-model.tza"
    save_state_dict(
        SmallLanguageModel().eval().state_dict(), path, compression="zlib"
    )
    reference = SmallLanguageModel().eval()
    reference.load_state_dict(load_state_dict(path))
    target = _meta_model()
    original = target.state_dict(keep_vars=True)
    scratch = target.scratch
    materialized = []
    actual_read = ArchiveReader.read

    def observe(reader, name, **options):
        _assert_unchanged(target, original)
        materialized.append(name)
        return actual_read(reader, name, **options)

    monkeypatch.setattr(ArchiveReader, "read", observe)
    with torch.inference_mode(), ArchiveReader(path) as archive:
        assert (
            archive.hydrate_module(target, device_map={"head.weight": "cpu:0"})
            is target
        )

    assert len(materialized) == len(
        {id(tensor) for tensor in original.values()}
    )
    assert target.tokens.weight is target.head.weight
    assert target.shared_block is target.block
    assert target.scale_alias is target.scale
    assert target.scratch is scratch
    assert not target.block.bias.requires_grad
    assert target.tokens.weight.requires_grad
    assert not target.tokens.weight.is_inference()
    assert "scale_alias" not in target.state_dict()
    for name, value in target.state_dict().items():
        assert value.device.type == "cpu"
        torch.testing.assert_close(value, reference.state_dict()[name])
    ids = torch.tensor([[1, 3, 5], [4, 2, 10]])
    torch.testing.assert_close(target(ids), reference(ids), rtol=0, atol=0)


@pytest.mark.parametrize(
    "prefetch_workers",
    [
        1,
        pytest.param(
            2,
            marks=pytest.mark.skipif(
                not hasattr(os, "pread"),
                reason="requires POSIX positional reads",
            ),
        ),
    ],
)
def test_hydration_verifies_corrupt_tied_payload_before_publishing(
    tmp_path, prefetch_workers
):
    path = tmp_path / "corrupt.tza"
    save_state_dict(SmallLanguageModel().state_dict(), path)
    with ArchiveReader(path) as archive:
        offset = archive.info("head.weight").offset
    with path.open("r+b") as file:
        file.seek(offset)
        value = file.read(1)
        file.seek(offset)
        file.write(bytes([value[0] ^ 1]))

    target = _meta_model()
    original = target.state_dict(keep_vars=True)
    buffer_alias = target.scale_alias
    scratch = target.scratch
    with ArchiveReader(path, prefetch_workers=prefetch_workers) as archive:
        with pytest.raises(IntegrityError, match="head.weight.*SHA-256"):
            archive.hydrate_module(target)
    _assert_unchanged(target, original)
    assert target.scale_alias is buffer_alias
    assert target.scratch is scratch
    assert all(tensor.is_meta for tensor in original.values())


@pytest.mark.parametrize(
    ("mismatch", "message"),
    [
        ("names", "state keys differ"),
        ("shape", "expected shape"),
        ("dtype", "and dtype"),
        ("metadata", "state metadata"),
        ("tied_content", "conflicting payloads"),
        ("placement", "unknown archive tensor"),
        ("limit", "materialization limit"),
        ("cpu_target", "registered meta tensor"),
    ],
)
def test_hydration_preflight_does_not_read_or_replace_state(
    tmp_path, monkeypatch, mismatch, message
):
    path = tmp_path / "incompatible.tza"
    state = SmallLanguageModel().state_dict()
    target = SmallLanguageModel() if mismatch == "cpu_target" else _meta_model()
    if mismatch == "names":
        state.pop("head.weight")
    elif mismatch == "shape":
        state["head.weight"] = torch.ones(9, 6)
    elif mismatch == "dtype":
        state["head.weight"] = state["head.weight"].to(torch.float64)
    elif mismatch == "metadata":
        state._metadata["norm"]["version"] += 1
    elif mismatch == "tied_content":
        state["head.weight"] = state["head.weight"] + 1
    save_state_dict(state, path)
    original = target.state_dict(keep_vars=True)

    def unplanned_read(*args, **kwargs):
        pytest.fail("Hydration read payloads before preflight completed")

    monkeypatch.setattr(ArchiveReader, "iter_bytes", unplanned_read)
    options = {"not_a_tensor": "cpu"} if mismatch == "placement" else None
    limit = {"max_tensor_bytes": 4} if mismatch == "limit" else {}
    with ArchiveReader(path, **limit) as archive:
        with pytest.raises(ArchiveError, match=message):
            archive.hydrate_module(target, device_map=options)
    _assert_unchanged(target, original)


def test_hydration_refuses_crossed_parameter_buffer_registrations(tmp_path):
    path = tmp_path / "crossed.tza"
    save_state_dict(
        {"parameter": torch.zeros(2), "buffer": torch.zeros(2)}, path
    )
    target = torch.nn.Module()
    placeholder = torch.nn.Parameter(torch.empty(2, device="meta"))
    target.register_parameter("parameter", placeholder)
    target.register_buffer("buffer", placeholder)
    with ArchiveReader(path) as archive:
        with pytest.raises(
            ArchiveError, match="incompatible parameter and buffer"
        ):
            archive.hydrate_module(target)
    assert target.parameter is target.buffer is placeholder


def test_hydration_refuses_distinct_views_of_shared_meta_storage(tmp_path):
    path = tmp_path / "views.tza"
    save_state_dict({"left": torch.zeros(2), "right": torch.zeros(2)}, path)
    target = torch.nn.Module()
    placeholder = torch.empty(4, device="meta")
    target.register_buffer("left", placeholder[:2])
    target.register_buffer("right", placeholder[2:])
    original = target.state_dict(keep_vars=True)
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="distinct meta tensors"):
            archive.hydrate_module(target)
    _assert_unchanged(target, original)


def test_hydration_refuses_conflicting_tied_device_choices_before_reading(
    tmp_path, monkeypatch
):
    path = tmp_path / "placement.tza"
    save_state_dict(SmallLanguageModel().state_dict(), path)
    target = _meta_model()
    original = target.state_dict(keep_vars=True)
    monkeypatch.setattr("torcharchive._module._destination", torch.device)
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="map to different devices"):
            archive.hydrate_module(
                target,
                device_map={"tokens.weight": "cpu", "head.weight": "cuda:0"},
            )
    _assert_unchanged(target, original)


def test_hydration_does_not_publish_if_registered_state_changed_while_reading(
    tmp_path, monkeypatch
):
    path = tmp_path / "modified.tza"
    save_state_dict(SmallLanguageModel().state_dict(), path)
    target = _meta_model()
    original = target.state_dict(keep_vars=True)
    actual_read = ArchiveReader.read
    replacement = torch.nn.Parameter(torch.empty_like(target.norm.bias))

    def mutate(reader, name, **options):
        tensor = actual_read(reader, name, **options)
        target.norm.bias = replacement
        return tensor

    monkeypatch.setattr(ArchiveReader, "read", mutate)
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="registrations changed"):
            archive.hydrate_module(target)
    for name, tensor in target.state_dict(keep_vars=True).items():
        assert tensor is (
            replacement if name == "norm.bias" else original[name]
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_hydration_streams_into_requested_cuda_storage(tmp_path):
    path = tmp_path / "cuda.tza"
    source = SmallLanguageModel().eval()
    save_state_dict(source.state_dict(), path, compression="zlib")
    target = _meta_model()

    with ArchiveReader(path) as archive:
        archive.hydrate_module(target, device_map={"head.weight": "cuda:0"})

    assert target.head.weight is target.tokens.weight
    assert target.head.weight.device == torch.device("cuda:0")
    assert target.block.weight.device == torch.device("cpu")
    torch.testing.assert_close(
        target(torch.tensor([1, 2])).cpu(), source(torch.tensor([1, 2]))
    )
