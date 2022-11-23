import hashlib
import json
from queue import Queue
from threading import Thread

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    _module_select,
    save_state_dict,
    shards,
)


class _Model(torch.nn.Module):
    def __init__(self, *, meta=False, encoder_dtype=torch.float32):
        super().__init__()
        device = "meta" if meta else "cpu"
        self.encoder = torch.nn.Linear(3, 2, dtype=encoder_dtype)
        self.embedding = torch.nn.Embedding(4, 2, device=device)
        self.head = torch.nn.Linear(2, 4, bias=False, device=device)
        self.head.weight = self.embedding.weight
        self.head.weight.requires_grad_(False)
        self.unused = torch.nn.Linear(3, 2, device=device)


def _checkpoint(tmp_path, key=None, *, compression="zlib"):
    source = _Model()
    with torch.no_grad():
        for number, tensor in enumerate(source.parameters(), 1):
            values = torch.arange(tensor.numel()).reshape(tensor.shape)
            tensor.copy_(values + number)
    path, manifest = tmp_path / "model.tza", tmp_path / "model.tzm"
    save_state_dict(source.state_dict(), path, encryption_key=key)
    shards.split_archive(
        path,
        manifest,
        max_shard_bytes=32,
        compression=compression,
        source_encryption_key=key,
    )
    return manifest, source


def test_partial_hydration_scans_each_admitted_shard_once(
    tmp_path, monkeypatch
):
    manifest, source = _checkpoint(tmp_path)
    target = _Model(meta=True, encoder_dtype=torch.float64)
    original = target.encoder.weight
    digests = []
    file_digest = shards._file_digest

    def count_digest(file, metadata, cancel=None):
        digests.append(metadata.st_ino)
        return file_digest(file, metadata, cancel)

    monkeypatch.setattr(shards, "_file_digest", count_digest)
    with shards.ShardedArchiveReader(manifest) as reader:
        first, embed, tied, unused = reader.shard_files
        assert reader.info("encoder.bias").shard == first.name
        assert reader.info("embedding.weight").shard == embed.name
        assert reader.info("head.weight").shard == tied.name
        unused.write_bytes(b"damaged but outside the selected closure")
        assert (
            reader.load_into_module(
                target,
                prefixes=["head", "encoder"],
                dtype_policy="floating",
                device_map={"encoder": "cpu", "head.weight": "cpu:0"},
            )
            is target
        )
        assert digests == [path.stat().st_ino for path in (first, embed, tied)]
    assert target.encoder.weight is original
    assert target.head.weight is target.embedding.weight
    assert not target.head.weight.requires_grad
    assert target.unused.weight.is_meta
    inputs = torch.tensor([[9.0, 8, 7]], dtype=torch.float64)
    torch.testing.assert_close(
        target.encoder(inputs), source.encoder(inputs.float()).double()
    )
    torch.testing.assert_close(
        target.head.weight, source.head.weight, rtol=0, atol=0
    )


def test_late_alias_payload_corruption_does_not_publish_and_releases_reader(
    tmp_path,
):
    manifest, _ = _checkpoint(tmp_path, compression="raw")
    target = _Model(meta=True)
    weight, tied = target.encoder.weight, target.head.weight
    initial = weight.detach().clone()
    with shards.ShardedArchiveReader(manifest) as reader:
        path = next(
            path
            for path in reader.shard_files
            if path.name == reader.info("head.weight").shard
        )
    with ArchiveReader(path) as reader:
        offset = reader.info("head.weight").offset
    with path.open("r+b") as file:
        file.seek(offset)
        value = file.read(1)
        file.seek(offset)
        file.write(bytes([value[0] ^ 1]))
    data = json.loads(manifest.read_bytes())
    next(shard for shard in data["shards"] if shard["file"] == path.name)[
        "sha256"
    ] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))

    with shards.ShardedArchiveReader(manifest) as reader:
        with pytest.raises(IntegrityError, match="head.weight.*SHA-256"):
            reader.load_into_module(
                target, names=["encoder.weight", "embedding.weight"]
            )
        assert target.encoder.weight is weight
        assert (
            target.head.weight is target.embedding.weight is tied
            and tied.is_meta
        )
        torch.testing.assert_close(
            target.encoder.weight, initial, rtol=0, atol=0
        )

        result = Queue()

        def verify_from_peer():
            try:
                reader.verify("encoder.weight")
            except Exception as error:
                result.put(error)
            else:
                result.put(None)

        peer = Thread(target=verify_from_peer, daemon=True)
        peer.start()
        assert result.get(timeout=3) is None
        peer.join(timeout=3)
        assert not peer.is_alive()


def test_authenticated_shard_hydration_uses_protected_private_journals(
    tmp_path, monkeypatch
):
    framing = pytest.importorskip("tensorizer._aead")
    key = bytes(range(32))
    manifest, source = _checkpoint(tmp_path, key)
    target = _Model(meta=True)
    keys = []
    seal = _module_select._Journal.seal

    def capture(journal):
        seal(journal)
        journal.file.seek(0)
        assert (
            journal.file.read(len(framing.ENCRYPTED_MAGIC))
            == framing.ENCRYPTED_MAGIC
        )
        keys.append(journal.key)

    monkeypatch.setattr(_module_select._Journal, "seal", capture)
    with shards.ShardedArchiveReader(manifest, encryption_key=key) as reader:
        reader.load_into_module(target, names=["encoder.bias", "head.weight"])
    assert len(keys) == 2 and keys[0] == keys[1] and keys[0] != key
    torch.testing.assert_close(
        target.encoder.bias, source.encoder.bias, rtol=0, atol=0
    )
    assert target.head.weight is target.embedding.weight
    torch.testing.assert_close(
        target.head.weight, source.head.weight, rtol=0, atol=0
    )


def test_shard_module_hydration_rolls_back_in_place_after_partial_write(
    tmp_path, monkeypatch
):
    manifest, _ = _checkpoint(tmp_path)
    target = _Model(meta=True)
    weight, bias, tied = (
        target.encoder.weight,
        target.encoder.bias,
        target.head.weight,
    )
    original_weight, original_bias = (
        weight.detach().clone(),
        bias.detach().clone(),
    )
    copy = _module_select._copy_into
    failed = False

    def fail_once(tensor, chunks):
        nonlocal failed
        if tensor is bias and not failed:
            failed = True
            tensor[0] = -1024
            raise OSError("synthetic write error")
        copy(tensor, chunks)

    monkeypatch.setattr(_module_select, "_copy_into", fail_once)
    with shards.ShardedArchiveReader(manifest) as reader:
        with pytest.raises(OSError, match="synthetic write error"):
            reader.load_into_module(target, prefixes=["encoder", "head"])
    assert target.encoder.weight is weight and target.encoder.bias is bias
    assert (
        target.head.weight is target.embedding.weight is tied and tied.is_meta
    )
    torch.testing.assert_close(weight, original_weight, rtol=0, atol=0)
    torch.testing.assert_close(bias, original_bias, rtol=0, atol=0)


def test_shard_target_dtype_limit_is_checked_before_open(tmp_path, monkeypatch):
    manifest, _ = _checkpoint(tmp_path)
    target = _Model(meta=True, encoder_dtype=torch.float64)

    def should_not_hash(*args):
        pytest.fail("Selection must be validated before opening a shard")

    monkeypatch.setattr(shards, "_file_digest", should_not_hash)
    with shards.ShardedArchiveReader(manifest, max_tensor_bytes=28) as reader:
        with pytest.raises(
            ArchiveError, match="Target tensor.*materialization limit"
        ):
            reader.load_into_module(
                target, names="encoder.weight", dtype_policy="floating"
            )
    with pytest.raises(ValueError, match="closed"):
        reader.load_into_module(target, names=[])
