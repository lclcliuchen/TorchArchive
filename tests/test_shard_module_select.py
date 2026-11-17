import hashlib
import json
from contextlib import contextmanager
from queue import Queue
from threading import Barrier, Event, Lock, Thread, current_thread

import pytest
import torch

from torcharchive import (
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


@pytest.mark.parametrize("prefetch_workers", [1, 2])
def test_late_alias_payload_corruption_does_not_publish_and_releases_reader(
    tmp_path,
    prefetch_workers,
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

    with shards.ShardedArchiveReader(
        manifest, prefetch_workers=prefetch_workers
    ) as reader:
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


@pytest.mark.parametrize("encrypted", [False, True])
def test_prefetch_hashes_concurrently_and_parses_only_one_selected_index(
    tmp_path,
    monkeypatch,
    encrypted,
):
    if encrypted:
        pytest.importorskip("torcharchive._aead")
    key = bytes(range(32)) if encrypted else None
    manifest, source = _checkpoint(tmp_path, key)
    target = _Model(meta=True)
    copier_thread = current_thread()
    gate, lock = Barrier(2, timeout=5), Lock()
    hashed, parsed, open_files = [], [], []
    digest = shards._file_digest
    open_file = shards._ShardDirectory.open
    read_shard = shards._read_shard

    def count_digest(file, metadata, cancel=None):
        assert current_thread() is not copier_thread
        with lock:
            hashed.append(metadata.st_ino)
            ordinal = len(hashed)
        if ordinal <= 2:
            gate.wait()
        return digest(file, metadata, cancel)

    def track_files(directory, name):
        file, metadata = open_file(directory, name)
        with lock:
            open_files.append(file)
            assert sum(not handle.closed for handle in open_files) <= 2
        return file, metadata

    @contextmanager
    def track_parsing(file, metadata, shard, encryption_key, limit):
        assert current_thread() is copier_thread
        parsed.append(shard.file)
        with read_shard(file, metadata, shard, encryption_key, limit) as reader:
            yield reader

    with shards.ShardedArchiveReader(
        manifest, encryption_key=key, prefetch_workers=2
    ) as reader:
        first, embed, tied, unused = reader.shard_files
        unused.write_bytes(b"unused shard can be damaged")
        monkeypatch.setattr(shards, "_file_digest", count_digest)
        monkeypatch.setattr(shards._ShardDirectory, "open", track_files)
        monkeypatch.setattr(shards, "_read_shard", track_parsing)
        reader.load_into_module(target, prefixes=["encoder", "head"])
        assert parsed == [path.name for path in (first, embed, tied)]
        assert sorted(hashed) == sorted(
            path.stat().st_ino for path in (first, embed, tied)
        )
    assert all(file.closed for file in open_files)
    assert (
        target.head.weight is target.embedding.weight
        and target.unused.weight.is_meta
    )
    torch.testing.assert_close(
        target.encoder.weight, source.encoder.weight, rtol=0, atol=0
    )
    torch.testing.assert_close(
        target.head.weight, source.head.weight, rtol=0, atol=0
    )


def test_prefetch_failure_interrupts_admission_and_closes_every_handle(
    tmp_path, monkeypatch
):
    manifest, _ = _checkpoint(tmp_path)
    target = _Model(meta=True)
    weight, tied = target.encoder.weight, target.head.weight
    prior = weight.detach().clone()
    other_started, other_cancelled = Event(), Event()
    open_files = []
    with shards.ShardedArchiveReader(manifest, prefetch_workers=2) as reader:
        bad, pending, _, _ = reader.shard_files
        first_ino, other_ino = bad.stat().st_ino, pending.stat().st_ino

        def fail_first(file, metadata, cancel=None):
            open_files.append(file)
            if metadata.st_ino == first_ino:
                assert other_started.wait(5)
                raise IntegrityError("synthetic first shard failure")
            assert metadata.st_ino == other_ino
            other_started.set()
            assert cancel.wait(5)
            other_cancelled.set()
            shards._cancel_if_requested(cancel)

        monkeypatch.setattr(shards, "_file_digest", fail_first)
        with pytest.raises(
            IntegrityError, match="synthetic first shard failure"
        ):
            reader.load_into_module(target, prefixes=["encoder", "head"])
        assert other_cancelled.is_set()
        assert len(open_files) == 2 and all(file.closed for file in open_files)
    assert target.encoder.weight is weight
    assert (
        target.head.weight is target.embedding.weight is tied and tied.is_meta
    )
    torch.testing.assert_close(weight, prior, rtol=0, atol=0)


def test_mutating_a_prefetched_shard_before_opening_its_index_is_rejected(
    tmp_path, monkeypatch
):
    manifest, _ = _checkpoint(tmp_path)
    target = _Model(meta=True)
    before = target.encoder.weight.detach().clone()
    tied = target.head.weight
    ready = Event()
    admit, read_shard = shards._admitted_shard, shards._read_shard
    with shards.ShardedArchiveReader(manifest, prefetch_workers=2) as reader:
        first, second, _, _ = reader.shard_files

        @contextmanager
        def announce(directory, shard, cancel=None):
            with admit(directory, shard, cancel) as source:
                if shard.file == second.name:
                    ready.set()
                yield source

        @contextmanager
        def mutate_after_admission(file, metadata, shard, key, limit):
            if shard.file == first.name:
                assert ready.wait(5)
                with second.open("ab") as changed:
                    changed.write(b"modified after digest verification")
            with read_shard(file, metadata, shard, key, limit) as archive:
                yield archive

        monkeypatch.setattr(shards, "_admitted_shard", announce)
        monkeypatch.setattr(shards, "_read_shard", mutate_after_admission)
        with pytest.raises(
            IntegrityError, match="changed after SHA-256 verification"
        ):
            reader.load_into_module(target, prefixes=["encoder", "head"])
    assert (
        target.head.weight is target.embedding.weight is tied and tied.is_meta
    )
    torch.testing.assert_close(target.encoder.weight, before, rtol=0, atol=0)


@pytest.mark.parametrize("workers", [False, 0, 9])
def test_shard_prefetch_worker_limit_validates_before_opening_manifest(
    tmp_path, workers
):
    with pytest.raises(ValueError, match="Prefetch"):
        shards.ShardedArchiveReader(
            tmp_path / "missing.tzm", prefetch_workers=workers
        )


def test_authenticated_shard_hydration_uses_protected_private_journals(
    tmp_path, monkeypatch
):
    framing = pytest.importorskip("torcharchive._aead")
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
