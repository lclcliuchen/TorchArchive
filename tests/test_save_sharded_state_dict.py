import json
from collections import OrderedDict
from threading import Barrier, Event, current_thread

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
    ShardedArchiveReader,
    ShardPublicationCancelled,
    save_sharded_state_dict,
    save_state_dict,
    shards,
    split_archive,
)


def _state():
    base = torch.arange(48, dtype=torch.float32).reshape(8, 6).T
    state = OrderedDict(
        left=base,
        extra=torch.arange(3, dtype=torch.int16),
        right=base,
        empty=torch.empty(0, 6, dtype=torch.float32),
    )
    state._metadata = {"": {"version": 1}, "layer": {"version": 4}}
    return state


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_direct_sharded_writer_matches_existing_write_and_split(
    tmp_path, compression
):
    state = _state()
    source, expected, actual = (
        tmp_path / name
        for name in ("ordinary.tza", "expected.tzm", "direct.tzm")
    )
    names = ("right", "extra", "left", "empty")
    budget = state["left"].nbytes + state["extra"].nbytes
    save_state_dict(state, source, compression=compression)
    split_archive(
        source,
        expected,
        max_shard_bytes=budget,
        names=names,
        compression="preserve",
    )
    result = save_sharded_state_dict(
        state,
        actual,
        max_shard_bytes=budget,
        names=(name for name in names),
        compression=compression,
    )
    assert result == actual
    old, new = [json.loads(path.read_bytes()) for path in (expected, actual)]
    assert old.pop("directory") != new.pop("directory")
    assert old == new
    with ShardedArchiveReader(actual) as reader:
        assert len(reader.shard_files) == 2 and list(reader) == list(names)
        assert reader.state_metadata == state._metadata
        for name in names:
            assert reader[name].equal(state[name])


def test_direct_sharded_writer_keeps_directory_clean_on_invalid_inputs(
    tmp_path,
):
    manifest = tmp_path / "model.tzm"
    state = _state()
    with pytest.raises(ArchiveError, match="exceeds the shard byte budget"):
        save_sharded_state_dict(state, manifest, max_shard_bytes=6)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ArchiveError, match="selected more than once"):
        save_sharded_state_dict(
            state, manifest, max_shard_bytes=192, names=["left", "left"]
        )
    with pytest.raises(KeyError, match="missing"):
        save_sharded_state_dict(
            state, manifest, max_shard_bytes=192, names=["missing"]
        )
    with pytest.raises(ArchiveError, match="materialized dense strided tensor"):
        save_sharded_state_dict(
            {"meta": torch.empty(4, device="meta")},
            manifest,
            max_shard_bytes=192,
        )
    assert not list(tmp_path.iterdir())
    save_sharded_state_dict(state, manifest, max_shard_bytes=1, names=[])
    before = manifest.read_bytes()
    with pytest.raises(FileExistsError):
        save_sharded_state_dict(state, manifest, max_shard_bytes=192)
    assert manifest.read_bytes() == before
    with ShardedArchiveReader(manifest) as empty:
        assert not empty.shard_files and empty.state_metadata == state._metadata


def test_direct_sharded_writer_checks_cpu_mutation_before_publishing(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "model.tzm"
    state = _state()
    write_manifest = shards._write_manifest

    def change_after_last_shard(file, data, key):
        state["left"].add_(1)
        return write_manifest(file, data, key)

    with monkeypatch.context() as patch:
        patch.setattr(shards, "_write_manifest", change_after_last_shard)
        with pytest.raises(
            IntegrityError, match="changed during sharded serialization"
        ):
            save_sharded_state_dict(state, manifest, max_shard_bytes=192)
    assert not list(tmp_path.iterdir())


def test_direct_sharded_writer_handles_cancellation_and_encryption(
    tmp_path, monkeypatch
):
    pytest.importorskip("torcharchive._aead")
    manifest = tmp_path / "model.tzm"
    state = _state()
    cancellation = Event()
    original = ArchiveWriter.add

    def cancel_after_write(self, *args, **kwargs):
        entry = original(self, *args, **kwargs)
        cancellation.set()
        return entry

    with monkeypatch.context() as patch:
        patch.setattr(ArchiveWriter, "add", cancel_after_write)
        with pytest.raises(ShardPublicationCancelled):
            save_sharded_state_dict(
                state, manifest, max_shard_bytes=192, cancel=cancellation
            )
    assert not list(tmp_path.iterdir())

    key = bytes(range(32))
    save_sharded_state_dict(
        state,
        manifest,
        max_shard_bytes=192,
        compression="zlib",
        encryption_key=key,
    )
    with ShardedArchiveReader(manifest, encryption_key=key) as reader:
        assert all(path.suffix == ".tze" for path in reader.shard_files)
        assert list(reader) == list(state)
        assert reader["right"].equal(state["right"])


def test_direct_sharded_writer_uses_the_requested_bounded_cpu_workers(
    tmp_path, monkeypatch
):
    from torcharchive._archive_encode import _TensorEncoding

    state = _state()
    sequential, threaded = tmp_path / "serial.tzm", tmp_path / "parallel.tzm"
    save_sharded_state_dict(
        state, sequential, max_shard_bytes=198, compression="zlib"
    )
    used = {}
    rendezvous = Barrier(2, timeout=5)
    encode = _TensorEncoding.encode

    def meet(self, chunks, **kwargs):
        if self.name in {"left", "extra"}:
            used[self.name] = current_thread().name
            rendezvous.wait()
        yield from encode(self, chunks, **kwargs)

    monkeypatch.setattr(_TensorEncoding, "encode", meet)
    save_sharded_state_dict(
        state,
        threaded,
        max_shard_bytes=198,
        compression="zlib",
        encode_workers=2,
    )
    assert len(set(used.values())) == 2
    left, right = (
        json.loads(path.read_bytes()) for path in (sequential, threaded)
    )
    assert left.pop("directory") != right.pop("directory")
    assert left == right


def test_direct_sharded_writer_keeps_mixed_codecs_and_maps_hot_weights(
    tmp_path,
):
    state = _state()
    target = tmp_path / "mixed.tzm"
    save_sharded_state_dict(
        state,
        target,
        max_shard_bytes=198,
        names=["left", "extra", "right"],
        compression="zlib",
        encode_workers=2,
        tensor_compression={"left": "raw", "right": "raw", "empty": "raw"},
    )
    with ShardedArchiveReader(target) as reader:
        assert list(reader) == ["left", "extra", "right"]
        restored = reader.map_state_dict(["left", "right"])
        assert all(restored[name].equal(state[name]) for name in restored)
        with ArchiveReader(reader.shard_files[0]) as archive:
            assert archive.info("left").codec == "raw"
            assert archive.info("extra").codec == "zlib"


def test_cli_packs_selected_state_shards_with_named_codecs(tmp_path, capsys):
    from torcharchive.cli import main

    state = _state()
    source, manifest, archive = (
        tmp_path / name for name in ("data.pt", "model.tzm", "model.tza")
    )
    torch.save(state, source)
    options = [
        "--compression",
        "zlib",
        "--tensor-compression",
        "left",
        "raw",
        "--encode-workers",
        "2",
    ]
    failed = tmp_path / "failed.tzm"
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "pack-shards",
                str(source),
                str(failed),
                "left",
                "--max-shard-bytes",
                "198",
                *options,
                "--tensor-compression",
                "left",
                "zlib",
            ]
        )
    assert "more than one codec override" in capsys.readouterr().err
    assert not failed.exists()
    main(
        [
            "pack-shards",
            str(source),
            str(manifest),
            "left",
            "extra",
            "--max-shard-bytes",
            "198",
            *options,
        ]
    )
    main(["pack", str(source), str(archive), *options])
    with ShardedArchiveReader(manifest) as reader:
        assert list(reader) == ["left", "extra"]
        assert reader.state_metadata == state._metadata
        with (
            ArchiveReader(reader.shard_files[0]) as member,
            ArchiveReader(archive) as full,
        ):
            assert member.info("left").codec == full.info("left").codec == "raw"
            assert (
                member.info("extra").codec == full.info("extra").codec == "zlib"
            )
        assert reader["left"].equal(state["left"])
