import errno
import hashlib
import json
import os
import threading
from collections import OrderedDict

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
)
from torcharchive.archive import save_state_dict
from torcharchive.shards import (
    ShardedArchiveReader,
    ShardPublicationCancelled,
    merge_sharded_archive,
    split_archive,
)

_KEY = bytes(range(32))
_OTHER_KEY = bytes(reversed(range(32)))


@pytest.fixture
def shards(tmp_path):
    source = tmp_path / "source.tza"
    manifest = tmp_path / "model.tzm"
    state = OrderedDict(
        left=torch.arange(3, dtype=torch.float32),
        scalar=torch.tensor(7),
        empty=torch.empty((0, 2), dtype=torch.int16),
        right=torch.tensor(2, dtype=torch.float32),
        wide=torch.arange(4, dtype=torch.float32),
    )
    state._metadata = {"": {"version": 1}}
    save_state_dict(state, source)
    split_archive(source, manifest, max_shard_bytes=20, compression="zlib")
    return manifest, state


def _assert_merge(path, state, names=None, *, key=None):
    names = list(state if names is None else names)
    with ArchiveReader(path, encryption_key=key) as archive:
        assert list(archive) == names
        assert archive.state_metadata == state._metadata
        archive.verify()
        for name in names:
            actual, expected = archive.read(name), state[name]
            assert (actual.dtype, actual.shape) == (
                expected.dtype,
                expected.shape,
            )
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_merge_streams_in_requested_order_and_keeps_metadata(
    shards, tmp_path, monkeypatch, compression
):
    manifest, state = shards
    destination = tmp_path / "merged.tza"
    names = ("wide", "left", "empty", "right")
    chunks = []
    iter_bytes = ArchiveReader.iter_bytes

    def track_chunks(self, name, *, chunk_bytes, verify):
        assert chunk_bytes == 3
        for chunk in iter_bytes(
            self, name, chunk_bytes=chunk_bytes, verify=verify
        ):
            assert 0 < len(chunk) <= 3
            chunks.append((name, verify, len(chunk)))
            yield chunk

    def forbid_materialization(*args, **kwargs):
        raise AssertionError("Merge must stream tensor payloads")

    with monkeypatch.context() as patch:
        patch.setattr(ArchiveReader, "iter_bytes", track_chunks)
        patch.setattr(ArchiveReader, "read", forbid_materialization)
        patch.setattr(ShardedArchiveReader, "read", forbid_materialization)
        assert (
            merge_sharded_archive(
                manifest,
                destination,
                names=iter(names),
                compression=compression,
                chunk_bytes=3,
            )
            == destination
        )

    assert {name for name, _, _ in chunks} == {"wide", "left", "right"}
    for name in names:
        for verify in (False, True):
            assert (
                sum(
                    size
                    for item, verified, size in chunks
                    if name == item and verified == verify
                )
                == state[name].nbytes
            )
    _assert_merge(destination, state, names)
    with ArchiveReader(destination) as archive:
        assert archive.info("wide").codec == compression
        assert archive.info("empty").codec == "raw"


def test_merge_subset_and_empty_selection_skip_unselected_shards(
    shards, tmp_path
):
    manifest, state = shards
    output = tmp_path / "merged.tza"
    with ShardedArchiveReader(manifest) as reader:
        reader.shard_files[-1].unlink()
    merge_sharded_archive(manifest, output, names="left")
    _assert_merge(output, state, names=["left"])
    merge_sharded_archive(manifest, output, names=[])
    _assert_merge(output, state, names=[])
    data = output.read_bytes()
    with pytest.raises(FileNotFoundError):
        merge_sharded_archive(manifest, output)
    assert output.read_bytes() == data


def test_split_reshard_and_merge_preserve_exact_mixed_checkpoint_bytes(
    tmp_path,
):
    source = tmp_path / "mixed.tza"
    first = tmp_path / "first.tzm"
    second = tmp_path / "second.tzm"
    destination = tmp_path / "merged.tza"
    weight = torch.arange(130, dtype=torch.int32)
    zeros = torch.zeros(513, dtype=torch.uint8)
    with ArchiveWriter(source, state_metadata={"": {"version": 3}}) as writer:
        writer.add("weight", weight)
        writer.add("optimizer", zeros, compression="zlib")
    split_archive(source, first, max_shard_bytes=520, compression="preserve")
    with ShardedArchiveReader(first) as reader:
        assert len(reader.shard_files) == 2
        split_archive(
            reader,
            second,
            names=reversed(tuple(reader)),
            max_shard_bytes=2048,
            compression="preserve",
        )
    with ShardedArchiveReader(second) as reader:
        assert len(reader.shard_files) == 1
        assert list(reader) == ["optimizer", "weight"]
        shard_file = reader.shard_files[0]
        with ArchiveReader(shard_file) as shard:
            assert shard.info("optimizer").codec == "zlib"
            assert shard.info("weight").codec == "raw"
            offset = shard.info("optimizer").offset
    merge_sharded_archive(
        second,
        destination,
        names=["weight", "optimizer"],
        compression="preserve",
        chunk_bytes=7,
    )
    assert destination.read_bytes() == source.read_bytes()
    with ArchiveReader(destination) as reader:
        assert torch.equal(reader["optimizer"], zeros)
        assert torch.equal(reader["weight"], weight)
    with shard_file.open("r+b") as file:
        file.seek(offset)
        original = file.read(1)
        file.seek(offset)
        file.write(bytes((original[0] ^ 1,)))
    with pytest.raises(IntegrityError, match="SHA-256"):
        merge_sharded_archive(second, destination, compression="preserve")
    assert destination.read_bytes() == source.read_bytes()


def test_merge_preserves_and_rotates_encryption_by_explicit_choice(
    shards, tmp_path
):
    pytest.importorskip("torcharchive._aead")
    plaintext, state = shards
    source = tmp_path / "source.tze"
    encrypted = tmp_path / "encrypted.tzm"
    output = tmp_path / "merged"
    save_state_dict(state, source, encryption_key=_KEY)
    split_archive(
        source, encrypted, max_shard_bytes=20, source_encryption_key=_KEY
    )

    merge_sharded_archive(plaintext, output, destination_encryption_key=_KEY)
    _assert_merge(output, state, key=_KEY)
    merge_sharded_archive(encrypted, output, source_encryption_key=_KEY)
    _assert_merge(output, state, key=_KEY)
    before = output.read_bytes()
    with pytest.raises(IntegrityError, match="authentication failed"):
        merge_sharded_archive(
            encrypted, output, source_encryption_key=_OTHER_KEY
        )
    assert output.read_bytes() == before

    merge_sharded_archive(
        encrypted,
        output,
        source_encryption_key=_KEY,
        destination_encryption_key=_OTHER_KEY,
        compression="zlib",
    )
    _assert_merge(output, state, key=_OTHER_KEY)
    with pytest.raises(IntegrityError, match="authentication failed"):
        ArchiveReader(output, encryption_key=_KEY)

    merge_sharded_archive(
        encrypted, output, source_encryption_key=_KEY, plaintext_output=True
    )
    _assert_merge(output, state)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"names": ["left", "left"]}, ArchiveError, "selected more than once"),
        ({"names": ["absent"]}, KeyError, "absent"),
        ({"names": [False]}, ArchiveError, "nonempty strings"),
        ({"compression": "unsupported"}, ValueError, "Compression"),
        ({"chunk_bytes": 0}, ValueError, "positive integer"),
        ({"chunk_bytes": True}, ValueError, "positive integer"),
        ({"chunk_bytes": (1 << 20) + 1}, ValueError, "at most"),
        ({"cancel": False}, TypeError, "requires an event"),
        (
            {"plaintext_output": True, "destination_encryption_key": _KEY},
            ValueError,
            "cannot also have an encryption key",
        ),
    ],
)
def test_merge_argument_errors_preserve_destination(
    shards, tmp_path, kwargs, error, message
):
    manifest, _ = shards
    output = tmp_path / "merged.tza"
    output.write_bytes(b"previous")
    with pytest.raises(error, match=message):
        merge_sharded_archive(manifest, output, **kwargs)
    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))


def test_merge_does_not_write_source_generation_or_aliases(shards, tmp_path):
    manifest, _ = shards
    manifest_alias = tmp_path / "manifest-alias"
    os.link(manifest, manifest_alias)
    with ShardedArchiveReader(manifest) as reader:
        shard = reader.shard_files[0]
        shard_alias = tmp_path / "shard-alias"
        os.link(shard, shard_alias)
    before = {path: path.read_bytes() for path in (manifest, shard)}
    for target in (manifest, manifest_alias):
        with pytest.raises(ValueError, match="separate files"):
            merge_sharded_archive(manifest, target)
    for target in (shard, shard.with_name("new.tza")):
        with pytest.raises(
            ArchiveError, match="outside the source shard directory"
        ):
            merge_sharded_archive(manifest, target)
    with pytest.raises(ArchiveError, match="refer to a source shard"):
        merge_sharded_archive(manifest, shard_alias)
    assert {path: path.read_bytes() for path in before} == before


def test_corrupt_later_shard_preserves_destination_and_can_retry(
    shards, tmp_path
):
    manifest, state = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    with ShardedArchiveReader(manifest) as reader:
        last = reader.shard_files[-1]
    original = last.read_bytes()
    last.write_bytes(original[:-4])
    with pytest.raises(IntegrityError, match="failed size or SHA-256"):
        merge_sharded_archive(manifest, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))
    last.write_bytes(original)
    merge_sharded_archive(manifest, destination)
    _assert_merge(destination, state)
    good = destination.read_bytes()
    merge_sharded_archive(manifest, destination)
    assert destination.read_bytes() == good


def test_mutation_after_source_verification_aborts_merge(
    shards, tmp_path, monkeypatch
):
    from torcharchive import shards as module

    manifest, _ = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    copy_tensor = module._copy_tensor
    with ShardedArchiveReader(manifest) as reader:
        first = reader.shard_files[0]
    stamp = first.stat()

    def mutate_shard(*args, **kwargs):
        copy_tensor(*args, **kwargs)
        with first.open("r+b") as file:
            file.seek(12)
            byte = file.read(1)[0]
            file.seek(12)
            file.write(bytes((byte ^ 1,)))
        os.utime(first, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    monkeypatch.setattr(module, "_copy_tensor", mutate_shard)
    with pytest.raises(IntegrityError, match="changed during read"):
        merge_sharded_archive(manifest, destination, names="left")
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))


def test_manifest_replacement_during_merge_preserves_pinned_generation(
    shards, tmp_path, monkeypatch
):
    from torcharchive import shards as module

    manifest, state = shards
    destination = tmp_path / "merged.tza"
    new_source, new_manifest = tmp_path / "later.tza", tmp_path / "later.tzm"
    changed = {"new": torch.tensor([5, 10])}
    save_state_dict(changed, new_source)
    split_archive(new_source, new_manifest, max_shard_bytes=16)
    copy_tensor = module._copy_tensor

    def replace_after_first(*args, **kwargs):
        copy_tensor(*args, **kwargs)
        if new_manifest.exists():
            new_manifest.replace(manifest)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_copy_tensor", replace_after_first)
        merge_sharded_archive(manifest, destination)
    _assert_merge(destination, state)
    merge_sharded_archive(manifest, destination)
    with ArchiveReader(destination) as archive:
        assert list(archive) == ["new"]
        assert torch.equal(archive["new"], changed["new"])


def test_readback_error_prevents_publish(shards, tmp_path, monkeypatch):
    manifest, state = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    commit = ArchiveWriter.commit

    def corrupt_after_commit(writer):
        commit(writer)
        path = writer._output.path
        assert path.name.startswith(".torcharchive-merge-")
        with ArchiveReader(path) as archive:
            offset = archive.info("wide").offset
        with path.open("r+b") as file:
            file.seek(offset)
            file.write(b"\x01")

    with monkeypatch.context() as patch:
        patch.setattr(ArchiveWriter, "commit", corrupt_after_commit)
        with pytest.raises(IntegrityError, match="'wide' SHA-256"):
            merge_sharded_archive(manifest, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))
    merge_sharded_archive(manifest, destination)
    _assert_merge(destination, state)


@pytest.mark.parametrize("change", ["metadata", "shape"])
def test_valid_but_wrong_staging_index_cannot_replace_destination(
    shards, tmp_path, monkeypatch, change
):
    from torcharchive import shards as module

    manifest, state = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    verify = module._verify_merge

    def replace_staged_archive(path, *args):
        alternative = OrderedDict(state)
        alternative._metadata = state._metadata
        if change == "metadata":
            alternative._metadata = {"": {"version": 7}}
        else:
            alternative["left"] = alternative["left"].reshape(1, 3)
        save_state_dict(alternative, path)
        return verify(path, *args)

    monkeypatch.setattr(module, "_verify_merge", replace_staged_archive)
    with pytest.raises(IntegrityError, match="Merged .*disagrees"):
        merge_sharded_archive(manifest, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))


def test_staging_replacement_after_readback_is_rejected(
    shards, tmp_path, monkeypatch
):
    from torcharchive import shards as module

    manifest, _ = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    verify = module._verify_merge

    def replace_after_verify(path, *args):
        revision = verify(path, *args)
        path.write_bytes(b"unexpected staging content")
        return revision

    monkeypatch.setattr(module, "_verify_merge", replace_after_verify)
    with pytest.raises(IntegrityError, match="changed before publication"):
        merge_sharded_archive(manifest, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))


@pytest.mark.parametrize("change", ["metadata", "tensor"])
def test_merge_checks_manifest_against_native_index(shards, tmp_path, change):
    manifest, state = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    with ShardedArchiveReader(manifest) as reader:
        first = reader.shard_files[0]
    revised = OrderedDict(
        (name, state[name]) for name in ("left", "scalar", "empty")
    )
    if change == "metadata":
        revised._metadata = state._metadata
    else:
        revised["left"] = torch.zeros_like(revised["left"])
    save_state_dict(revised, first)
    snapshot = json.loads(manifest.read_text())
    snapshot["shards"][0]["sha256"] = hashlib.sha256(
        first.read_bytes()
    ).hexdigest()
    snapshot["shards"][0]["size"] = first.stat().st_size
    manifest.write_text(json.dumps(snapshot))
    with pytest.raises(
        IntegrityError,
        match="unexpected module metadata|disagrees with its manifest",
    ):
        merge_sharded_archive(manifest, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))


@pytest.mark.parametrize(
    "phase", ["preflight", "copy", "readback", "publication"]
)
def test_cancelled_merge_keeps_previous_output(
    shards, tmp_path, monkeypatch, phase
):
    from torcharchive import shards as module

    manifest, state = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    cancel = threading.Event()
    if phase == "preflight":
        cancel.set()
    elif phase == "publication":
        verify = module._verify_merge

        def verify_then_cancel(*args, **kwargs):
            revision = verify(*args, **kwargs)
            cancel.set()
            return revision

        monkeypatch.setattr(module, "_verify_merge", verify_then_cancel)
    else:
        iter_bytes = ArchiveReader.iter_bytes

        def cancel_while_reading(*args, **kwargs):
            for data in iter_bytes(*args, **kwargs):
                if kwargs["verify"] == (phase == "readback"):
                    cancel.set()
                yield data

        monkeypatch.setattr(ArchiveReader, "iter_bytes", cancel_while_reading)

    with pytest.raises(ShardPublicationCancelled, match="cancelled"):
        merge_sharded_archive(manifest, destination, cancel=cancel)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))
    monkeypatch.undo()
    merge_sharded_archive(manifest, destination)
    _assert_merge(destination, state)


def test_failed_final_rename_keeps_previous_output(
    shards, tmp_path, monkeypatch
):
    manifest, _ = shards
    destination = tmp_path / "merged.tza"
    destination.write_bytes(b"previous")
    replace = os.replace

    def fail_final_rename(source, target):
        if target == destination:
            raise PermissionError(
                errno.EACCES, "replace merged checkpoint", target
            )
        return replace(source, target)

    monkeypatch.setattr(os, "replace", fail_final_rename)
    with pytest.raises(PermissionError, match="replace merged checkpoint"):
        merge_sharded_archive(manifest, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-merge-*"))
