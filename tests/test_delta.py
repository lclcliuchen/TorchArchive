import os
from collections import OrderedDict

import pytest
import torch

from torcharchive import ArchiveError, ArchiveReader, IntegrityError
from torcharchive import delta as deltas
from torcharchive import save_state_dict
from torcharchive.format import ENCRYPTED_MAGIC


def _save(path, entries, metadata=None, **options):
    state = OrderedDict(entries)
    if metadata is not None:
        state._metadata = metadata
    save_state_dict(state, path, **options)


def _damage(path, name):
    with ArchiveReader(path) as source:
        offset = source.info(name).offset
    with path.open("r+b") as file:
        file.seek(offset)
        byte = file.read(1)
        file.seek(offset)
        file.write(bytes([byte[0] ^ 1]))


def test_delta_streams_only_changed_values_and_reconstructs_exact_logical_target(
    tmp_path, monkeypatch
):
    base, target, delta, output = (
        tmp_path / name for name in ("base", "target", "delta", "output")
    )
    unchanged = torch.randint(
        0,
        256,
        (1 << 17,),
        generator=torch.Generator().manual_seed(7),
        dtype=torch.uint8,
    )
    old = {
        "same": unchanged,
        "delete": torch.arange(3),
        "value": torch.tensor([1, 2]),
        "dtype": torch.tensor([4], dtype=torch.int32),
    }
    desired = {
        "added": torch.tensor(-7),
        "dtype": torch.tensor([4], dtype=torch.float32),
        "same": unchanged,
        "value": torch.tensor([1, 3]),
        "empty": torch.empty(3, 0),
    }
    meta = {
        "": {"version": 2, "layout": ["encoder", 12]},
        "encoder": {"version": 3},
    }
    _save(base, old, {"": {"version": 1}})
    _save(target, desired, meta)

    def no_materialization(*args, **kwargs):
        pytest.fail("Delta creation and application must stream tensor bytes")

    with monkeypatch.context() as scope:
        scope.setattr(ArchiveReader, "read", no_materialization)
        assert (
            deltas.create_delta(base, target, delta, chunk_bytes=4096) == delta
        )
        assert (
            deltas.apply_delta(
                base, delta, output, compression="zlib", chunk_bytes=8192
            )
            == output
        )

    with ArchiveReader(delta) as reader:
        assert list(reader) == ["added", "dtype", "value", "empty"]
        manifest = reader.state_metadata[deltas._MARKER]
        assert manifest["version"] == 1
        assert manifest["delta_payload_bytes"] == 28
        assert manifest["target_payload_bytes"] == unchanged.numel() + 28
        assert manifest["target_metadata"] == meta
        reader.verify()
    assert delta.stat().st_size < target.stat().st_size // 20
    with ArchiveReader(output) as reader:
        assert list(reader) == list(desired)
        assert reader.state_metadata == meta
        for name, value in desired.items():
            torch.testing.assert_close(reader[name], value, rtol=0, atol=0)


def test_reordered_metadata_only_delta_preserves_descriptors_and_allows_recompressed_base(
    tmp_path,
):
    base, canonical_base, target, delta, output = (
        tmp_path / name
        for name in ("base", "recompressed", "target", "delta", "output")
    )
    tensors = {"a": torch.ones(8), "b": torch.arange(2)}
    legacy = {
        "wire_version": 5,
        "metadata_only": [
            {
                "name": "only",
                "dtype": "float32",
                "shape": [8],
                "nbytes": 32,
                "legacy_sha256": "a" * 64,
            },
        ],
    }
    old = {"module": {"version": 1}}
    updated = {"module": {"version": 2}, "__torcharchive_legacy__": legacy}
    _save(base, tensors, old)
    _save(canonical_base, tensors, old, compression="zlib")
    _save(target, reversed(list(tensors.items())), updated)
    deltas.create_delta(base, target, delta)
    with ArchiveReader(delta) as archive:
        assert list(archive) == []
        manifest = archive.state_metadata[deltas._MARKER]
        assert manifest["base_sha256"] != manifest["target_sha256"]
    deltas.apply_delta(canonical_base, delta, output)
    with ArchiveReader(output) as rebound:
        assert list(rebound) == ["b", "a"]
        assert rebound.state_metadata == updated
        rebound.verify()


@pytest.mark.parametrize(
    "damage", ["base_identity", "base_removed", "delta_payload"]
)
def test_failed_application_preserves_destination_and_cleans_stage(
    tmp_path, damage
):
    base, target, delta, output = (
        tmp_path / name for name in ("base", "target", "delta", "old-output")
    )
    prior = {
        "old": torch.tensor(1),
        "same": torch.arange(6),
        "changed": torch.tensor(5),
    }
    desired = {"same": prior["same"], "changed": torch.tensor(6)}
    _save(base, prior)
    _save(target, desired)
    deltas.create_delta(base, target, delta)
    output.write_bytes(b"existing destination")

    if damage == "base_identity":
        _save(base, prior, {"": {"version": 1}})
        message = "base identity"
    elif damage == "base_removed":
        _damage(base, "old")
        message = "old.*SHA-256"
    else:
        _damage(delta, "changed")
        message = "changed.*SHA-256"
    with pytest.raises(IntegrityError, match=message):
        deltas.apply_delta(base, delta, output)
    assert output.read_bytes() == b"existing destination"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_creation_validates_unchanged_target_payload_before_replacing_delta(
    tmp_path,
):
    base, target, delta = (
        tmp_path / name for name in ("base", "target", "delta")
    )
    prior = {"shared": torch.ones(5), "fixed": torch.tensor(8)}
    updated = dict(prior, fixed=torch.tensor(9))
    _save(base, prior)
    _save(target, updated)
    _damage(target, "shared")
    delta.write_bytes(b"previous delta")
    with pytest.raises(IntegrityError, match="shared.*SHA-256"):
        deltas.create_delta(base, target, delta)
    assert delta.read_bytes() == b"previous delta"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_snapshot_detects_in_place_change_with_restored_mtime(
    tmp_path, monkeypatch
):
    base, target, delta = (
        tmp_path / name for name in ("base", "target", "delta")
    )
    _save(base, {"stable": torch.tensor(9)})
    _save(target, {"stable": torch.tensor(10)})
    initial = base.stat()
    original = deltas._copy

    def mutate_after_verified(*args, **kwargs):
        original(*args, **kwargs)
        _damage(base, "stable")
        os.utime(base, ns=(initial.st_atime_ns, initial.st_mtime_ns))

    monkeypatch.setattr(deltas, "_copy", mutate_after_verified)
    with pytest.raises(IntegrityError, match="changed during delta operation"):
        deltas.create_delta(base, target, delta)
    assert not delta.exists()
    assert not list(tmp_path.glob(".torcharchive-*"))


@pytest.mark.parametrize(
    "field",
    ["version", "duplicate", "target_digest", "changed_index", "byte_size"],
)
def test_delta_rejects_inconsistent_manifest_and_payload_index(tmp_path, field):
    base, target, delta, forged, output = (
        tmp_path / name
        for name in ("base", "target", "delta", "forged", "output")
    )
    _save(base, {"a": torch.tensor(9)})
    _save(target, {"a": torch.tensor(10)})
    deltas.create_delta(base, target, delta)
    with ArchiveReader(delta) as original:
        state = original.load_state_dict()
    manifest = state._metadata[deltas._MARKER]
    if field == "version":
        manifest["version"] = 100
        message = "version"
    elif field == "duplicate":
        manifest["target_tensors"].append(manifest["target_tensors"][0])
        message = "Duplicate target"
    elif field == "target_digest":
        manifest["target_sha256"] = "a" * 64
        message = "target identity"
    elif field == "changed_index":
        state["a"] = torch.tensor(11)
        message = "payload index"
    else:
        manifest["delta_payload_bytes"] += 1
        message = "payload size"
    save_state_dict(state, forged)
    with pytest.raises(ArchiveError, match=message):
        deltas.apply_delta(base, forged, output)
    assert not output.exists()


def test_encryption_requires_explicit_downgrade_and_key_conflicts_are_resolved(
    tmp_path,
):
    pytest.importorskip("torcharchive._aead")
    base, target, delta, encrypted, plaintext = (
        tmp_path / name
        for name in ("base", "target", "delta", "encrypted", "plaintext")
    )
    first, second, fresh = (
        bytes(range(32)),
        bytes(reversed(range(32))),
        b"a" * 32,
    )
    _save(base, {"original": torch.arange(4)}, encryption_key=first)
    _save(
        target,
        {"original": torch.arange(4), "new": torch.tensor(7)},
        encryption_key=second,
    )
    with pytest.raises(ValueError, match="Different source keys"):
        deltas.create_delta(
            base,
            target,
            delta,
            base_encryption_key=first,
            target_encryption_key=second,
        )
    deltas.create_delta(
        base,
        target,
        delta,
        base_encryption_key=first,
        target_encryption_key=second,
        destination_encryption_key=fresh,
    )
    assert delta.read_bytes().startswith(ENCRYPTED_MAGIC)
    with pytest.raises(IntegrityError, match="authentication failed"):
        deltas.apply_delta(
            base,
            delta,
            encrypted,
            base_encryption_key=first,
            delta_encryption_key=second,
            plaintext_output=True,
        )
    assert not encrypted.exists()
    with pytest.raises(ValueError, match="Different source keys"):
        deltas.apply_delta(
            base,
            delta,
            encrypted,
            base_encryption_key=first,
            delta_encryption_key=fresh,
        )
    deltas.apply_delta(
        base,
        delta,
        plaintext,
        base_encryption_key=first,
        delta_encryption_key=fresh,
        plaintext_output=True,
    )
    with ArchiveReader(plaintext) as reader:
        assert reader["new"].item() == 7
    deltas.apply_delta(
        base,
        delta,
        encrypted,
        base_encryption_key=first,
        delta_encryption_key=fresh,
        destination_encryption_key=second,
    )
    with ArchiveReader(encrypted, encryption_key=second) as reader:
        assert reader["new"].item() == 7


def test_plaintext_and_encrypted_inputs_default_to_protected_delta_and_output(
    tmp_path,
):
    pytest.importorskip("torcharchive._aead")
    base, target, delta, output = (
        tmp_path / name for name in ("base", "target", "delta", "output")
    )
    key = bytes(32)
    _save(base, {"a": torch.tensor(1)})
    _save(target, {"a": torch.tensor(2)}, encryption_key=key)
    deltas.create_delta(base, target, delta, target_encryption_key=key)
    deltas.apply_delta(base, delta, output, delta_encryption_key=key)
    assert output.read_bytes().startswith(ENCRYPTED_MAGIC)
    with ArchiveReader(output, encryption_key=key) as reader:
        assert reader["a"].item() == 2


def test_refuses_hardlink_destination_and_out_of_bounds_chunk(tmp_path):
    base, target, output = (
        tmp_path / name for name in ("base", "target", "output")
    )
    _save(base, {"a": torch.tensor(1)})
    _save(target, {"a": torch.tensor(2)})
    os.link(base, output)
    with pytest.raises(ValueError, match="separate files"):
        deltas.create_delta(base, target, output)
    with pytest.raises(ValueError, match="Delta chunk size"):
        deltas.create_delta(
            base, target, output, chunk_bytes=deltas.CHUNK_BYTES + 1
        )
    assert base.samefile(output)
