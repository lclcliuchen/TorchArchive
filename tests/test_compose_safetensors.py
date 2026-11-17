import hashlib

import pytest
import torch

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    RemoteSafetensorsIndexReader,
    SafetensorsShardIdentity,
    TensorSelection,
    compose_archive,
    save_state_dict,
)
from test_safetensors_remote import (
    FIRST,
    THIRD,
    _extent,
    _header_digest,
    _parts,
)
from test_safetensors_remote import official_checkpoint as _official_checkpoint
from test_safetensors_remote import storage_server as _storage_server

official_checkpoint = _official_checkpoint
storage_server = _storage_server


def _identity(server, member):
    obj = server.objects[member]
    return SafetensorsShardIdentity(
        obj.etag,
        header_sha256=_header_digest(obj.data),
    )


def _digest(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def test_composes_remote_safetensors_with_native_archive_without_reading_unselected_payload(
    tmp_path,
    storage_server,
    official_checkpoint,
):
    values, _, anchor = official_checkpoint
    native = tmp_path / "version.tza"
    save_state_dict({"epoch": torch.tensor(3)}, native)
    dest = tmp_path / "result.tza"
    entries = [
        TensorSelection("remote", "weight", "renamed.weight"),
        TensorSelection(
            "remote", "bias", "renamed.bias", _digest(values["bias"])
        ),
        TensorSelection("native", "epoch", "epoch"),
    ]
    with (
        ArchiveReader(native) as base,
        RemoteSafetensorsIndexReader(
            storage_server.index,
            http=True,
            expected_index_sha256=anchor,
            shard_identities={FIRST: _identity(storage_server, FIRST)},
            tensor_sha256={"weight": _digest(values["weight"])},
            max_tensor_bytes=1,
            max_selection_bytes=1,
        ) as remote,
    ):
        compose_archive(dest, {"remote": remote, "native": base}, entries)
    with ArchiveReader(dest) as output:
        assert list(output) == ["renamed.weight", "renamed.bias", "epoch"]
        assert torch.equal(output["renamed.weight"], values["weight"])
        assert torch.equal(output["renamed.bias"], values["bias"])
        assert output["epoch"].item() == 3

    reads = _parts(storage_server, FIRST)
    unused_start, unused_end = _extent(
        storage_server.objects[FIRST].data, "untouched.large"
    )
    assert all(
        stop < unused_start or start >= unused_end for start, stop, *_ in reads
    )
    assert (
        sum((start, stop) == (0, 0) for start, stop, *_ in reads) == 2
    )  # header and shared payload cursor
    assert not _parts(storage_server, THIRD)


@pytest.mark.parametrize("absent", ["index", "header", "payload"])
def test_safetensors_composition_requires_explicit_trust_pins(
    tmp_path,
    storage_server,
    official_checkpoint,
    absent,
):
    values, _, anchor = official_checkpoint
    options = {
        "expected_index_sha256": anchor if absent != "index" else None,
        "shard_identities": (
            {FIRST: _identity(storage_server, FIRST)}
            if absent != "header"
            else {}
        ),
        "tensor_sha256": (
            {"weight": _digest(values["weight"])}
            if absent != "payload"
            else None
        ),
    }
    destination = tmp_path / "previous.tza"
    destination.write_bytes(b"previous")
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, **options
    ) as reader:
        with pytest.raises(IntegrityError, match="trusted"):
            compose_archive(
                destination,
                {"safe": reader},
                [TensorSelection("safe", "weight", "weight")],
            )
        if absent in ("index", "header"):
            assert not _parts(storage_server, FIRST)
    assert destination.read_bytes() == b"previous"


def test_corrupt_remote_tensor_keeps_existing_composition(
    tmp_path,
    storage_server,
    official_checkpoint,
):
    values, _, anchor = official_checkpoint
    identity = _identity(storage_server, FIRST)
    wire = bytearray(storage_server.objects[FIRST].data)
    _, stop = _extent(wire, "bias")
    wire[stop - 1] ^= 1
    storage_server.objects[FIRST].data = bytes(wire)
    dest = tmp_path / "prior.tza"
    dest.write_bytes(b"prior")
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        expected_index_sha256=anchor,
        shard_identities={FIRST: identity},
        tensor_sha256={
            "weight": _digest(values["weight"]),
            "bias": _digest(values["bias"]),
        },
    ) as remote:
        with pytest.raises(IntegrityError, match="bias"):
            compose_archive(
                dest,
                {"remote": remote},
                [
                    TensorSelection("remote", "weight", "weight"),
                    TensorSelection("remote", "bias", "bias"),
                ],
            )
    assert dest.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".torcharchive-compose-*"))
