import json
from collections import OrderedDict

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    TorchCheckpointNode,
    TorchCheckpointPlan,
    TorchCheckpointReader,
    TorchCheckpointTensorInfo,
    export_torch_checkpoint,
    extract_torch_checkpoint,
    import_torch_checkpoint,
    save_state_dict,
    save_torch_checkpoint,
)
from torcharchive.cli import main
from torcharchive.format import FOOTER
from torcharchive.torch_checkpoint import _MARKER
from test_http import endpoint as _http_endpoint

endpoint = _http_endpoint


def _state():
    base = torch.arange(56, dtype=torch.float64).reshape(7, 8)
    view = base[2:5, 1:4].transpose(0, 1)
    model = OrderedDict({"weight": base, "transposed": view})
    model._metadata = {"": {"version": 2}}
    return {
        "model": model,
        "optimizer": {"state": {0: torch.ones(16384), "0": [2.0]}},
        "metadata": {
            "flags": [True, None],
            True: "bool-key",
            None: "none-key",
            -1: "negative-key",
        },
        "aliases": [view, model, base[:1, :1].expand(7, 8)],
    }


def test_real_import_selects_joint_subtrees_with_ids_storage_and_metadata(
    tmp_path, monkeypatch
):
    source, archive = tmp_path / "source.pt", tmp_path / "checkpoint.tza"
    state = _state()
    torch.save(state, source)
    import_torch_checkpoint(source, archive, compression="zlib")
    reads = []
    original = ArchiveReader.read

    def record(reader, name, **options):
        reads.append(name)
        return original(reader, name, **options)

    monkeypatch.setattr(ArchiveReader, "read", record)
    with TorchCheckpointReader(
        archive,
        max_storage_bytes=state["model"]["weight"].nbytes,
        prefetch_workers=2,
    ) as reader:
        model, branched, repeated_model, broadcast, repeated_view = (
            reader.read_many(
                [
                    ("model",),
                    ("aliases", 0),
                    ("aliases", 1),
                    ("aliases", 2),
                    ("aliases", 0),
                ]
            )
        )
        assert reads == ["storage/0"]
        assert (
            model is repeated_model
            and branched is repeated_view is model["transposed"]
        )
        assert model._metadata == state["model"]._metadata
        assert (
            model["weight"].untyped_storage()
            is branched.untyped_storage()
            is broadcast.untyped_storage()
        )
        assert (branched.stride(), branched.storage_offset()) == ((1, 8), 17)
        assert branched.dtype == torch.float64 and broadcast.stride() == (0, 0)
        torch.testing.assert_close(
            model["weight"], state["model"]["weight"], rtol=0, atol=0
        )
        with pytest.raises(ArchiveError, match="combined storage byte limit"):
            reader.read()
        with pytest.raises(ArchiveError, match="combined storage byte limit"):
            reader.read(["optimizer", "state", 0])
        assert reader.read(("optimizer", "state", "0", 0)) == 2.0
        assert reader.read(("metadata", True)) == "bool-key"
        assert reader.read(("metadata", None)) == "none-key"
        assert reader.read(("metadata", -1)) == "negative-key"
        assert reader.read_many([]) == () and reads == ["storage/0"]
    with pytest.raises(ValueError, match="closed"):
        reader.read(["model"])


def test_invalid_paths_and_combined_budget_fail_before_any_selected_payload(
    tmp_path, monkeypatch
):
    archive = tmp_path / "checkpoint.tza"
    save_torch_checkpoint(_state(), archive)

    def no_payload(*args, **kwargs):
        pytest.fail("No native storage should be read for invalid selections")

    monkeypatch.setattr(ArchiveReader, "read", no_payload)
    with TorchCheckpointReader(archive, max_storage_bytes=65983) as reader:
        for path in (
            ("missing",),
            ("metadata", 1),
            ("metadata", "flags", True),
            ("metadata", "flags", -1),
            ("metadata", "flags", 8),
            ("model", "weight", 0),
        ):
            with pytest.raises(KeyError, match="Checkpoint path"):
                reader.read_many([("model",), path])
        with pytest.raises(TypeError, match="components"):
            reader.read(("metadata", 1.0))
        with pytest.raises(ValueError, match="lists or tuples"):
            reader.read("model")
        with pytest.raises(ArchiveError, match="combined storage byte limit"):
            reader.read_many([("model",), ("optimizer",)])


def test_selected_storage_digest_failure_is_visible_and_unselected_corruption_is_skipped(
    tmp_path,
):
    archive = tmp_path / "checkpoint.tza"
    state = _state()
    save_torch_checkpoint(state, archive)
    with ArchiveReader(archive) as reader:
        optimizer_offset = reader.info("storage/1").offset
    with archive.open("r+b") as file:
        file.seek(optimizer_offset)
        file.write(b"\xff")
    with TorchCheckpointReader(archive) as reader:
        weights = reader.read(["model"])
        torch.testing.assert_close(
            weights["weight"], state["model"]["weight"], rtol=0, atol=0
        )
        with pytest.raises(IntegrityError, match="storage/1.*SHA-256"):
            reader.read(["optimizer"])
        with pytest.raises(IntegrityError, match="storage/1.*SHA-256"):
            reader.read()


def test_preexisting_destination_survives_invalid_path_bad_storage_and_source_alias(
    tmp_path,
):
    archive, output = tmp_path / "checkpoint.tza", tmp_path / "existing.pt"
    save_torch_checkpoint(_state(), archive)
    output.write_bytes(b"keep previous export")
    with pytest.raises(KeyError, match="does not exist"):
        export_torch_checkpoint(archive, output, paths=[("not_found",)])
    assert output.read_bytes() == b"keep previous export"
    with pytest.raises(ValueError, match="separate files"):
        export_torch_checkpoint(archive, archive, paths=[("model",)])
    with ArchiveReader(archive) as reader:
        offset = reader.info("storage/0").offset
    with archive.open("r+b") as file:
        file.seek(offset)
        file.write(b"\xff")
    with pytest.raises(IntegrityError, match="storage/0.*SHA-256"):
        export_torch_checkpoint(archive, output, paths=[("model",)])
    assert output.read_bytes() == b"keep previous export"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_native_index_budget_rejects_before_loading_metadata(tmp_path):
    archive = tmp_path / "checkpoint.tza"
    save_torch_checkpoint(_state(), archive)
    _, _, length, _ = FOOTER.unpack(archive.read_bytes()[-FOOTER.size :])
    with pytest.raises(
        ArchiveError, match="Archive index exceeds the configured"
    ):
        TorchCheckpointReader(archive, max_index_bytes=length - 1)
    with TorchCheckpointReader(archive, max_index_bytes=length) as reader:
        assert reader.read(("metadata", None)) == "none-key"


def test_unselected_invalid_manifest_node_still_fails_open(
    tmp_path, monkeypatch
):
    archive = tmp_path / "bad.tza"
    storage = OrderedDict({"storage/0": torch.zeros(1)})
    storage._metadata = {
        _MARKER: {
            "version": 1,
            "root": 2,
            "nodes": [
                ["value", "safe"],
                ["tensor", 0, [1], [1], 20, False, False],
                ["dict", [["model", 0], ["unused", 1]]],
            ],
        }
    }
    save_state_dict(storage, archive)
    monkeypatch.setattr(
        ArchiveReader,
        "read",
        lambda *args: pytest.fail(
            "Malformed manifests must not fetch storages"
        ),
    )
    with pytest.raises(ArchiveError, match="storage offset"):
        TorchCheckpointReader(archive)


def test_cli_exports_a_subtree_or_joint_tuple(tmp_path):
    archive, one, many = (
        tmp_path / name for name in ("checkpoint.tza", "one.pt", "many.pt")
    )
    state = _state()
    save_torch_checkpoint(state, archive)
    main(
        [
            "export-torch-checkpoint",
            str(archive),
            str(one),
            "--path",
            '["model"]',
            "--max-storage-bytes",
            "448",
        ]
    )
    restored = torch.load(one, weights_only=True)
    assert restored._metadata == state["model"]._metadata
    main(
        [
            "export-torch-checkpoint",
            str(archive),
            str(many),
            "--path",
            '["model", "transposed"]',
            "--path",
            '["aliases",0]',
        ]
    )
    first, repeated = torch.load(many, weights_only=True)
    assert first is repeated and first.storage_offset() == 17


def test_encrypted_native_checkpoint_selection_preserves_export_plaintext_intent(
    tmp_path,
):
    pytest.importorskip("torcharchive._aead")
    archive, output = tmp_path / "training.tze", tmp_path / "model.pt"
    key = bytes(range(32))
    save_torch_checkpoint(_state(), archive, encryption_key=key)
    with TorchCheckpointReader(
        archive, encryption_key=key, max_storage_bytes=448
    ) as reader:
        assert reader.read(["model"])["weight"].shape == (7, 8)
    with pytest.raises(ValueError, match="explicit plaintext output"):
        export_torch_checkpoint(
            archive, output, encryption_key=key, paths=[("model",)]
        )
    export_torch_checkpoint(
        archive,
        output,
        encryption_key=key,
        plaintext_output=True,
        paths=[("model",)],
        max_storage_bytes=448,
    )
    assert torch.load(output, weights_only=True)["weight"].shape == (7, 8)


def test_checkpoint_plan_reports_aliases_and_cost_without_payload_reads(
    tmp_path, endpoint, monkeypatch
):
    path = tmp_path / "training.tza"
    state = _state()
    save_torch_checkpoint(state, path, compression="zlib")
    endpoint.archive = path.read_bytes()
    with ArchiveReader(path) as archive:
        encoded = archive.info("storage/0").stored_nbytes
    limit = state["model"]["weight"].nbytes

    def no_payload(*args, **kwargs):
        pytest.fail(
            "Checkpoint planning must never read or allocate tensor payloads"
        )

    monkeypatch.setattr(ArchiveReader, "read", no_payload)
    monkeypatch.setattr(torch, "empty", no_payload)
    with TorchCheckpointReader(
        endpoint.url, http=True, max_storage_bytes=limit
    ) as reader:
        endpoint.requests.clear()
        plan = reader.plan(
            [("model", "transposed"), ("aliases", 0), ("aliases", 2)]
        )
        assert plan == TorchCheckpointPlan(3, 2, 1, limit, encoded, True)
        whole = reader.plan()
        assert whole.storage_count == 2
        assert (
            whole.storage_bytes == limit + state["optimizer"]["state"][0].nbytes
        )
        assert not whole.fits_storage_limit
        assert 0 < whole.stored_payload_bytes < whole.storage_bytes
        assert reader.plan([]) == TorchCheckpointPlan(0, 0, 0, 0, 0, True)
        assert reader.plan([("metadata", True)]).storage_count == 0
        with pytest.raises(KeyError, match="Checkpoint path"):
            reader.plan([("metadata", 1)])
        assert not endpoint.requests
    with pytest.raises(ValueError, match="closed"):
        reader.plan()


def test_plan_torch_checkpoint_cli_reports_typed_selection(tmp_path, capsys):
    path = tmp_path / "training.tza"
    save_torch_checkpoint(_state(), path)
    main(
        [
            "plan-torch-checkpoint",
            str(path),
            "--path",
            '["optimizer","state",0]',
            "--path",
            '["optimizer","state","0",0]',
            "--max-storage-bytes",
            "20",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "path_count": 2,
        "object_count": 2,
        "storage_count": 1,
        "storage_bytes": 16384 * 4,
        "stored_payload_bytes": 16384 * 4,
        "fits_storage_limit": False,
    }


def test_verified_selection_reads_each_storage_once_without_materialization(
    tmp_path, endpoint, monkeypatch
):
    path = tmp_path / "training.tza"
    save_torch_checkpoint(_state(), path)
    endpoint.archive = path.read_bytes()
    with ArchiveReader(path) as archive:
        model = archive.info("storage/0")

    def no_allocation(*args, **kwargs):
        pytest.fail("Checking storage must not allocate a PyTorch tensor")

    monkeypatch.setattr(torch, "empty", no_allocation)
    with TorchCheckpointReader(
        endpoint.url, http=True, max_storage_bytes=1
    ) as reader:
        endpoint.requests.clear()
        result = reader.verify_many([("model",), ("aliases", 0), ("model",)])
        assert not result.fits_storage_limit
        assert result.storage_count == 1
        assert result.storage_bytes == model.nbytes
        assert [(start, end) for start, end, *_ in endpoint.requests] == [
            (model.offset, model.offset + model.stored_nbytes - 1)
        ]
        assert reader.verify(("metadata", None)).storage_bytes == 0
        assert len(endpoint.requests) == 1


def test_verified_checkpoint_cli_reports_failure_for_corrupt_selected_storage(
    tmp_path, capsys
):
    path = tmp_path / "training.tza"
    save_torch_checkpoint(_state(), path)
    with ArchiveReader(path) as archive:
        offset = archive.info("storage/1").offset
    with path.open("r+b") as file:
        file.seek(offset)
        previous = file.read(1)
        file.seek(offset)
        file.write(bytes((previous[0] ^ 1,)))
    main(["verify-torch-checkpoint", str(path), "--path", '["model"]'])
    assert json.loads(capsys.readouterr().out)["storage_count"] == 1
    with pytest.raises(IntegrityError, match="storage/1.*SHA-256"):
        with TorchCheckpointReader(path) as reader:
            reader.verify()


def test_native_projection_preserves_graph_aliases_and_metadata_without_allocation(
    tmp_path, monkeypatch
):
    source, output = tmp_path / "source.tza", tmp_path / "selected.tza"
    state = _state()
    save_torch_checkpoint(state, source)

    def no_allocation(*args, **kwargs):
        pytest.fail("Native checkpoint extraction must not materialize tensors")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", no_allocation)
        result = extract_torch_checkpoint(
            source,
            output,
            paths=[
                ("optimizer", "state", "0"),
                ("model",),
                ("aliases", 0),
                ("model",),
            ],
            compression="zlib",
        )
    assert result == output
    with TorchCheckpointReader(output) as reader:
        assert reader.plan().storage_count == 1
        literal, model, view, repeated = reader.read()
        assert literal == [2.0]
        assert model is repeated and model["transposed"] is view
        assert model._metadata == state["model"]._metadata
        assert (
            view.untyped_storage().data_ptr()
            == model["weight"].untyped_storage().data_ptr()
        )
        assert view.stride() == (1, 8) and view.storage_offset() == 17
        torch.testing.assert_close(
            model["weight"], state["model"]["weight"], rtol=0, atol=0
        )


def test_remote_projection_fetches_only_selected_storage_and_remaps_indices(
    tmp_path, endpoint
):
    source, output = tmp_path / "source.tza", tmp_path / "selected.tza"
    state = _state()
    save_torch_checkpoint(state, source)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(source) as reader:
        unused = reader.info("storage/0")
    main(
        [
            "extract-torch-checkpoint",
            endpoint.url,
            str(output),
            "--http",
            "--path",
            '["optimizer","state",0]',
        ]
    )
    assert all(
        end < unused.offset or start >= unused.offset + unused.stored_nbytes
        for start, end, *_ in endpoint.requests
    )
    with ArchiveReader(output) as reader:
        assert list(reader) == ["storage/0"]
    with TorchCheckpointReader(output) as reader:
        torch.testing.assert_close(
            reader.read(), state["optimizer"]["state"][0], rtol=0, atol=0
        )


def test_native_projection_keeps_incumbent_on_selected_corruption_or_invalid_path(
    tmp_path,
):
    source, output = tmp_path / "source.tza", tmp_path / "selected.tza"
    save_torch_checkpoint(_state(), source)
    with ArchiveReader(source) as reader:
        offset = reader.info("storage/1").offset
    with source.open("r+b") as file:
        file.seek(offset)
        previous = file.read(1)
        file.seek(offset)
        file.write(bytes((previous[0] ^ 1,)))
    extract_torch_checkpoint(source, output, paths=[("model",)])
    incumbent = output.read_bytes()
    with pytest.raises(KeyError, match="Checkpoint path"):
        extract_torch_checkpoint(source, output, paths=[("unknown",)])
    assert output.read_bytes() == incumbent
    with pytest.raises(IntegrityError, match="SHA-256"):
        extract_torch_checkpoint(
            source, output, paths=[("model",), ("optimizer",)]
        )
    assert output.read_bytes() == incumbent
    assert set(tmp_path.iterdir()) == {source, output}


def test_native_projection_retains_encryption_and_empty_tuple_selection(
    tmp_path,
):
    pytest.importorskip("cryptography")
    key = b"k" * 32
    source, retained, empty = (
        tmp_path / name for name in ("source", "retained", "empty")
    )
    save_torch_checkpoint(_state(), source, encryption_key=key)
    extract_torch_checkpoint(
        source, retained, source_encryption_key=key, paths=[("metadata", True)]
    )
    with TorchCheckpointReader(retained, encryption_key=key) as reader:
        assert reader.read() == "bool-key"
        assert reader.plan().storage_count == 0
    extract_torch_checkpoint(
        source,
        empty,
        source_encryption_key=key,
        plaintext_output=True,
        paths=[],
    )
    with TorchCheckpointReader(empty) as reader:
        assert reader.read() == ()


def test_remote_projection_coalesces_adjacent_selected_storage(
    tmp_path, endpoint
):
    source, output = tmp_path / "source.tza", tmp_path / "selected.tza"
    save_torch_checkpoint(_state(), source)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(source) as reader:
        first, second = reader.info("storage/0"), reader.info("storage/1")

    extract_torch_checkpoint(
        endpoint.url, output, http=True, paths=[("model",), ("optimizer",)]
    )
    payload_reads = [
        (start, end)
        for start, end, *_ in endpoint.requests
        if start >= first.offset and end < second.offset + second.stored_nbytes
    ]
    assert payload_reads == [
        (first.offset, second.offset + second.stored_nbytes - 1)
    ]
    with TorchCheckpointReader(output) as reader:
        assert reader.verify().storage_count == 2


def test_checkpoint_describes_typed_paths_and_views_without_payload_requests(
    tmp_path, endpoint
):
    path = tmp_path / "training.tza"
    save_torch_checkpoint(_state(), path)
    endpoint.archive = path.read_bytes()
    with TorchCheckpointReader(
        endpoint.url, http=True, max_storage_bytes=1
    ) as reader:
        endpoint.requests.clear()
        assert reader.describe() == TorchCheckpointNode(
            "dict", keys=("model", "optimizer", "metadata", "aliases")
        )
        optimizer = reader.describe(("optimizer", "state"))
        assert optimizer.keys == (0, "0")
        assert [type(key) for key in optimizer.keys] == [int, str]
        assert reader.describe(("aliases",)) == TorchCheckpointNode(
            "list", length=3
        )
        assert reader.describe(("metadata", True)) == TorchCheckpointNode(
            "literal", value_type="str"
        )
        view = reader.describe(("aliases", 0))
        assert (
            view
            == reader.describe(("model", "transposed"))
            == TorchCheckpointNode(
                "tensor",
                tensor=TorchCheckpointTensorInfo(
                    dtype="float64",
                    shape=(3, 3),
                    stride=(1, 8),
                    storage_offset=17,
                    storage_name="storage/0",
                    storage_bytes=448,
                    requires_grad=False,
                    parameter=False,
                ),
            )
        )
        with pytest.raises(KeyError, match="Checkpoint path"):
            reader.describe(("metadata", 1))
        assert not endpoint.requests


def test_inspect_torch_checkpoint_cli_exposes_container_paths(tmp_path, capsys):
    path = tmp_path / "training.tza"
    save_torch_checkpoint(_state(), path)
    main(
        [
            "inspect-torch-checkpoint",
            str(path),
            "--path",
            '["optimizer","state"]',
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "dict"
    assert result["keys"] == [0, "0"]
    assert result["tensor"] is None
