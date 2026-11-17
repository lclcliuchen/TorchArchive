import math
import struct
from collections import OrderedDict

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    export_torch_checkpoint,
    import_torch_checkpoint,
    load_torch_checkpoint,
    save_state_dict,
    save_torch_checkpoint,
)
from torcharchive.cli import main
from torcharchive.torch_checkpoint import _MARKER


class _UserClass:
    def __init__(self):
        self.label = "ordinary test object"


def _training_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(201)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)
        )
    optimizer = torch.optim.AdamW(model.parameters(), amsgrad=True)
    model(torch.arange(1, 5, dtype=torch.float32)).sum().backward()
    optimizer.step()
    matrix = torch.arange(72, dtype=torch.float64).reshape(9, 8)
    transposed = matrix[2:5, 1:4].transpose(0, 1)
    original = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "values": [
            matrix,
            transposed,
            matrix[:1, :1].expand(3, 5),
            matrix[1:1],
        ],
        "metadata": (
            17,
            -2,
            True,
            None,
            "loss",
            b"opaque bytes",
            matrix.shape,
            -0.0,
            float("inf"),
        ),
        "parameter": torch.nn.Parameter(matrix[0, 0:2], requires_grad=True),
    }
    original["training_progress"] = OrderedDict(current=17, previous=16)
    original["training_progress"]._metadata = {"stage": {"name": "test"}}
    original["duplicates"] = [
        transposed,
        original["values"],
        original["training_progress"],
        original["parameter"],
    ]
    return original


def _assert_tree(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.stride() == expected.stride()
        assert actual.storage_offset() == expected.storage_offset()
        assert actual.requires_grad == expected.requires_grad
    elif isinstance(expected, dict):
        assert tuple(actual) == tuple(expected)
        for key in expected:
            _assert_tree(actual[key], expected[key])
        if isinstance(expected, OrderedDict):
            assert hasattr(actual, "_metadata") == hasattr(
                expected, "_metadata"
            )
            if hasattr(expected, "_metadata"):
                _assert_tree(actual._metadata, expected._metadata)
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for item, source in zip(actual, expected):
            _assert_tree(item, source)
    else:
        assert actual == expected
        if type(expected) is float:
            assert math.copysign(1, actual) == math.copysign(1, expected)


def _assert_shared(state):
    base, transpose, broadcast, empty = state["values"]
    repeated, values, progress, parameter = state["duplicates"]
    assert repeated is transpose and values is state["values"]
    assert (
        progress is state["training_progress"]
        and parameter is state["parameter"]
    )
    assert all(
        tensor.untyped_storage() is base.untyped_storage()
        for tensor in (transpose, broadcast, empty, parameter)
    )
    base[2, 1] = 1024
    assert transpose[0, 0].item() == 1024
    base[2, 1] = 17


def test_real_torch_zip_roundtrip_preserves_optimizer_state_and_shared_views(
    tmp_path, monkeypatch
):
    source, native, output = (
        tmp_path / name
        for name in ("training.pt", "training.tza", "restored.pt")
    )
    state = _training_state()
    torch.save(state, source)
    original_load = torch.load
    calls = []

    def require_weights_only(file, *args, **options):
        calls.append(options)
        return original_load(file, *args, **options)

    with monkeypatch.context() as scope:
        scope.setattr(torch, "load", require_weights_only)
        assert (
            import_torch_checkpoint(source, native, compression="zlib")
            == native
        )
    assert calls == [{"weights_only": True, "map_location": "cpu"}]
    with torch.inference_mode():
        restored = load_torch_checkpoint(native)
    _assert_tree(restored, state)
    _assert_shared(restored)
    assert export_torch_checkpoint(native, output) == output
    parsed = torch.load(output, weights_only=True, map_location="cpu")
    _assert_tree(parsed, state)
    _assert_shared(parsed)
    assert torch.load is original_load


def test_same_storage_read_once_and_charged_once_at_exact_limit(
    tmp_path, monkeypatch
):
    path = tmp_path / "single-storage.tza"
    source = torch.arange(100, dtype=torch.int32)
    views = [source[4:45], source[9:15], source[0:1].expand(5000)]
    save_torch_checkpoint(views, path, max_storage_bytes=source.nbytes)
    original = ArchiveReader.read
    seen = []

    def track(reader, name, **kwargs):
        seen.append(name)
        return original(reader, name, **kwargs)

    monkeypatch.setattr(ArchiveReader, "read", track)
    with pytest.raises(ArchiveError, match="combined storage byte limit"):
        load_torch_checkpoint(path, max_storage_bytes=source.nbytes - 1)
    assert seen == []
    result = load_torch_checkpoint(path, max_storage_bytes=source.nbytes)
    assert seen == ["storage/0"]
    assert result[-1].stride() == (0,) and result[-1].numel() == 5000
    with ArchiveReader(path) as archive:
        assert archive.info("storage/0").nbytes == source.nbytes


def test_native_checkpoint_handles_nan_bytes_and_no_tensors(tmp_path):
    path = tmp_path / "metadata.tza"
    nan = struct.unpack(">d", bytes.fromhex("7ff8000000000005"))[0]
    source = OrderedDict({None: (), False: [nan, b"\0\xff"], 7: "x"})
    source._metadata = None
    save_torch_checkpoint(source, path)
    with ArchiveReader(path) as archive:
        assert not list(archive)
    result = load_torch_checkpoint(path)
    assert type(result) is OrderedDict and list(result) == [None, False, 7]
    assert result._metadata is None and result[False][1] == b"\0\xff"
    assert struct.pack(">d", result[False][0]) == bytes.fromhex(
        "7ff8000000000005"
    )


def test_zip_rejects_even_caller_allowlisted_objects_before_weights_only_loader(
    tmp_path, monkeypatch
):
    source, output = tmp_path / "custom.pt", tmp_path / "original.tza"
    torch.save({"custom": _UserClass()}, source)
    output.write_bytes(b"preserve me")
    with torch.serialization.safe_globals([_UserClass]):
        globals_before = set(torch.serialization.get_safe_globals())
        monkeypatch.setattr(
            torch,
            "load",
            lambda *args, **kwargs: pytest.fail(
                "Unsupported globals must fail before loading"
            ),
        )
        with pytest.raises(
            ArchiveError, match="built-in PyTorch weights-only allowlist"
        ):
            import_torch_checkpoint(source, output)
        assert set(torch.serialization.get_safe_globals()) == globals_before
    assert output.read_bytes() == b"preserve me"


def test_checkpoint_import_rejects_unpatched_torch_and_old_container(
    tmp_path, monkeypatch
):
    source, output = tmp_path / "old.pt", tmp_path / "native.tza"
    torch.save(
        {"value": torch.tensor(1)}, source, _use_new_zipfile_serialization=False
    )
    with monkeypatch.context() as scope:
        scope.setattr(torch, "__version__", "2.5.1")
        scope.setattr(
            torch,
            "load",
            lambda *args, **kwargs: pytest.fail(
                "Unpatched PyTorch must fail before loading"
            ),
        )
        with pytest.raises(ArchiveError, match="requires PyTorch 2.6"):
            import_torch_checkpoint(source, output)
    with pytest.raises(ArchiveError, match="ZIP-format"):
        import_torch_checkpoint(source, output)
    assert not output.exists()


def test_checkpoint_import_rejects_source_storage_over_budget_before_loading(
    tmp_path, monkeypatch
):
    source, output = tmp_path / "training.pt", tmp_path / "native.tza"
    torch.save({"value": torch.arange(100, dtype=torch.int64)}, source)
    monkeypatch.setattr(
        torch,
        "load",
        lambda *args, **kwargs: pytest.fail(
            "Storage budget must be checked first"
        ),
    )
    with pytest.raises(ArchiveError, match="exceeds the storage or metadata"):
        import_torch_checkpoint(source, output, max_storage_bytes=799)
    assert not output.exists()


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        (
            [["tensor", 0, [4], [8], 0, False, False]],
            "view exceeds its storage",
        ),
        ([["list", [0]]], "forward checkpoint object reference"),
        ([["value", 0]], "unreachable objects or tensor storages"),
        ([["tensor", 0, [2], [1], 0, True, True]], "tensor flags"),
    ],
)
def test_invalid_native_graph_fails_before_materialization(
    tmp_path, monkeypatch, nodes, message
):
    path = tmp_path / "invalid.tza"
    state = OrderedDict(
        {"storage/0": torch.tensor([1, 2, 3], dtype=torch.int32)}
    )
    state._metadata = {
        _MARKER: {"version": 1, "root": len(nodes) - 1, "nodes": nodes}
    }
    save_state_dict(state, path)
    monkeypatch.setattr(
        ArchiveReader,
        "read",
        lambda *args, **kwargs: pytest.fail(
            "Validate data-only graph before storage allocation"
        ),
    )
    with pytest.raises(ArchiveError, match=message):
        load_torch_checkpoint(path)


def test_native_write_rejects_cycles_mixed_dtype_aliases_and_unsupported_tensors(
    tmp_path,
):
    path = tmp_path / "untouched.tza"
    path.write_bytes(b"prior data")
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ArchiveError, match="Cyclic"):
        save_torch_checkpoint(cyclic, path)
    x = torch.ones(4, dtype=torch.int64)
    with pytest.raises(ArchiveError, match="same dtype"):
        save_torch_checkpoint([x, x.view(torch.uint8)], path)
    with pytest.raises(ArchiveError, match="dense CPU"):
        save_torch_checkpoint(torch.empty(1, device="meta"), path)
    assert path.read_bytes() == b"prior data"


def test_legacy_like_flat_archive_is_not_a_structured_checkpoint(tmp_path):
    path = tmp_path / "plain.tza"
    save_state_dict({"weight": torch.ones(3)}, path)
    with pytest.raises(ArchiveError):
        load_torch_checkpoint(path)


def test_corrupt_storage_keeps_existing_pytorch_export(tmp_path):
    native, output = tmp_path / "training.tza", tmp_path / "existing.pt"
    save_torch_checkpoint([torch.ones(3)], native)
    with ArchiveReader(native) as archive:
        offset = archive.info("storage/0").offset
    with native.open("r+b") as file:
        file.seek(offset)
        file.write(b"\xff")
    output.write_bytes(b"keep this export")
    with pytest.raises(IntegrityError, match="SHA-256"):
        export_torch_checkpoint(native, output)
    assert output.read_bytes() == b"keep this export"


def test_cli_structured_checkpoint_and_explicit_encrypted_export(
    tmp_path, capsys
):
    pytest.importorskip("torcharchive._aead")
    source, archive, output, key = (
        tmp_path / name for name in ("source.pt", "model.tze", "out.pt", "key")
    )
    key.write_bytes(bytes(range(32)))
    tensor = torch.arange(7)
    torch.save({"roundtrip": [tensor, tensor]}, source)
    main(
        [
            "import-torch-checkpoint",
            str(source),
            str(archive),
            "--key-file",
            str(key),
        ]
    )
    with pytest.raises(SystemExit) as error:
        main(
            [
                "export-torch-checkpoint",
                str(archive),
                str(output),
                "--key-file",
                str(key),
            ]
        )
    assert (
        error.value.code == 1
        and "explicit plaintext output" in capsys.readouterr().err
    )
    assert not output.exists()
    main(
        [
            "export-torch-checkpoint",
            str(archive),
            str(output),
            "--key-file",
            str(key),
            "--plaintext-output",
        ]
    )
    (first, repeated) = torch.load(output, weights_only=True)["roundtrip"]
    assert first is repeated
    torch.testing.assert_close(first, tensor)
