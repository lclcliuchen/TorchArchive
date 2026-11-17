import errno
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import pytest
import torch

from torcharchive import ArchiveError, ArchiveReader, IntegrityError
from torcharchive.archive import save_state_dict
from torcharchive.safetensors_index import (
    export_safetensors_index,
    import_safetensors_index,
)

_KEY = bytes(range(32))


def _manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _bits(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _wire(path, name, shape, dtype, data, metadata=None):
    fields = {
        name: {"shape": shape, "dtype": dtype, "data_offsets": [0, len(data)]}
    }
    if metadata is not None:
        fields["__metadata__"] = metadata
    header = json.dumps(fields).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def _check_native(path, expected, key=None):
    with ArchiveReader(path, encryption_key=key) as reader:
        assert list(reader) == list(expected)
        for name, value in expected.items():
            info = reader.info(name)
            assert (info.dtype, info.shape) == (
                str(value.dtype).removeprefix("torch."),
                value.shape,
            )
            assert b"".join(reader.iter_bytes(name, chunk_bytes=3)) == _bits(
                value
            )


@pytest.fixture
def checkpoint(tmp_path):
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    index = folder / "model.safetensors.index.json"
    first, second = folder / "first.safetensors", folder / "second.safetensors"
    metadata = {"format": "pt", "note": "字"}
    state = {
        "matrix": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "vector": torch.tensor(
            [0x7FC1, -32768, 0x3F80], dtype=torch.int16
        ).view(torch.bfloat16),
    }
    _wire(first, "matrix", [2, 2], "F32", _bits(state["matrix"]), metadata)
    _wire(second, "vector", [3], "BF16", _bits(state["vector"]), metadata)
    _write_json(
        index,
        {
            "metadata": {
                "total_size": 22,
                "total_parameters": 7,
                "index-note": "index",
            },
            "weight_map": {"matrix": first.name, "vector": second.name},
        },
    )
    return index, state


def test_import_selection_order_and_metadata(checkpoint, tmp_path):
    index, state = checkpoint
    destination = tmp_path / "native.tza"
    names = ("vector", "matrix")
    assert (
        import_safetensors_index(
            index,
            destination,
            names=iter(names),
            compression="zlib",
            chunk_bytes=2,
        )
        == destination
    )
    _check_native(destination, {name: state[name] for name in names})
    with ArchiveReader(destination) as reader:
        assert reader.state_metadata["__torcharchive_safetensors__"][
            "strings"
        ] == {
            "format": "pt",
            "note": "字",
            "index-note": "index",
        }
    import_safetensors_index(index, destination, names="vector")
    _check_native(destination, {"vector": state["vector"]})


def test_export_reuses_deterministic_group_and_official_reader(
    checkpoint, tmp_path
):
    safe = pytest.importorskip("safetensors")
    original, state = checkpoint
    native = import_safetensors_index(original, tmp_path / "native")
    target = tmp_path / "model.safetensors.index.json"
    assert (
        export_safetensors_index(native, target, max_shard_bytes=16) == target
    )
    before = target.read_bytes()
    index = _manifest(target)
    assert index["metadata"] == {"total_size": 22}
    paths = {
        name: target.parent / shard
        for name, shard in index["weight_map"].items()
    }
    assert len(set(paths.values())) == 2
    assert len({path.parent for path in paths.values()}) == 1
    for name, path in paths.items():
        with safe.safe_open(path, framework="pt", device="cpu") as file:
            assert list(file.keys()) == [name]
            assert file.metadata() == {
                "format": "pt",
                "note": "字",
                "index-note": "index",
            }
            assert _bits(file.get_tensor(name)) == _bits(state[name])
    snapshots = {path: path.stat().st_ino for path in paths.values()}
    export_safetensors_index(native, target, max_shard_bytes=16)
    assert target.read_bytes() == before
    assert {path: path.stat().st_ino for path in paths.values()} == snapshots
    assert len(list(tmp_path.glob("model-shards-*"))) == 1
    output = tmp_path / "roundtrip"
    import_safetensors_index(target, output)
    _check_native(output, state)


def test_local_index_import_verifies_a_pinned_selection_without_replacing_on_failure(
    checkpoint, tmp_path
):
    index, values = checkpoint
    path = tmp_path / "restored.tza"
    names = ("vector", "matrix")
    anchor = hashlib.sha256(index.read_bytes()).hexdigest()
    digests = {
        name: hashlib.sha256(_bits(value)).hexdigest()
        for name, value in values.items()
    }
    import_safetensors_index(
        index,
        path,
        names=names,
        expected_index_sha256=anchor,
        tensor_sha256=digests,
    )
    _check_native(path, {name: values[name] for name in names})
    incumbent = path.read_bytes()
    source = index.with_name("first.safetensors")
    wire = bytearray(source.read_bytes())
    wire[-1] ^= 1
    source.write_bytes(wire)

    with pytest.raises(IntegrityError, match="Tensor 'matrix' SHA-256"):
        import_safetensors_index(
            index,
            path,
            names=names,
            expected_index_sha256=anchor,
            tensor_sha256=digests,
        )
    assert path.read_bytes() == incumbent
    with pytest.raises(IntegrityError, match="missing for 'vector'"):
        import_safetensors_index(
            index, path, names=["vector"], tensor_sha256={}
        )
    assert path.read_bytes() == incumbent
    import_safetensors_index(
        index,
        path,
        names=["vector"],
        expected_index_sha256=anchor,
        tensor_sha256=digests,
    )
    _check_native(path, {"vector": values["vector"]})


def test_index_import_cli_rejects_wrong_payload_sha256_and_accepts_exact_pin(
    checkpoint,
    tmp_path,
):
    from torcharchive.cli import main

    index, values = checkpoint
    destination = tmp_path / "native.tza"
    destination.write_bytes(b"previous checkpoint")
    command = [
        "import-safetensors-index",
        str(index),
        str(destination),
        "vector",
        "--tensor-sha256",
        "vector",
    ]
    with pytest.raises(SystemExit, match="1"):
        main([*command, "0" * 64])
    assert destination.read_bytes() == b"previous checkpoint"
    main([*command, hashlib.sha256(_bits(values["vector"])).hexdigest()])
    _check_native(destination, {"vector": values["vector"]})


def test_selected_only_import_accepts_a_partial_local_hf_checkpoint(
    checkpoint, tmp_path, monkeypatch
):
    from torcharchive import safetensors_index as module
    from torcharchive.cli import main

    index, values = checkpoint
    destination = tmp_path / "selected.tza"
    unused = index.with_name("second.safetensors")
    unused.unlink()
    with pytest.raises(FileNotFoundError):
        import_safetensors_index(index, destination, names=["matrix"])
    assert not destination.exists()
    calls = []
    original = module._CheckpointDirectory.open

    def observe(directory, member):
        calls.append(member)
        return original(directory, member)

    monkeypatch.setattr(module._CheckpointDirectory, "open", observe)
    import_safetensors_index(
        index,
        destination,
        names=["matrix"],
        expected_index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        tensor_sha256={
            "matrix": hashlib.sha256(_bits(values["matrix"])).hexdigest()
        },
        selected_shards_only=True,
    )
    assert set(calls) == {(index.name,), ("first.safetensors",)}
    _check_native(destination, {"matrix": values["matrix"]})
    cli_output = tmp_path / "cli.tza"
    calls.clear()
    main(
        [
            "import-safetensors-index",
            str(index),
            str(cli_output),
            "matrix",
            "--selected-shards-only",
            "--tensor-sha256",
            "matrix",
            hashlib.sha256(_bits(values["matrix"])).hexdigest(),
        ]
    )
    assert cli_output.read_bytes() == destination.read_bytes()
    assert set(calls) == {(index.name,), ("first.safetensors",)}
    with pytest.raises(ValueError, match="replace a shard"):
        import_safetensors_index(
            index, unused, names=["matrix"], selected_shards_only=True
        )
    assert not unused.exists()


def test_selected_only_import_checks_payload_size_lower_bound(
    checkpoint, tmp_path
):
    index, values = checkpoint
    target = tmp_path / "native.tza"
    target.write_bytes(b"previous archive")
    metadata = _manifest(index)
    metadata["metadata"]["total_size"] = values["matrix"].nbytes - 1
    _write_json(index, metadata)
    with pytest.raises(ArchiveError, match="total_size"):
        import_safetensors_index(
            index, target, names=["matrix"], selected_shards_only=True
        )
    assert target.read_bytes() == b"previous archive"


def test_encrypted_input_output_and_zero_tensor(tmp_path):
    pytest.importorskip("torcharchive._aead")
    source, index = (
        tmp_path / "source.tze",
        tmp_path / "model.safetensors.index.json",
    )
    state = {
        "x": torch.tensor([1, 2, 3], dtype=torch.int32),
        "wide.empty": torch.empty((1 << 32, 0), dtype=torch.int8),
        "scalar": torch.tensor(2 + 7j, dtype=torch.complex64),
    }
    save_state_dict(state, source, encryption_key=_KEY)
    with pytest.raises(ValueError, match="plaintext_output"):
        export_safetensors_index(
            source, index, max_shard_bytes=12, source_encryption_key=_KEY
        )
    assert not index.exists()
    export_safetensors_index(
        source,
        index,
        max_shard_bytes=12,
        names=reversed(list(state)),
        source_encryption_key=_KEY,
        plaintext_output=True,
    )
    assert set(_manifest(index)["weight_map"]) == set(state)
    destination = tmp_path / "reimported"
    import_safetensors_index(
        index, destination, encryption_key=_KEY, chunk_bytes=3
    )
    assert destination.read_bytes().startswith(b"TZE1")
    _check_native(
        destination, {name: state[name] for name in sorted(state)}, key=_KEY
    )


@pytest.mark.parametrize(
    "bad_path",
    [
        "/outside.safetensors",
        "../outside.safetensors",
        "folder/../outside.safetensors",
        "folder/.. /outside.safetensors",
        "folder//outside.safetensors",
        "folder\\outside.safetensors",
        "C:relative.safetensors",
        "https://example.test/x.safetensors",
        "broken\x00.safetensors",
        "weights.bin",
        "weights.SAFETENSORS",
        ".safetensors",
        3,
    ],
)
def test_unsafe_shard_paths_are_rejected(checkpoint, tmp_path, bad_path):
    index, _ = checkpoint
    data = _manifest(index)
    data["weight_map"]["matrix"] = bad_path
    _write_json(index, data)
    output = tmp_path / "output"
    output.write_bytes(b"previous")
    with pytest.raises(ArchiveError, match="shard path"):
        import_safetensors_index(index, output)
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("kind", ["file", "directory", "index"])
def test_symlinked_checkpoints_are_rejected(checkpoint, tmp_path, kind):
    index, _ = checkpoint
    data = _manifest(index)
    first = index.parent / "first.safetensors"
    external = tmp_path / "external"
    external.mkdir()
    if kind == "file":
        relocated = external / first.name
        first.rename(relocated)
        first.symlink_to(relocated)
    elif kind == "directory":
        first.rename(external / first.name)
        (index.parent / "link").symlink_to(external, target_is_directory=True)
        data["weight_map"]["matrix"] = f"link/{first.name}"
        _write_json(index, data)
    else:
        target = external / "index.json"
        index.rename(target)
        index.symlink_to(target)
    output = tmp_path / "output"
    with pytest.raises(ArchiveError, match="symbolic links|regular files"):
        import_safetensors_index(index, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            b'{"weight_map":{"a":"one.safetensors","a":"two.safetensors"}}',
            "Duplicate",
        ),
        (b'{"weight_map":{},"weight_map":{}}', "Duplicate"),
        (b'{"weight_map":[]}', "requires a weight_map"),
        (b'{"weight_map":{},"metadata":[]}', "metadata must be an object"),
        (
            b'{"weight_map":{},"metadata":{"total_size":null}}',
            "Invalid total_size",
        ),
        (
            b'{"weight_map":{},"metadata":{"total_size":true}}',
            "Invalid total_size",
        ),
        (
            b'{"weight_map":{},"metadata":{"total_parameters":"1"}}',
            "Invalid total_parameters",
        ),
        (b'{"weight_map":{},"metadata":{"extra":[]}}', "string-to-string"),
        (b'{"weight_map":', "Invalid Safetensors index JSON"),
        (b"\xff{}", "Invalid Safetensors index JSON"),
        (b"", "size bounds"),
    ],
)
def test_malformed_indexes_preserve_destination(
    checkpoint, tmp_path, raw, message
):
    index, _ = checkpoint
    index.write_bytes(raw)
    output = tmp_path / "output"
    output.write_bytes(b"prior")
    with pytest.raises(ArchiveError, match=message):
        import_safetensors_index(index, output)
    assert output.read_bytes() == b"prior"


@pytest.mark.parametrize(
    ("failure", "match"),
    [
        ("file-metadata", "metadata differs"),
        ("index-metadata", "metadata disagree"),
        ("size", "total_size disagrees"),
        ("wrong-name", "weight_map disagrees"),
        ("alias", "aliases a shard"),
    ],
)
def test_import_cross_checks_all_shard_descriptors(
    checkpoint, tmp_path, failure, match
):
    index, state = checkpoint
    manifest = _manifest(index)
    first, second = (
        index.parent / "first.safetensors",
        index.parent / "second.safetensors",
    )
    if failure == "file-metadata":
        _wire(
            second,
            "vector",
            [3],
            "BF16",
            _bits(state["vector"]),
            {"note": "changed"},
        )
    elif failure == "index-metadata":
        manifest["metadata"]["note"] = "conflict"
    elif failure == "wrong-name":
        _wire(
            second,
            "other",
            [3],
            "BF16",
            _bits(state["vector"]),
            {"note": "字"},
        )
    elif failure == "alias":
        second.unlink()
        os.link(first, second)
    else:
        manifest["metadata"]["total_size"] += 1
    _write_json(index, manifest)
    output = tmp_path / "output"
    output.write_bytes(b"previous")
    with pytest.raises(ArchiveError, match=match):
        import_safetensors_index(index, output, names="matrix")
    assert output.read_bytes() == b"previous"


def test_import_rejects_last_shard_truncation_during_copy(
    checkpoint, tmp_path, monkeypatch
):
    from torcharchive import safetensors_index as module

    index, state = checkpoint
    later = index.parent / "second.safetensors"
    destination = tmp_path / "output"
    destination.write_bytes(b"previous")
    append = module._append_range
    prior = later.read_bytes()

    def truncate_after_first(writer, name, *args, **options):
        append(writer, name, *args, **options)
        if name == "matrix":
            later.write_bytes(prior[:-1])

    with monkeypatch.context() as patch:
        patch.setattr(module, "_append_range", truncate_after_first)
        with pytest.raises(IntegrityError, match="changed"):
            import_safetensors_index(index, destination, chunk_bytes=1)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))
    later.write_bytes(prior)
    import_safetensors_index(index, destination)
    _check_native(destination, state)


def test_import_detects_manifest_replacement_after_first_tensor(
    checkpoint, tmp_path, monkeypatch
):
    from torcharchive import safetensors_index as module

    index, _ = checkpoint
    destination = tmp_path / "output"
    destination.write_bytes(b"previous")
    append = module._append_range

    def replace_index(writer, name, *args, **options):
        append(writer, name, *args, **options)
        if name == "matrix":
            replacement = index.with_name("replacement")
            replacement.write_bytes(index.read_bytes())
            replacement.replace(index)

    monkeypatch.setattr(module, "_append_range", replace_index)
    with pytest.raises(IntegrityError, match="changed"):
        import_safetensors_index(index, destination)
    assert destination.read_bytes() == b"previous"


def test_output_alias_does_not_destroy_a_shard_or_index(checkpoint, tmp_path):
    index, _ = checkpoint
    first = index.parent / "first.safetensors"
    alias = tmp_path / "alias"
    os.link(first, alias)
    originals = {path: path.read_bytes() for path in (index, first, alias)}
    for destination in (index, first, alias):
        with pytest.raises(ValueError, match="separate files"):
            import_safetensors_index(index, destination)
    assert {path: path.read_bytes() for path in originals} == originals


def test_export_failed_final_rename_preserves_prior_generation(
    checkpoint, tmp_path, monkeypatch
):
    index, state = checkpoint
    source = import_safetensors_index(index, tmp_path / "native")
    final = tmp_path / "model.safetensors.index.json"
    export_safetensors_index(source, final, max_shard_bytes=16)
    before = final.read_bytes()
    older = {
        p: (tmp_path / p).read_bytes()
        for p in _manifest(final)["weight_map"].values()
    }
    changed = tmp_path / "changed"
    save_state_dict({"matrix": state["matrix"] + 10}, changed)
    replace = os.replace

    def reject_publication(source, destination, **kwargs):
        if Path(destination).name == final.name:
            raise PermissionError(
                errno.EACCES, "replace Safetensors shard index", destination
            )
        return replace(source, destination, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", reject_publication)
        with pytest.raises(
            PermissionError, match="replace Safetensors shard index"
        ):
            export_safetensors_index(changed, final, max_shard_bytes=16)
    assert final.read_bytes() == before
    assert {(p): (tmp_path / p).read_bytes() for p in older} == older
    assert not list(tmp_path.glob(".torcharchive-*"))
    export_safetensors_index(changed, final, max_shard_bytes=16)
    assert set(_manifest(final)["weight_map"]) == {"matrix"}
    assert all((tmp_path / p).read_bytes() == data for p, data in older.items())


def test_staged_payload_readback_and_existing_generation_are_verified(
    checkpoint, tmp_path, monkeypatch
):
    from torcharchive import safetensors_index as module

    index, _ = checkpoint
    source = import_safetensors_index(index, tmp_path / "source")
    output = tmp_path / "model.safetensors.index.json"
    output.write_bytes(b"previous")
    write = module._write_checkpoint

    def corrupt(file, reader, names, header, chunk_bytes):
        write(file, reader, names, header, chunk_bytes)
        if "vector" in names:
            file.seek(8 + len(header))
            file.write(b"\x00")

    with monkeypatch.context() as patch:
        patch.setattr(module, "_write_checkpoint", corrupt)
        with pytest.raises(IntegrityError, match="SHA-256"):
            export_safetensors_index(source, output, max_shard_bytes=16)
    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob("model-shards-*"))
    export_safetensors_index(source, output, max_shard_bytes=16)
    previous = output.read_bytes()
    damaged = tmp_path / _manifest(output)["weight_map"]["vector"]
    damaged.write_bytes(damaged.read_bytes()[:-1])
    with pytest.raises(IntegrityError, match="generation shard .* has changed"):
        export_safetensors_index(source, output, max_shard_bytes=16)
    assert output.read_bytes() == previous
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_export_group_size_selection_and_staging_bounds(
    checkpoint, tmp_path, monkeypatch
):
    from torcharchive import safetensors_index as module

    index, _ = checkpoint
    source = import_safetensors_index(index, tmp_path / "source")
    output = tmp_path / "model.safetensors.index.json"
    with pytest.raises(ArchiveError, match="exceeds .* shard byte budget"):
        export_safetensors_index(source, output, max_shard_bytes=15)
    with pytest.raises(ArchiveError, match="at least|requires between"):
        export_safetensors_index(source, output, max_shard_bytes=16, names=[])
    with pytest.raises(ArchiveError, match="selected more than once"):
        export_safetensors_index(
            source, output, max_shard_bytes=16, names=["matrix", "matrix"]
        )
    with pytest.raises(KeyError, match="missing"):
        import_safetensors_index(index, output, names="missing")
    with monkeypatch.context() as patch:
        patch.setattr(module, "_MAX_SHARDS", 1)
        with pytest.raises(ArchiveError, match="too many shards"):
            import_safetensors_index(index, output)
        with pytest.raises(ArchiveError, match="requires between"):
            export_safetensors_index(source, output, max_shard_bytes=16)
    monkeypatch.setattr(module, "_MAX_TOTAL_HEADERS", 3)
    with pytest.raises(ArchiveError, match="Combined Safetensors headers"):
        import_safetensors_index(index, output)
    with pytest.raises(ArchiveError, match="Combined Safetensors headers"):
        export_safetensors_index(source, output, max_shard_bytes=16)
    assert not output.exists()


def test_fallback_path_open_without_directory_descriptors(
    checkpoint, tmp_path, monkeypatch
):
    index, state = checkpoint
    monkeypatch.setattr(os, "supports_dir_fd", set())
    native = import_safetensors_index(index, tmp_path / "native")
    target = tmp_path / "model.safetensors.index.json"
    export_safetensors_index(native, target, max_shard_bytes=16)
    result = import_safetensors_index(target, tmp_path / "result")
    _check_native(result, state)


def test_export_race_reuses_independently_published_group(
    checkpoint, tmp_path, monkeypatch
):
    index, state = checkpoint
    source = import_safetensors_index(index, tmp_path / "native")
    final = tmp_path / "model.safetensors.index.json"
    rename = os.rename
    raced = []

    def publish_competitor(stage, destination, **kwargs):
        if Path(destination).name.startswith("model-shards-") and not raced:
            shutil.copytree(stage, destination)
            raced.append(destination)
        return rename(stage, destination, **kwargs)

    monkeypatch.setattr(os, "rename", publish_competitor)
    export_safetensors_index(source, final, max_shard_bytes=16)
    assert len(raced) == 1
    result = import_safetensors_index(final, tmp_path / "result")
    _check_native(result, state)
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_rebound_destination_parent_never_receives_a_dangling_index(
    checkpoint, tmp_path, monkeypatch
):
    from torcharchive import safetensors_index as module

    index, _ = checkpoint
    source = import_safetensors_index(index, tmp_path / "native")
    original, other = tmp_path / "original", tmp_path / "other"
    original.mkdir()
    other.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(original, target_is_directory=True)
    target = alias / "model.safetensors.index.json"
    (original / target.name).write_bytes(b"original")
    (other / target.name).write_bytes(b"other")
    verify = module._verify_written_shard

    def rebind_after_write(*args):
        signature = verify(*args)
        alias.unlink()
        alias.symlink_to(other, target_is_directory=True)
        return signature

    monkeypatch.setattr(module, "_verify_written_shard", rebind_after_write)
    with pytest.raises(IntegrityError, match="index directory changed"):
        export_safetensors_index(source, target, max_shard_bytes=16)
    assert (original / target.name).read_bytes() == b"original"
    assert (other / target.name).read_bytes() == b"other"
    assert not list(original.glob(".torcharchive-*"))
    assert not list(other.glob("model-shards-*"))


def test_real_huggingface_sharder_and_loader(tmp_path):
    hub = pytest.importorskip("huggingface_hub")
    transformers = pytest.importorskip("transformers.utils.hub")
    official, exported = tmp_path / "official", tmp_path / "exported"
    official.mkdir()
    exported.mkdir()
    state = {
        "weight": torch.arange(12, dtype=torch.float32),
        "quantized": torch.tensor([1, 2, 3, 4, 5], dtype=torch.int16),
        "bf16": torch.tensor([0x7FC1, -32768], dtype=torch.int16).view(
            torch.bfloat16
        ),
    }
    hub.save_torch_state_dict(
        state, official, max_shard_size=48, metadata={"app": "tiny"}
    )
    native = import_safetensors_index(
        official / "model.safetensors.index.json", tmp_path / "native"
    )
    _check_native(native, {name: state[name] for name in sorted(state)})
    output = export_safetensors_index(
        native, exported / "model.safetensors.index.json", max_shard_bytes=48
    )
    paths, metadata = transformers.get_checkpoint_shard_files(
        str(exported), str(output), local_files_only=True
    )
    assert len(paths) == 2
    assert set(metadata["all_checkpoint_keys"]) == set(state)
    model = torch.nn.Module()
    for name, tensor in state.items():
        model.register_buffer(name, torch.empty_like(tensor))
    status = hub.load_torch_model(model, exported, strict=False, safe=True)
    assert not status.missing_keys and not status.unexpected_keys
    for name, expected in state.items():
        actual = getattr(model, name)
        assert (actual.dtype, actual.shape, _bits(actual)) == (
            expected.dtype,
            expected.shape,
            _bits(expected),
        )
