import errno
import json
import os
import struct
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
from torcharchive.safetensors_io import export_safetensors, import_safetensors

_U64 = struct.Struct("<Q")
_KEY = bytes(range(32))


def _record(dtype="U8", shape=(1,), offsets=(0, 1)):
    return {"dtype": dtype, "shape": shape, "data_offsets": offsets}


def _wire(header, data=b""):
    if not isinstance(header, bytes):
        header = json.dumps(header, separators=(",", ":")).encode("ascii")
    return _U64.pack(len(header)) + header + data


def _header(path):
    with path.open("rb") as file:
        (length,) = _U64.unpack(file.read(_U64.size))
        return json.loads(file.read(length)), length


def _bits(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _check_native(path, expected, key=None):
    with ArchiveReader(path, encryption_key=key) as archive:
        assert list(archive) == list(expected)
        for name, tensor in expected.items():
            info = archive.info(name)
            assert info.dtype == str(tensor.dtype).removeprefix("torch.")
            assert info.shape == tensor.shape
            assert b"".join(archive.iter_bytes(name, chunk_bytes=3)) == _bits(
                tensor
            )


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "source.safetensors"
    src.write_bytes(
        _wire(
            {"weight": _record("F32", (2,), (0, 8))},
            struct.pack("<ff", 1.5, 2.25),
        )
    )
    return src


def test_reads_offset_order_and_can_select_deterministic_output(tmp_path):
    source, indexed, destination = (
        tmp_path / "source.safetensors",
        tmp_path / "indexed.tza",
        tmp_path / "destination.safetensors",
    )
    source.write_bytes(
        _wire(
            {
                "z": _record("I8", (3,), (4, 7)),
                "middle.empty": _record("I16", (1 << 32, 0), (4, 4)),
                "a": _record("F32", (), (0, 4)),
                "__metadata__": {"note": "值", "training_steps": "123"},
            },
            struct.pack("<fbbb", 1.25, 3, -4, 5),
        )
    )
    assert (
        import_safetensors(source, indexed, compression="zlib", chunk_bytes=2)
        == indexed
    )
    tensors = {
        "a": torch.tensor(1.25),
        "middle.empty": torch.empty((1 << 32, 0), dtype=torch.int16),
        "z": torch.tensor([3, -4, 5], dtype=torch.int8),
    }
    _check_native(indexed, tensors)
    assert (
        export_safetensors(indexed, destination, names=["z", "a"])
        == destination
    )
    header, width = _header(destination)
    assert width % 8 == 0
    assert list(header) == ["__metadata__", "z", "a"]
    assert header["__metadata__"] == {"note": "值", "training_steps": "123"}
    assert header["z"]["data_offsets"] == [0, 3]
    assert header["a"]["data_offsets"] == [3, 7]
    assert destination.read_bytes()[8 + width :] == _bits(tensors["z"]) + _bits(
        tensors["a"]
    )
    import_safetensors(source, indexed, names="z")
    _check_native(indexed, {"z": tensors["z"]})


def test_roundtrip_with_official_safetensors_reader_and_writer(
    tmp_path, monkeypatch
):
    safe = pytest.importorskip("safetensors")
    safe_torch = pytest.importorskip("safetensors.torch")
    source, indexed, destination = [
        tmp_path / name for name in ("official", "modern", "export")
    ]
    tensors = {
        "字": torch.empty((2, 0, 3), dtype=torch.int16),
        "float": torch.tensor([0x7FC01234, -(1 << 31)], dtype=torch.int32).view(
            torch.float32
        ),
        "bf16": torch.tensor([0x7FC1, -32768, 0x3F80], dtype=torch.int16).view(
            torch.bfloat16
        ),
        "scalar": torch.tensor(2 + 5j, dtype=torch.complex64),
        "bool": torch.tensor([True, False, True]),
        "long": (torch.arange((1 << 20) + 123, dtype=torch.int32) % 67).to(
            torch.uint8
        ),
    }
    metadata = {"note": "值", "revision": "03", "embedded-nul": "a\0b"}
    safe_torch.save_file(tensors, source, metadata=metadata)

    def forbid_materializing(*args, **kwargs):
        raise AssertionError("the converter must stream tensor payloads")

    with monkeypatch.context() as patch:
        patch.setattr(ArchiveReader, "read", forbid_materializing)
        patch.setattr(ArchiveWriter, "add", forbid_materializing)
        import_safetensors(source, indexed, compression="zlib")
        export_safetensors(indexed, destination, names=reversed(list(tensors)))

    _check_native(indexed, {name: tensors[name] for name in sorted(tensors)})
    with safe.safe_open(destination, framework="pt", device="cpu") as reader:
        assert reader.metadata() == metadata
        assert set(reader.keys()) == set(tensors)
        for name, expected in tensors.items():
            actual = reader.get_tensor(name)
            assert (actual.dtype, actual.shape) == (
                expected.dtype,
                expected.shape,
            )
            assert _bits(actual) == _bits(expected)


@pytest.mark.parametrize("metadata", [None, {}, {"note": "true"}])
def test_empty_safetensors_distinguishes_no_metadata_from_an_empty_map(
    tmp_path, metadata
):
    source, archive, destination = (
        tmp_path / key for key in ("source", "archive", "output")
    )
    items = {"__metadata__": metadata} if metadata is not None else {}
    source.write_bytes(_wire(items))
    import_safetensors(source, archive)
    with ArchiveReader(archive) as reader:
        assert not list(reader)
        assert (reader.state_metadata is None) == (metadata is None)
    export_safetensors(archive, destination)
    assert _header(destination)[0] == items


def test_metadata_override_and_native_module_policy(source, tmp_path):
    archive, destination = tmp_path / "archive", tmp_path / "output"
    state = OrderedDict(weight=torch.arange(2))
    state._metadata = {
        "": {"version": 2},
        "layer": {"version": 1},
        "__torcharchive_safetensors__": {"version": 1},
    }
    save_state_dict(state, archive)
    export_safetensors(archive, destination)
    assert "__metadata__" not in _header(destination)[0]
    export_safetensors(
        archive, destination, metadata={"app": "اختبار", "version": "01"}
    )
    assert _header(destination)[0]["__metadata__"] == {
        "app": "اختبار",
        "version": "01",
    }
    import_safetensors(destination, archive, names=[])
    export_safetensors(archive, destination, metadata={})
    assert _header(destination)[0] == {"__metadata__": {}}

    with ArchiveWriter(
        archive,
        state_metadata={
            "__torcharchive_safetensors__": {
                "format": "safetensors-string-map-v1"
            },
        },
    ) as writer:
        writer.add("weight", torch.arange(2))
    with pytest.raises(
        ArchiveError, match="Invalid indexed Safetensors metadata"
    ):
        export_safetensors(archive, destination)
    assert _header(destination)[0] == {"__metadata__": {}}


@pytest.mark.parametrize(
    ("binary", "message"),
    [
        (b"abc", "Truncated Safetensors prefix"),
        (_U64.pack(100_000_001), "header length exceeds"),
        (_U64.pack(40) + b"{}", "header or file size"),
        (_wire(b"[]"), "must start"),
        (_wire(b" {}"), "must start"),
        (_wire(b"{}\t"), "invalid trailing padding"),
        (_wire(b'{"bad":"\xff"}'), "Invalid Safetensors JSON"),
        (_wire(b'{"broken":'), "Invalid Safetensors JSON"),
        (_wire(b'{"a":1,"a":2}'), "Duplicate"),
        (_wire(b'{"__metadata__":{},"__metadata__":{}}'), "Duplicate"),
        (
            _wire(
                b'{"a":{"dtype":"U8","dtype":"I8","shape":[1],"data_offsets":[0,1]}}',
                b"x",
            ),
            "Duplicate",
        ),
        (_wire({"__metadata__": None}), "string-to-string"),
        (_wire({"__metadata__": {"note": 1}}), "string-to-string"),
        (_wire({"__metadata__": {"\ud800": "x"}}), "valid UTF-8"),
        (_wire({"__metadata__": {"note": "\ud800"}}), "valid UTF-8"),
        (_wire({"": _record()}, b"x"), "nonempty strings"),
        (_wire({"\u0000": _record()}, b"x"), "nonempty strings"),
        (_wire({"\ud800": _record()}, b"x"), "valid UTF-8"),
        (_wire({"x": []}), "Invalid Safetensors descriptor"),
        (
            _wire({"x": {**_record(), "alias": "y"}}, b"x"),
            "Invalid Safetensors descriptor",
        ),
        (_wire({"x": _record([])}), "Unsupported Safetensors dtype"),
        (_wire({"x": _record("C128")}), "Unsupported Safetensors dtype"),
        (_wire({"x": _record(shape=(False,))}), "nonnegative 64-bit"),
        (_wire({"x": _record(shape=(1.5,))}), "must be integers"),
        (
            _wire(
                b'{"x":{"dtype":"U8","shape":[Infinity],"data_offsets":[0,1]}}'
            ),
            "must be integers",
        ),
        (_wire({"x": _record(shape=(-1,))}), "nonnegative and bounded"),
        (_wire({"x": _record(shape=(10**22,))}), "nonnegative and bounded"),
        (_wire({"x": _record(shape=(1,) * 65)}), "at most 64"),
        (
            _wire({"x": _record(shape=(1 << 62, 8, 0), offsets=(0, 0))}),
            "element count limit",
        ),
        (
            _wire({"x": _record(shape=(1 << 61,), offsets=(0, 1 << 61))}),
            "bit count limit",
        ),
        (_wire({"x": _record(offsets=(False, 1))}, b"x"), "offsets disagree"),
        (_wire({"x": _record(offsets=(0, 1 << 63))}), "offsets disagree"),
        (
            _wire({"x": _record("I16", (2,), (0, 3))}, b"123"),
            "offsets disagree",
        ),
        (_wire({"x": _record(offsets=(1, 2))}, b"12"), "gap or overlap"),
        (
            _wire(
                {
                    "a": _record(shape=(3,), offsets=(0, 3)),
                    "b": _record(offsets=(2, 3)),
                },
                b"123",
            ),
            "gap or overlap",
        ),
        (
            _wire(
                {
                    "a": _record(shape=(3,), offsets=(0, 3)),
                    "b": _record(shape=(0,), offsets=(1, 1)),
                },
                b"123",
            ),
            "gap or overlap",
        ),
        (_wire({"x": _record()}, b"xy"), "cover the payload"),
        (_wire({"x": _record()}), "cover the payload"),
        (_wire({}, b"x"), "cover the payload"),
    ],
)
def test_malformed_safetensors_is_rejected_before_replacement(
    tmp_path, binary, message
):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(binary)
    destination.write_bytes(b"previous")
    with pytest.raises(ArchiveError, match=message):
        import_safetensors(source, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


@pytest.mark.parametrize("direction", ["import", "export"])
def test_selection_rejects_duplicates_and_unknown_names(
    source, tmp_path, direction
):
    indexed, output = tmp_path / "indexed", tmp_path / "output"
    output.write_bytes(b"previous")
    if direction == "import":
        convert = import_safetensors
    else:
        import_safetensors(source, indexed)
        source, convert = indexed, export_safetensors
    with pytest.raises(ArchiveError, match="selected more than once"):
        convert(source, output, names=("weight", "weight"))
    with pytest.raises(KeyError, match="missing"):
        convert(source, output, names=("missing",))
    with pytest.raises(ArchiveError, match="reserves the name"):
        convert(source, output, names=("__metadata__",))
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("direction", ["import", "export"])
def test_cannot_overwrite_input_or_hard_link(source, tmp_path, direction):
    if direction == "import":
        convert = import_safetensors
    else:
        indexed = tmp_path / "indexed"
        import_safetensors(source, indexed)
        source, convert = indexed, export_safetensors
    alias = tmp_path / "alias"
    os.link(source, alias)
    prior = source.read_bytes()
    for destination in (source, alias):
        with pytest.raises(ValueError, match="separate files"):
            convert(source, destination)
    assert source.read_bytes() == alias.read_bytes() == prior


@pytest.mark.parametrize("mode", ["mutate", "truncate", "replace", "remove"])
def test_import_detects_input_change_and_preserves_destination(
    source, tmp_path, monkeypatch, mode
):
    from torcharchive import safetensors_io as module

    destination = tmp_path / "destination"
    destination.write_bytes(b"previous")
    raw_chunks = module._range_chunks
    initial = source.stat()

    def change_during_stream(file, start, length, chunk_bytes):
        chunks = raw_chunks(file, start, length, chunk_bytes)
        yield next(chunks)
        if mode == "truncate":
            with source.open("r+b") as edited:
                edited.truncate(start + chunk_bytes)
        elif mode == "mutate":
            with source.open("r+b") as edited:
                edited.seek(start)
                edited.write(b"\x01")
            os.utime(source, ns=(initial.st_atime_ns, initial.st_mtime_ns))
        elif mode == "replace":
            replacement = source.with_name("replacement")
            replacement.write_bytes(source.read_bytes())
            replacement.replace(source)
        else:
            source.unlink()
        yield from chunks

    monkeypatch.setattr(module, "_range_chunks", change_during_stream)
    with pytest.raises(
        ArchiveError, match="during conversion|Truncated Safetensors payload"
    ):
        import_safetensors(source, destination, chunk_bytes=3)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_export_rejects_source_corruption_and_late_input_changes(
    source, tmp_path, monkeypatch
):
    indexed, destination = tmp_path / "indexed", tmp_path / "output"
    destination.write_bytes(b"previous")
    import_safetensors(source, indexed)
    with ArchiveReader(indexed) as archive:
        start = archive.info("weight").offset
    with indexed.open("r+b") as file:
        file.seek(start)
        file.write(b"\x01")
    with pytest.raises(IntegrityError, match="SHA-256"):
        export_safetensors(indexed, destination)
    assert destination.read_bytes() == b"previous"

    import_safetensors(source, indexed)
    iter_bytes = ArchiveReader.iter_bytes

    def mutate_after_verification(self, *args, **kwargs):
        yield from iter_bytes(self, *args, **kwargs)
        with indexed.open("r+b") as file:
            file.seek(start)
            file.write(b"\x01")

    monkeypatch.setattr(ArchiveReader, "iter_bytes", mutate_after_verification)
    with pytest.raises(IntegrityError, match="changed during conversion"):
        export_safetensors(indexed, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_native_key_must_be_explicitly_declassified(source, tmp_path):
    pytest.importorskip("torcharchive._aead")
    indexed, output = tmp_path / "indexed", tmp_path / "output"
    import_safetensors(source, indexed, encryption_key=_KEY)
    _check_native(indexed, {"weight": torch.tensor([1.5, 2.25])}, key=_KEY)
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="requires plaintext_output"):
        export_safetensors(indexed, output, source_encryption_key=_KEY)
    with pytest.raises(ValueError, match="must be a boolean"):
        export_safetensors(
            indexed,
            output,
            source_encryption_key=_KEY,
            plaintext_output="false",
        )
    with pytest.raises(IntegrityError, match="authentication failed"):
        export_safetensors(
            indexed,
            output,
            source_encryption_key=bytes(reversed(_KEY)),
            plaintext_output=True,
        )
    assert output.read_bytes() == b"previous"
    export_safetensors(
        indexed, output, source_encryption_key=_KEY, plaintext_output=True
    )
    assert _header(output)[0] == {"weight": _record("F32", [2], [0, 8])}
    assert indexed.read_bytes().startswith(b"TZE1")


def test_export_rejects_unrepresentable_dtype_and_output_header(
    source, tmp_path, monkeypatch
):
    from torcharchive import safetensors_io as module

    indexed, output = tmp_path / "indexed", tmp_path / "output"
    output.write_bytes(b"previous")
    save_state_dict(
        {"z": torch.tensor([1 + 2j], dtype=torch.complex128)}, indexed
    )
    with pytest.raises(ArchiveError, match="no supported Safetensors dtype"):
        export_safetensors(indexed, output)
    assert output.read_bytes() == b"previous"
    import_safetensors(source, indexed)
    with monkeypatch.context() as patch:
        patch.setattr(module, "_MAX_HEADER_BYTES", 30)
        with pytest.raises(ArchiveError, match="output header exceeds"):
            export_safetensors(indexed, output)
    monkeypatch.setattr(module, "MAX_OFFSET", 8)
    with pytest.raises(ArchiveError, match="signed file length limit"):
        export_safetensors(indexed, output)
    assert output.read_bytes() == b"previous"


def test_export_requires_explicit_selection_for_symbolic_legacy_state(
    tmp_path,
):
    indexed, output = tmp_path / "indexed", tmp_path / "output"
    metadata = {
        "__torcharchive_legacy__": {
            "wire_version": 5,
            "metadata_only": [
                {
                    "name": "symbolic",
                    "dtype": "float32",
                    "shape": [2],
                    "nbytes": 8,
                    "legacy_sha256": "f" * 64,
                }
            ],
        }
    }
    with ArchiveWriter(indexed, state_metadata=metadata) as writer:
        writer.add("weight", torch.tensor([1, 2]))
    output.write_bytes(b"previous")
    with pytest.raises(
        ArchiveError, match="cannot export metadata-only tensors"
    ):
        export_safetensors(indexed, output)
    assert output.read_bytes() == b"previous"
    export_safetensors(indexed, output, names="weight")
    assert set(_header(output)[0]) == {"weight"}


@pytest.mark.parametrize("direction", ["import", "export"])
def test_nonregular_input_and_oversized_chunk_rejected(
    source, tmp_path, direction
):
    indexed, output = tmp_path / "indexed", tmp_path / "output"
    if direction == "import":
        convert = import_safetensors
    else:
        import_safetensors(source, indexed)
        source, convert = indexed, export_safetensors
    with pytest.raises(ValueError, match="at most"):
        convert(source, output, chunk_bytes=(1 << 20) + 1)
    with pytest.raises(ArchiveError, match="regular input"):
        convert(tmp_path, output)
    assert not output.exists()


@pytest.mark.parametrize("direction", ["import", "export"])
def test_failed_publish_removes_stage_and_preserves_destination(
    source, tmp_path, monkeypatch, direction
):
    indexed, output = tmp_path / "indexed", tmp_path / "output"
    if direction == "import":
        convert = import_safetensors
    else:
        import_safetensors(source, indexed)
        source, convert = indexed, export_safetensors
    output.write_bytes(b"previous")

    def fail_rename(staged, target):
        assert staged.parent == target.parent == output.parent
        assert target == output
        raise PermissionError(errno.EACCES, "publish converted archive", target)

    monkeypatch.setattr(os, "replace", fail_rename)
    with pytest.raises(PermissionError, match="publish converted archive"):
        convert(source, output)
    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))
