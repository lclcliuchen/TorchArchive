import errno
import os
import struct
from pathlib import Path

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
)
from torcharchive.archive import save_state_dict
from torcharchive.legacy import LegacyArchiveReader
from torcharchive.legacy_export import export_legacy_archive

_KEY = bytes(range(32))
_OTHER_KEY = bytes(reversed(range(32)))
_HEADER = struct.Struct("<5sI32sQ8sQQ")


def _require_nacl():
    if os.environ.get("TORCHARCHIVE_REQUIRE_LEGACY_ENCRYPTION") == "1":
        __import__("nacl.secret")
    else:
        pytest.importorskip("nacl.secret")


def _assert_state(reader, tensors):
    assert list(reader) == list(tensors)
    reader.verify()
    for name, value in tensors.items():
        actual = reader.read(name)
        assert actual.dtype == value.dtype
        assert actual.shape == value.shape
        assert torch.equal(actual, value)


@pytest.fixture
def archive(tmp_path):
    source = tmp_path / "indexed"
    save_state_dict({"a": torch.arange(6), "b": torch.ones(3)}, source)
    return source


def test_export_preserves_flat_wire_values_and_streams(tmp_path, monkeypatch):
    source = tmp_path / "indexed"
    destination = tmp_path / "checkpoint"
    tensors = {
        "model.weights": torch.arange(1800, dtype=torch.float32).reshape(
            18, 100
        ),
        "scalar": torch.tensor(1 + 2j, dtype=torch.complex64),
        "空": torch.empty((1 << 32, 0), dtype=torch.uint16),
        "opaque": torch.tensor([1.25, -2.5, 0], dtype=torch.bfloat16),
        "flag": torch.tensor(True),
    }
    save_state_dict(tensors, source, compression="zlib")

    def forbid_materialization(*args, **kwargs):
        raise AssertionError("export must not materialize an indexed tensor")

    monkeypatch.setattr(ArchiveReader, "read", forbid_materialization)
    export_legacy_archive(source, destination)
    with LegacyArchiveReader(destination) as reader:
        assert reader.format_version == 5
        _assert_state(reader, tensors)
    magic, version, flags, payload, reserved, count, index = (
        _HEADER.unpack_from(destination.read_bytes())
    )
    assert (magic, version, flags, reserved) == (
        b"|TZR|",
        5,
        (2).to_bytes(32, "little"),
        bytes(8),
    )
    assert 0 < index < 256 << 10
    assert count == len(tensors)
    assert payload == sum(item.nbytes for item in tensors.values())


def test_export_selection_and_explicit_flat_name(archive, tmp_path):
    destination = tmp_path / "checkpoint"
    export_legacy_archive(
        archive,
        destination,
        names="b",
        tensor_paths={"b": ["other.b"]},
    )
    with LegacyArchiveReader(destination) as reader:
        _assert_state(reader, {"other.b": torch.ones(3)})


def test_export_declares_structured_wire_paths(archive, tmp_path):
    destination = tmp_path / "checkpoint"
    export_legacy_archive(
        archive,
        destination,
        names=("b", "a"),
        tensor_paths={"a": ("层", 0, "weight"), "b": ("层", 1, "weight")},
    )
    data = destination.read_bytes()
    cursor = _HEADER.size
    for index in (1, 0):
        version, size = struct.unpack_from("<IH", data, cursor)
        assert version == 1
        cursor += 6
        assert data[cursor : cursor + size] == (
            b'\x1e["\\u5c42",' + str(index).encode() + b',"weight"]'
        )
        cursor += size
        assert data[cursor] == 2
        cursor += 1
        dtype_size = data[cursor]
        cursor += 1 + dtype_size
        cursor += 1 + data[cursor] * 4 + 24
    assert cursor == _HEADER.size + _HEADER.unpack_from(data)[-1]


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"names": []}, ArchiveError, "at least one tensor"),
        ({"names": ["a", "a"]}, ArchiveError, "Duplicate tensor"),
        ({"names": ["absent"]}, KeyError, "absent"),
        ({"names": [False]}, ArchiveError, "nonempty strings"),
        ({"tensor_paths": []}, ArchiveError, "must be a mapping"),
        (
            {"tensor_paths": {"missing": ["elsewhere"]}},
            ArchiveError,
            "unselected tensors",
        ),
        ({"tensor_paths": {"a": "invalid"}}, ArchiveError, "nonempty array"),
        ({"tensor_paths": {"a": []}}, ArchiveError, "nonempty array"),
        (
            {"tensor_paths": {"a": [True]}},
            ArchiveError,
            "nonnegative integers",
        ),
        ({"tensor_paths": {"a": [-1]}}, ArchiveError, "nonnegative integers"),
        ({"tensor_paths": {"a": ["\ud800"]}}, ArchiveError, "valid UTF-8"),
        ({"tensor_paths": {"a": ["\x1einvalid"]}}, ArchiveError, r"U\+001E"),
        ({"tensor_paths": {"a": ["水" * 22000]}}, ArchiveError, "65535"),
        ({"tensor_paths": {"a": ["b"]}}, ArchiveError, "paths conflict"),
        (
            {"tensor_paths": {"a": ["b", "value"]}},
            ArchiveError,
            "paths conflict",
        ),
        (
            {"tensor_paths": {"b": ["a", "value"]}},
            ArchiveError,
            "paths conflict",
        ),
        ({"tensor_paths": {"a": [0]}}, ArchiveError, "same key type"),
        (
            {"tensor_paths": {"a": ["x", 1]}},
            ArchiveError,
            "consecutive from zero",
        ),
        (
            {"plaintext_output": True, "encryption_key": _KEY},
            ValueError,
            "cannot also",
        ),
        ({"encryption_key": b"too short"}, ValueError, "32 raw bytes"),
    ],
)
def test_bad_export_arguments_preserve_destination(
    archive, tmp_path, kwargs, error, message
):
    destination = tmp_path / "checkpoint"
    destination.write_bytes(b"previous")
    with pytest.raises(error, match=message):
        export_legacy_archive(archive, destination, **kwargs)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_export_rejects_source_aliases(archive, tmp_path):
    alias = tmp_path / "hard-link"
    os.link(archive, alias)
    for destination in (archive, alias):
        with pytest.raises(ValueError, match="separate files"):
            export_legacy_archive(archive, destination)


def test_corrupt_source_cannot_replace_existing_export(archive, tmp_path):
    destination = tmp_path / "checkpoint"
    destination.write_bytes(b"previous")
    with ArchiveReader(archive) as reader:
        offset = reader.info("b").offset
    with archive.open("r+b") as file:
        file.seek(offset)
        file.write(b"\x01")
    with pytest.raises(IntegrityError, match="'b' SHA-256"):
        export_legacy_archive(archive, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_legacy_export_preflights_oversized_metadata(archive, tmp_path):
    destination = tmp_path / "checkpoint"
    destination.write_bytes(b"previous")
    source = archive
    tensor_paths = {}
    values = {}
    for index in range(20):
        name = str(index)
        tensor_paths[name] = (str(index) + "x" * 60000,)
        values[name] = torch.zeros(0)
    save_state_dict(values, source)
    with pytest.raises(ArchiveError, match="index exceeds"):
        export_legacy_archive(source, destination, tensor_paths=tensor_paths)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


def _symbolic_descriptor(**updates):
    return {
        "name": "symbolic",
        "dtype": "float32",
        "shape": [2, 3],
        "nbytes": 24,
        "legacy_sha256": "f" * 64,
        **updates,
    }


def test_export_only_preserves_symbolic_tensors_on_opt_in(tmp_path):
    source = tmp_path / "indexed"
    destination = tmp_path / "checkpoint"
    metadata = {
        "__torcharchive_legacy__": {
            "wire_version": 5,
            "metadata_only": [_symbolic_descriptor()],
        },
        "ordinary_module_metadata": {"version": 1},
    }
    with ArchiveWriter(source, state_metadata=metadata) as writer:
        writer.add("a", torch.arange(6))
    with pytest.raises(ArchiveError, match="requires preserve_metadata"):
        export_legacy_archive(source, destination)
    assert not destination.exists()
    export_legacy_archive(source, destination, names="a")
    with LegacyArchiveReader(destination) as reader:
        _assert_state(reader, {"a": torch.arange(6)})
    export_legacy_archive(source, destination, preserve_metadata=True)
    with LegacyArchiveReader(destination, preserve_metadata=True) as reader:
        assert list(reader) == ["a", "symbolic"]
        assert reader.info("symbolic").metadata_only
        assert reader.read("symbolic").is_meta
        assert reader.read("symbolic").shape == (2, 3)
        reader.verify()


@pytest.mark.parametrize(
    "section",
    [
        {"wire_version": "5", "metadata_only": []},
        {"wire_version": 5},
        {"wire_version": 5, "metadata_only": [{}]},
        {
            "wire_version": 5,
            "metadata_only": [_symbolic_descriptor(nbytes=False)],
        },
        {"wire_version": 5, "metadata_only": [_symbolic_descriptor(name="a")]},
        {
            "wire_version": 5,
            "metadata_only": [_symbolic_descriptor(shape=[0], nbytes=0)],
        },
        {
            "wire_version": 5,
            "metadata_only": [_symbolic_descriptor(legacy_sha256="x" * 64)],
        },
        {"wire_version": 5, "metadata_only": [_symbolic_descriptor()] * 2},
    ],
)
def test_export_rejects_malformed_reserved_metadata(tmp_path, section):
    source = tmp_path / "indexed"
    destination = tmp_path / "checkpoint"
    with ArchiveWriter(
        source, state_metadata={"__torcharchive_legacy__": section}
    ) as writer:
        writer.add("a", torch.ones(3))
    with pytest.raises(ArchiveError, match="Invalid legacy metadata-only"):
        export_legacy_archive(source, destination, preserve_metadata=True)
    assert not destination.exists()


def test_export_rejects_empty_opaque_dtype(tmp_path):
    source = tmp_path / "indexed"
    destination = tmp_path / "checkpoint"
    save_state_dict({"empty": torch.empty(0, dtype=torch.bfloat16)}, source)
    with pytest.raises(ArchiveError, match="empty opaque dtype"):
        export_legacy_archive(source, destination)
    assert not destination.exists()


def test_encrypted_export_authenticates_blocks_and_rotates_key(tmp_path):
    _require_nacl()
    source = tmp_path / "indexed"
    destination = tmp_path / "checkpoint"
    pattern = torch.tensor(
        list(b"tensor payload for streaming export"), dtype=torch.uint8
    )
    tensors = {
        "multi": pattern.repeat(62000),
        "scalar": torch.tensor(1.25),
        "empty": torch.empty(0, dtype=torch.uint8),
    }
    save_state_dict(tensors, source, compression="zlib", encryption_key=_KEY)
    export_legacy_archive(source, destination, source_encryption_key=_KEY)
    with LegacyArchiveReader(destination, encryption_key=_KEY) as reader:
        _assert_state(reader, tensors)
        assert reader._records["multi"].encryption.first_nonce + 2 == (
            reader._records["scalar"].encryption.first_nonce
        )
    original = destination.read_bytes()
    with pytest.raises(IntegrityError, match="authentication"):
        export_legacy_archive(
            source, destination, source_encryption_key=_OTHER_KEY
        )
    assert destination.read_bytes() == original

    export_legacy_archive(
        source,
        destination,
        source_encryption_key=_KEY,
        encryption_key=_OTHER_KEY,
    )
    assert bytes(pattern.tolist()) not in destination.read_bytes()
    with pytest.raises(IntegrityError, match="authentication"):
        with LegacyArchiveReader(destination, encryption_key=_KEY) as reader:
            reader.verify()

    with LegacyArchiveReader(destination, encryption_key=_OTHER_KEY) as reader:
        _assert_state(reader, tensors)
        offset = reader.info("multi").offset + (2 << 20)
    with destination.open("r+b") as file:
        file.seek(offset)
        value = file.read(1)[0] ^ 1
        file.seek(offset)
        file.write(bytes((value,)))
    with LegacyArchiveReader(destination, encryption_key=_OTHER_KEY) as reader:
        with pytest.raises(IntegrityError, match="block 1"):
            reader.verify()

    export_legacy_archive(
        source, destination, source_encryption_key=_KEY, plaintext_output=True
    )
    with LegacyArchiveReader(destination) as reader:
        _assert_state(reader, tensors)


def test_encrypted_export_requires_authenticated_payload(tmp_path):
    _require_nacl()
    source = tmp_path / "indexed"
    destination = tmp_path / "checkpoint"
    save_state_dict({"empty": torch.empty(0)}, source)
    with pytest.raises(ArchiveError, match="requires a nonempty tensor"):
        export_legacy_archive(source, destination, encryption_key=_KEY)
    assert not destination.exists()


def test_encrypted_export_checks_header_budget(archive, tmp_path, monkeypatch):
    from torcharchive import legacy_export

    _require_nacl()
    destination = tmp_path / "checkpoint"
    monkeypatch.setattr(legacy_export, "_MAX_HEADER_BYTES", 110)
    export_legacy_archive(archive, destination)
    previous = destination.read_bytes()
    with pytest.raises(ArchiveError, match="header.*exceeds 110"):
        export_legacy_archive(archive, destination, encryption_key=_KEY)
    assert destination.read_bytes() == previous


def test_failed_atomic_replace_removes_stage(archive, tmp_path, monkeypatch):
    destination = tmp_path / "checkpoint"
    destination.write_bytes(b"previous")

    def deny_replace(source, target):
        assert Path(target) == destination
        assert Path(source).parent == destination.parent
        raise PermissionError(
            errno.EACCES, "replace legacy destination", target
        )

    monkeypatch.setattr(os, "replace", deny_replace)
    with pytest.raises(PermissionError, match="replace legacy destination"):
        export_legacy_archive(archive, destination)
    assert destination.read_bytes() == b"previous"
    assert list(tmp_path.glob(".torcharchive-*")) == []


def test_source_close_failure_precedes_publish(archive, tmp_path, monkeypatch):
    destination = tmp_path / "checkpoint"
    destination.write_bytes(b"previous")
    close = ArchiveReader.close

    def fail_after_close(reader):
        close(reader)
        raise OSError(errno.EIO, "close legacy export source")

    monkeypatch.setattr(ArchiveReader, "close", fail_after_close)
    with pytest.raises(OSError, match="close legacy export source"):
        export_legacy_archive(archive, destination)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))
