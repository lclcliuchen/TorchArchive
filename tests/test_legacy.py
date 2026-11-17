import hashlib
import struct
import zlib
from dataclasses import dataclass

import pytest
import torch

from torcharchive import ArchiveError, ArchiveReader, IntegrityError
from torcharchive.legacy import LegacyArchiveReader, migrate_legacy_archive


@dataclass(frozen=True)
class Tensor:
    name: bytes
    dtype: bytes
    shape: tuple[int, ...]
    data: bytes
    kind: int = 2
    long_shape: bool = False


def binary_checkpoint(tensors, *, version=1, flags=None):
    """Assemble small independent examples of the legacy wire format."""
    index_size = 1024
    if flags is None:
        flags = 2 if version == 5 else 0
    prefix = (
        b"|TZR|"
        + version.to_bytes(4, "little")
        + flags.to_bytes(32, "little")
        + struct.pack(
            "<QQQQ",
            sum(len(tensor.data) for tensor in tensors),
            0,
            len(tensors),
            index_size,
        )
    )
    index, body = bytearray(), bytearray()
    for tensor in tensors:
        name = struct.pack("<H", len(tensor.name)) + tensor.name
        dtype = bytes([len(tensor.dtype)]) + tensor.dtype
        width = 8 if tensor.long_shape else 4
        shape = bytes([len(tensor.shape)]) + b"".join(
            dimension.to_bytes(width, "little") for dimension in tensor.shape
        )
        fields = b"\0\0" + bytes([tensor.kind]) + name + dtype + shape
        length = struct.pack("<q", len(tensor.data))
        omitted_hashes = b"\x02\x00\x04" + bytes(4) + b"\x01\x20" + bytes(32)
        head = struct.pack(
            "<Q", 8 + len(fields) + 2 + len(omitted_hashes) + len(length)
        )
        fixed = head + fields + struct.pack("<H", len(omitted_hashes))
        checked = fixed + omitted_hashes + length + tensor.data
        hashes = (
            b"\x02\x00\x04"
            + struct.pack("<I", zlib.crc32(checked))
            + b"\x01\x20"
            + hashlib.sha256(checked).digest()
        )
        header = fixed + hashes + length
        offset = len(prefix) + index_size + len(body)
        if version == 5 and flags & 2:
            index += struct.pack("<I", 5 if tensor.long_shape else 1)
        index += name + bytes([tensor.kind]) + dtype + shape
        index += struct.pack(
            "<QQQ", offset, offset + len(header), len(tensor.data)
        )
        body += header + tensor.data
    assert len(index) <= index_size
    return prefix + index + bytes(index_size - len(index)) + body + bytes(8)


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_flat_and_module_tensors_migrate_with_selection_and_type(
    tmp_path, compression
):
    source = tmp_path / "model.tensors"
    destination = tmp_path / "model.tza"
    data = (
        Tensor(
            b".weight", b"<f4", (2,), struct.pack("<ff", 1.25, 9.75), kind=0
        ),
        Tensor(b".flat", b"|b1", (), b"\x01"),
        Tensor(
            b"bf16",
            b"<V2\0torch.bfloat16",
            (2,),
            struct.pack("<HH", 0x3F80, 0x4000),
        ),
        Tensor(b"empty", b"<i4", (0, 2), b"", kind=1),
    )
    source.write_bytes(binary_checkpoint(data, version=2))
    with LegacyArchiveReader(source) as reader:
        assert reader.format_version == 2
        assert list(reader) == ["weight", ".flat", "bf16", "empty"]
        assert reader.state_metadata is None
        assert (
            reader.info("bf16").legacy_sha256
            != hashlib.sha256(data[2].data).hexdigest()
        )
        assert reader[".flat"].item() is True
        assert reader["empty"].shape == (0, 2)
        torch.testing.assert_close(reader["weight"], torch.tensor([1.25, 9.75]))
        torch.testing.assert_close(
            reader["bf16"], torch.tensor([1, 2], dtype=torch.bfloat16)
        )

    migrate_legacy_archive(
        source, destination, names=["bf16", "weight"], compression=compression
    )
    with ArchiveReader(destination) as reader:
        assert list(reader) == ["bf16", "weight"]
        assert reader.info("bf16").codec == compression
        assert (
            reader.info("bf16").sha256
            == hashlib.sha256(data[2].data).hexdigest()
        )
        reader.verify()
        torch.testing.assert_close(reader["weight"], torch.tensor([1.25, 9.75]))


def test_large_streaming_migration_preserves_destination_on_late_corruption(
    tmp_path, monkeypatch
):
    source = tmp_path / "large.tensors"
    destination = tmp_path / "large.tza"
    large = bytes(range(256)) * 8193
    data = (
        Tensor(b"large", b"|u1", (len(large),), large),
        Tensor(b"late", b"|u1", (1,), b"x"),
    )
    source.write_bytes(binary_checkpoint(data))
    with LegacyArchiveReader(source, max_tensor_bytes=2) as reader:
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.read("large")
        chunks = reader.iter_bytes("large", chunk_bytes=65537)
        assert all(0 < len(chunk) <= 65537 for chunk in chunks)
        late = reader.info("late").offset
    with source.open("r+b") as output:
        output.seek(late)
        output.write(b"y")

    def cannot_allocate(*args, **kwargs):
        pytest.fail("Migration should never materialize tensors")

    monkeypatch.setattr(torch, "empty", cannot_allocate)
    migrate_legacy_archive(source, destination, names="large")
    previous = destination.read_bytes()
    with pytest.raises(IntegrityError, match="failed hash verification"):
        migrate_legacy_archive(source, destination)
    assert destination.read_bytes() == previous
    assert sorted(tmp_path.iterdir()) == [source, destination]
    with ArchiveReader(destination) as reader:
        reader.verify()
        assert reader.info("large").sha256 == hashlib.sha256(large).hexdigest()


def test_import_accepts_mixed_width_version_five_index(tmp_path):
    source = tmp_path / "long.tensors"
    destination = tmp_path / "long.tza"
    source.write_bytes(
        binary_checkpoint(
            (
                Tensor(b"long", b"|u1", (1 << 32, 0), b"", long_shape=True),
                Tensor(b"short", b"|i1", (1,), b"\xf9"),
            ),
            version=5,
        )
    )
    with LegacyArchiveReader(source) as reader:
        assert reader.format_version == 5
        assert reader["long"].shape == (1 << 32, 0)
        reader.verify()
    migrate_legacy_archive(source, destination)
    with ArchiveReader(destination) as reader:
        assert reader["long"].shape == (1 << 32, 0)
        assert reader["short"].item() == -7


def test_big_endian_legacy_complex_uses_component_byte_order(tmp_path):
    source = tmp_path / "big.tensors"
    source.write_bytes(
        binary_checkpoint(
            (Tensor(b"complex", b">c8", (1,), struct.pack(">ff", 3.5, -1.25)),)
        )
    )
    with LegacyArchiveReader(source) as reader:
        assert b"".join(
            reader.iter_bytes("complex", chunk_bytes=1)
        ) == struct.pack("<ff", 3.5, -1.25)
        assert reader["complex"].item() == complex(3.5, -1.25)


@pytest.mark.parametrize(
    ("version", "flags", "tensors", "message"),
    [
        (3, 0, (), "Encrypted legacy"),
        (5, 3, (), "Encrypted legacy"),
        (1, 4, (), "header flags"),
        (5, 0, (), "header flags"),
        (7, 0, (), "format version"),
        (1, 0, (Tensor(b'\x1e["a",0]', b"|u1", (), b"x"),), "Structured"),
        (4, 0, (Tensor(b"meta", b"<f4", (1,), b""),), "Metadata-only"),
        (1, 0, (Tensor(b"invalid", b"|O8", (), b"12345678"),), "tensor dtype"),
        (
            1,
            0,
            (
                Tensor(b".dup", b"|u1", (), b"x", kind=0),
                Tensor(b"dup", b"|u1", (), b"x"),
            ),
            "Duplicate legacy tensor name",
        ),
        (1, 0, (Tensor(b"length", b"|u1", (2,), b"x"),), "length disagrees"),
    ],
)
def test_import_rejects_unsupported_or_inconsistent_inputs(
    tmp_path, version, flags, tensors, message
):
    source = tmp_path / "rejected.tensors"
    source.write_bytes(binary_checkpoint(tensors, version=version, flags=flags))
    with pytest.raises(ArchiveError, match=message):
        LegacyArchiveReader(source)


@pytest.mark.parametrize(
    ("alter", "message"),
    [
        ("truncate", "invalid byte range"),
        ("extra", "file terminator"),
        ("index_limit", "Invalid legacy index length"),
        ("offset", "invalid byte range"),
        ("header_mismatch", "header disagrees"),
        ("hash_kind", "unsupported or repeated hash"),
    ],
)
def test_import_rejects_malformed_framing(tmp_path, alter, message):
    source = tmp_path / "bad.tensors"
    raw = bytearray(
        binary_checkpoint((Tensor(b"weight", b"|u1", (2,), b"xy"),))
    )
    index_offset = 73
    header_offset = 73 + 1024
    if alter == "truncate":
        del raw[-9:]
    elif alter == "extra":
        raw += b"x"
    elif alter == "index_limit":
        struct.pack_into("<Q", raw, 65, 1 << 40)
    elif alter == "offset":
        # The first record starts after its name, type, dtype, and one shape dimension.
        struct.pack_into("<Q", raw, index_offset + 18, 72)
    elif alter == "header_mismatch":
        raw[header_offset + 13] = ord("o")
    elif alter == "hash_kind":
        raw[header_offset + 31] = 2
    source.write_bytes(raw)
    with pytest.raises(ArchiveError, match=message):
        LegacyArchiveReader(source)


def test_import_checks_recorded_crc32_in_addition_to_sha256(tmp_path):
    source = tmp_path / "crc.tensors"
    raw = bytearray(
        binary_checkpoint((Tensor(b"weight", b"|u1", (2,), b"xy"),))
    )
    raw[
        73 + 1024 + 34
    ] ^= 1  # Only the CRC32 value, which is zeroed for SHA-256.
    source.write_bytes(raw)
    with LegacyArchiveReader(source) as reader:
        with pytest.raises(IntegrityError, match="failed hash verification"):
            reader.verify()
