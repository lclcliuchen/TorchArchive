from collections import OrderedDict
import hashlib
import json
import os
import struct
import zlib

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
    load_state_dict,
    save_state_dict,
)
from tensorizer.format import FOOTER, HEADER, INDEX_MAGIC


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_module_state_dict_round_trip_keeps_module_metadata(tmp_path, compression):
    module = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2))
    state = module.state_dict()
    path = tmp_path / "model.tza"

    save_state_dict(state, path, compression=compression)
    restored = load_state_dict(path)

    assert list(restored) == list(state)
    assert restored._metadata == state._metadata
    destination = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2))
    destination.load_state_dict(restored)
    for name, original in state.items():
        torch.testing.assert_close(destination.state_dict()[name], original)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float64,
        torch.complex64,
        torch.int32,
        torch.bool,
    ],
)
def test_values_and_dtypes_round_trip_for_scalar_empty_and_strided_views(
    tmp_path, dtype
):
    matrix = torch.arange(20).reshape(4, 5).T.to(dtype=dtype)
    if matrix.is_complex():
        matrix = (matrix + 1j * matrix).conj()
    state = OrderedDict(matrix=matrix, scalar=matrix[1, 0], empty=matrix[:0])
    path = tmp_path / "layout.tza"

    save_state_dict(state, path)
    restored = load_state_dict(path)
    for key in state:
        torch.testing.assert_close(restored[key], state[key])
        assert restored[key].is_contiguous()


def test_streaming_raw_bytes_interleaves_with_a_random_read(tmp_path):
    path = tmp_path / "interleaved.tza"
    with ArchiveWriter(path) as writer:
        writer.add("a", torch.tensor([1025, 258], dtype=torch.int16))
        writer.add("b", torch.arange(6, dtype=torch.int32))
    with ArchiveReader(path) as archive:
        assert "b" in archive and "missing" not in archive
        stream = archive.iter_bytes("a", chunk_bytes=1)
        assert next(stream) == b"\x01"
        torch.testing.assert_close(archive["b"], torch.arange(6, dtype=torch.int32))
        assert b"".join(stream) == b"\x04\x02\x01"
        assert list(archive.load_state_dict("a")) == ["a"]


def test_streaming_compression_handles_long_payloads_with_limited_chunks(tmp_path):
    source = torch.zeros(3 << 20, dtype=torch.uint8)
    path = tmp_path / "compressed.tza"
    save_state_dict({"a": source}, path, compression="zlib")
    with ArchiveReader(path, max_tensor_bytes=512) as archive:
        info = archive.info("a")
        assert info.codec == "zlib" and info.stored_nbytes < info.nbytes
        digest = hashlib.sha256()
        for chunk in archive.iter_bytes("a", chunk_bytes=65537):
            assert 0 < len(chunk) <= 65537
            digest.update(chunk)
        assert digest.hexdigest() == info.sha256
        archive.verify()
        with pytest.raises(ArchiveError, match="materialization limit"):
            archive["a"]
    with ArchiveReader(path) as archive:
        torch.testing.assert_close(archive["a"], source)


def _rewrite_index(path, mutate):
    content = path.read_bytes()
    magic, offset, size, _ = FOOTER.unpack_from(content, len(content) - FOOTER.size)
    data = json.loads(content[offset : offset + size])
    mutate(data)
    index = json.dumps(data).encode()
    path.write_bytes(
        content[:offset]
        + index
        + FOOTER.pack(magic, offset, len(index), hashlib.sha256(index).digest())
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda index: index["entries"].append(index["entries"][0].copy()),
            "Duplicate tensor name",
        ),
        (lambda index: index["entries"][0].update(shape=[True]), "nonnegative"),
        (
            lambda index: index["entries"][0].update(stored_nbytes=100),
            "codec or stored length",
        ),
        (lambda index: index["entries"][0].update(offset=0), "expected byte range"),
        (
            lambda index: index["entries"][0].update(dtype="object"),
            "Unsupported tensor dtype",
        ),
        (lambda index: index["entries"][0].update(nbytes=9), "disagrees with shape"),
    ],
)
def test_index_structure_is_checked_before_reading_any_payload(
    tmp_path, mutate, message
):
    path = tmp_path / "malformed.tza"
    save_state_dict({"a": torch.arange(2)}, path)
    _rewrite_index(path, mutate)

    with pytest.raises(ArchiveError, match=message):
        ArchiveReader(path)


def test_payload_and_index_corruption_are_distinguished(tmp_path):
    path = tmp_path / "tampered.tza"
    save_state_dict({"good": torch.arange(3), "bad": torch.arange(1)}, path)
    with ArchiveReader(path) as archive:
        bad_payload_offset = archive.info("bad").offset
    with path.open("r+b") as output:
        output.seek(bad_payload_offset)
        output.write(b"\x01")
    with ArchiveReader(path) as archive:
        torch.testing.assert_close(archive.read("good"), torch.arange(3))
        with pytest.raises(IntegrityError, match="Tensor 'bad' SHA-256"):
            archive.verify()

    contents = bytearray(path.read_bytes())
    _, index, _, _ = FOOTER.unpack_from(contents, len(contents) - FOOTER.size)
    contents[index] ^= 1
    path.write_bytes(contents)
    with pytest.raises(IntegrityError, match="index SHA-256"):
        ArchiveReader(path)


def test_truncated_compressed_stream_and_excess_output_are_rejected(tmp_path):
    path = tmp_path / "compressed-size.tza"
    # Build valid framing around an intentionally inconsistent compressed payload.
    save_state_dict({"entry": torch.tensor([1], dtype=torch.int8)}, path)
    original = path.read_bytes()
    _, offset, length, _ = FOOTER.unpack_from(original, len(original) - FOOTER.size)
    index = json.loads(original[offset : offset + length])
    for payload, message in (
        (zlib.compress(b"\x01")[:-1], "Truncated compressed data"),
        (zlib.compress(b"\x01\x02"), "exceeds its declared length"),
        (zlib.compress(b"\x01") + b"extra", "Trailing compressed data"),
    ):
        index["entries"][0].update(codec="zlib", stored_nbytes=len(payload))
        encoded = json.dumps(index).encode()
        start = HEADER.size + len(payload)
        footer = FOOTER.pack(
            INDEX_MAGIC, start, len(encoded), hashlib.sha256(encoded).digest()
        )
        path.write_bytes(original[: HEADER.size] + payload + encoded + footer)
        with ArchiveReader(path) as archive:
            with pytest.raises(ArchiveError, match=message):
                archive.verify()


def test_atomic_writer_preserves_previous_file_after_invalid_input(tmp_path):
    path = tmp_path / "model.tza"
    save_state_dict({"existing": torch.tensor([7])}, path)
    previous = path.read_bytes()

    with pytest.raises(ArchiveError, match="materialized dense"):
        save_state_dict(
            {"valid": torch.zeros(2), "invalid": torch.ones(1, device="meta")}, path
        )
    with ArchiveWriter(path) as writer:
        writer.add("discarded", torch.ones(1))
        writer.abort()
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
    assert list(load_state_dict(path)) == ["existing"]


def test_open_reader_keeps_a_consistent_file_snapshot_when_writer_replaces_it(tmp_path):
    path = tmp_path / "snapshot.tza"
    save_state_dict({"value": torch.tensor(1)}, path)
    with ArchiveReader(path) as previous:
        save_state_dict({"value": torch.tensor(2)}, path)
        assert previous["value"].item() == 1
    assert load_state_dict(path)["value"].item() == 2


def test_invalid_flags_and_empty_archives(tmp_path):
    path = tmp_path / "empty.tza"
    save_state_dict({}, path)
    assert not load_state_dict(path)
    with path.open("r+b") as output:
        output.seek(8, os.SEEK_SET)
        output.write(struct.pack("<I", 1))
    with pytest.raises(ArchiveError, match="supported flags"):
        ArchiveReader(path)
