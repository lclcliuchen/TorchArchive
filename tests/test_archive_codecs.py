import hashlib
import io

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
    _archive_encode,
    repack_archive,
    save_state_dict,
    save_state_dict_to_stream,
)


@pytest.mark.parametrize("placement", ["path", "append", "pipe"])
def test_writer_selects_codecs_per_tensor_without_changing_default(
    tmp_path, placement
):
    path = tmp_path / "checkpoint.tza"
    stream = io.BytesIO()
    if placement == "path":
        destination = ArchiveWriter(path, compression="zlib")
    elif placement == "append":
        stream.write(b"existing record")
        destination = ArchiveWriter.append_to(stream, compression="zlib")
    else:
        destination = ArchiveWriter.to_stream(stream, compression="zlib")

    tensor = torch.arange(32, dtype=torch.int32)
    array = np.arange(48, dtype=">i4").reshape(6, 8).T
    zeros = bytes(4096)
    with destination as writer:
        assert writer.add("tensor", tensor, compression="raw").codec == "raw"
        assert writer.add_numpy("rows", array, compression="raw").codec == "raw"
        assert writer.add_bytes(
            "compact",
            "uint8",
            (len(zeros),),
            (zeros[:2048], zeros[2048:]),
            expected_sha256=hashlib.sha256(zeros).hexdigest(),
            compression="zlib",
        ).stored_nbytes < len(zeros)
        assert writer.add("default", torch.zeros(256)).codec == "zlib"
        assert (
            writer.add("empty", torch.empty(0), compression="zlib").codec
            == "raw"
        )

    if placement == "path":
        archive = ArchiveReader(path)
        with archive:
            mapped = archive.map_numpy("rows")
            np.testing.assert_array_equal(mapped, array)
            assert not mapped.flags.writeable
        archive = ArchiveReader(path)
    elif placement == "append":
        archive = ArchiveReader.from_file(
            stream, offset=len(b"existing record")
        )
    else:
        archive = ArchiveReader.from_file(stream)

    with archive as reader:
        assert reader["tensor"].equal(tensor)
        np.testing.assert_array_equal(reader["rows"].numpy(), array)
        assert reader["compact"].numpy().tobytes() == zeros
        assert reader.info("default").codec == "zlib"
        assert reader.info("empty").stored_nbytes == 0
        reader.verify()


def test_invalid_entry_codec_is_rejected_before_reading_payload(tmp_path):
    path = tmp_path / "checkpoint.tza"

    def unexpected_bytes():
        raise AssertionError("Invalid codec consumed its payload")
        yield

    with ArchiveWriter(path) as writer:
        with pytest.raises(ValueError, match="Compression must be one of"):
            writer.add_bytes(
                "valid", "uint8", (1,), unexpected_bytes(), compression="lzma"
            )
        with pytest.raises(ValueError, match="Compression must be one of"):
            writer.add("valid", torch.empty(0), compression=False)
        writer.add_bytes("valid", "uint8", (1,), (b"a",))
    with ArchiveReader(path) as reader:
        assert reader["valid"].item() == ord("a")


def test_repack_preserves_exact_encoding_and_rejects_damaged_tensors(
    tmp_path, monkeypatch
):
    source = tmp_path / "mixed.tza"
    destination = tmp_path / "selected.tza"
    weight = torch.arange(256, dtype=torch.float32)
    state = torch.zeros(1 << 19, dtype=torch.uint8)
    with ArchiveWriter(source, state_metadata={"": {"version": 2}}) as writer:
        raw = writer.add("weight", weight)
        writer.add("unused", torch.ones(32))
        compressed = writer.add("state", state, compression="zlib")
        writer.add("empty", torch.empty((0, 2), dtype=torch.int16))
    blob = source.read_bytes()

    def recompress(*args, **kwargs):
        pytest.fail("Preserving an encoding should copy its existing bytes")

    monkeypatch.setattr(_archive_encode.zlib, "compressobj", recompress)
    repack_archive(
        source,
        destination,
        names=["state", "weight", "empty"],
        compression="preserve",
    )
    result = destination.read_bytes()
    with ArchiveReader(destination) as reader:
        assert list(reader) == ["state", "weight", "empty"]
        assert reader.state_metadata == {"": {"version": 2}}
        assert torch.equal(reader["state"], state)
        assert torch.equal(reader["weight"], weight)
        assert torch.equal(
            reader["empty"], torch.empty((0, 2), dtype=torch.int16)
        )
        for original in (raw, compressed):
            current = reader.info(original.name)
            assert current.codec == original.codec
            assert current.sha256 == original.sha256
            assert current.stored_nbytes == original.stored_nbytes
            assert (
                result[current.offset : current.offset + current.stored_nbytes]
                == blob[
                    original.offset : original.offset + original.stored_nbytes
                ]
            )

    for info, error, message in (
        (raw, IntegrityError, "SHA-256 verification failed"),
        (compressed, ArchiveError, "Invalid compressed data"),
    ):
        damaged = bytearray(blob)
        damaged[info.offset + info.stored_nbytes - 1] ^= 1
        source.write_bytes(damaged)
        with pytest.raises(error, match=message):
            repack_archive(
                source, destination, names=info.name, compression="preserve"
            )
        assert destination.read_bytes() == result


def test_repack_preserves_mixed_codecs_through_rekeying(tmp_path):
    pytest.importorskip("cryptography")
    source = tmp_path / "source.tze"
    target = tmp_path / "rekeyed.tze"
    source_key, target_key = b"\x19" * 32, b"\x1a" * 32
    raw_value = torch.arange(128)
    compact_value = torch.ones(512)
    with ArchiveWriter(source, encryption_key=source_key) as writer:
        writer.add("weight", raw_value)
        writer.add("optimizer", compact_value, compression="zlib")
    repack_archive(
        source,
        target,
        compression="preserve",
        source_encryption_key=source_key,
        destination_encryption_key=target_key,
    )
    with pytest.raises(IntegrityError, match="authentication failed"):
        ArchiveReader(target, encryption_key=source_key)
    with ArchiveReader(target, encryption_key=target_key) as reader:
        assert reader.info("weight").codec == "raw"
        assert reader.info("optimizer").codec == "zlib"
        assert reader["weight"].equal(raw_value)
        assert reader["optimizer"].equal(compact_value)


@pytest.mark.parametrize("workers", [1, 2])
def test_state_dict_file_and_pipe_keep_requested_tensor_codecs(
    tmp_path, workers
):
    state = {"weights": torch.arange(256), "history": torch.zeros(8192)}
    path = tmp_path / "mixed.tza"
    stream = io.BytesIO()
    settings = {
        "compression": "zlib",
        "tensor_compression": {"weights": "raw"},
        "encode_workers": workers,
    }
    save_state_dict(state, path, **settings)
    save_state_dict_to_stream(state, stream, **settings)
    assert path.read_bytes() == stream.getvalue()
    with ArchiveReader(path) as reader:
        assert reader.info("weights").codec == "raw"
        assert reader.info("history").codec == "zlib"
        assert reader.map_tensor("weights").equal(state["weights"])
        assert reader["history"].equal(state["history"])

    with pytest.raises(KeyError, match="unknown tensor"):
        save_state_dict(state, path, tensor_compression={"missing": "zlib"})
    with pytest.raises(ValueError, match="Compression"):
        save_state_dict(state, path, tensor_compression={"history": "unknown"})
    assert path.read_bytes() == stream.getvalue()
