import errno
import hashlib
import json
import struct

import pytest
import torch

from torcharchive import (
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
    pack_raw_archive,
)
from torcharchive.archive import CHUNK_BYTES
from torcharchive.cli import main


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_writer_packs_wire_bytes_across_arbitrary_chunk_boundaries(
    tmp_path, compression
):
    path = tmp_path / "streamed.tza"
    metadata = {"": {"version": 3}}
    values = (
        torch.arange(CHUNK_BYTES + 7, dtype=torch.int32)
        .remainder(19)
        .to(torch.int16)
    )
    data = values.numpy().astype("<i2", copy=False).tobytes()
    chunks = [memoryview(data)[:5], bytearray(data[5:-1]), data[-1:]]
    with ArchiveWriter(
        path, compression=compression, state_metadata=metadata
    ) as writer:
        info = writer.add_bytes(
            "vector",
            "int16",
            (len(values),),
            chunks,
            expected_sha256=hashlib.sha256(data).hexdigest().upper(),
        )
        assert info.codec == compression and info.nbytes == len(data)
        writer.add_bytes("empty", "float32", (0, 2), ())
        writer.add_bytes("scalar", "int64", (), (struct.pack("<q", -7),))
    with ArchiveReader(path) as reader:
        assert list(reader) == ["vector", "empty", "scalar"]
        assert reader.state_metadata == metadata
        assert torch.equal(reader.read("vector"), values)
        assert reader.read("empty").shape == (0, 2)
        assert reader.read("scalar").item() == -7


@pytest.mark.parametrize(
    ("chunks", "digest", "message"),
    [
        ((b"\x00",), None, "does not match its declared size"),
        ((bytes(5),), None, "exceeds its declared size"),
        ((bytes(4),), "0" * 64, "SHA-256 verification failed"),
    ],
)
def test_bad_stream_preserves_an_existing_archive(
    tmp_path, chunks, digest, message
):
    path = tmp_path / "prior.tza"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match=message):
        with ArchiveWriter(path) as writer:
            writer.add_bytes("other", "uint8", (1,), (b"a",))
            writer.add_bytes(
                "input",
                "float32",
                (),
                chunks,
                expected_sha256=digest,
            )
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_reader_failure_during_raw_pack_aborts_publication(tmp_path):
    path = tmp_path / "archive.tza"

    def failing_source():
        yield bytes(4)
        raise OSError(errno.EIO, "read second raw payload chunk")

    with pytest.raises(OSError, match="read second raw payload chunk"):
        with ArchiveWriter(path) as writer:
            writer.add_bytes("data", "float32", (2,), failing_source())
    assert list(tmp_path.iterdir()) == []


def test_cli_packs_manifest_order_and_preserves_output_after_bad_last_file(
    tmp_path,
):
    first = tmp_path / "first.raw"
    second = tmp_path / "second.raw"
    first.write_bytes(struct.pack("<3h", 1, -2, 3))
    second.write_bytes(struct.pack("<f", 5.0))
    manifest = tmp_path / "model.json"
    manifest.write_text(
        json.dumps(
            {
                "tensors": [
                    {
                        "file": first.name,
                        "name": "z",
                        "dtype": "int16",
                        "shape": [3],
                        "sha256": hashlib.sha256(
                            first.read_bytes()
                        ).hexdigest(),
                    },
                    {
                        "file": second.name,
                        "name": "a",
                        "dtype": "float32",
                        "shape": [],
                    },
                ]
            }
        )
    )
    output = tmp_path / "selected.tza"
    main(["pack-raw", str(manifest), str(output), "--compression", "zlib"])
    with ArchiveReader(output) as reader:
        assert list(reader) == ["z", "a"]
        assert reader.read("z").tolist() == [1, -2, 3]
        assert reader.read("a").item() == 5.0
    previous = output.read_bytes()
    second.write_bytes(b"")
    with pytest.raises(IntegrityError, match="expected 4"):
        pack_raw_archive(manifest, output)
    assert output.read_bytes() == previous
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_encrypted_raw_pack_uses_same_logical_payload(tmp_path):
    pytest.importorskip("cryptography")
    key = bytes(range(32))
    path = tmp_path / "protected.tze"
    with ArchiveWriter(path, encryption_key=key) as output:
        output.add_bytes("x", "uint8", (2,), (memoryview(b"\xef\xbb"),))
    with ArchiveReader(path, encryption_key=key) as source:
        assert source.read("x").tolist() == [239, 187]
