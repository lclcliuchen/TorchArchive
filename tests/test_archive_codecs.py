import hashlib
import io

import numpy as np
import pytest
import torch

from tensorizer import ArchiveReader, ArchiveWriter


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
