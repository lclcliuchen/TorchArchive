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
    numpy_io,
)
from torcharchive.archive import CHUNK_BYTES


def test_numpy_writer_streams_a_big_endian_strided_mapped_view(
    tmp_path, monkeypatch
):
    mapped = np.lib.format.open_memmap(
        tmp_path / "mapped.npy", mode="w+", shape=(768, 512), dtype=">c8"
    )
    columns = np.arange(512, dtype=np.float32)
    rows = np.arange(768, dtype=np.float32).reshape(-1, 1)
    mapped[:] = columns + 1j * (rows - 23)
    array = mapped[::-1, ::2].T
    assert not array.flags.c_contiguous and array.nbytes > CHUNK_BYTES
    expected = array.astype("<c8").tobytes(order="C")
    digest = hashlib.sha256(expected).hexdigest()
    target = tmp_path / "values.tza"
    chunk_lengths = []
    original = numpy_io._numpy_array_chunks

    def observe(value, wire):
        assert value.dtype == np.dtype(">c8") and wire == np.dtype("<c8")
        for chunk in original(value, wire):
            chunk_lengths.append(len(chunk))
            yield chunk

    def forbid(*args, **kwargs):
        pytest.fail(
            "NumPy writer should not create a dense array or PyTorch tensor"
        )

    with monkeypatch.context() as guard:
        guard.setattr(numpy_io, "_numpy_array_chunks", observe)
        guard.setattr(np, "ascontiguousarray", forbid)
        guard.setattr(torch, "from_numpy", forbid)
        with ArchiveWriter(target, compression="zlib") as archive:
            info = archive.add_numpy("values", array, expected_sha256=digest)
            assert info.sha256 == digest and info.shape == array.shape
    assert len(chunk_lengths) > 1
    assert sum(chunk_lengths) == array.nbytes
    assert max(chunk_lengths) <= CHUNK_BYTES
    with ArchiveReader(target) as reader:
        assert b"".join(reader.iter_bytes("values")) == expected
    assert mapped[0, 0] == -23j and mapped[-1, -1] == 511 + 744j


def test_numpy_writer_can_append_opaque_and_empty_arrays_to_a_binary_file():
    file = io.BytesIO()
    tensor = torch.tensor([0.5, -1.25, 7], dtype=torch.bfloat16)
    opaque = tensor.view(torch.int16).numpy().astype("<i2").view("V2")
    scalar = np.array(31, dtype=">i4")
    empty = np.empty((0, 2), dtype=">u4")
    with ArchiveWriter.append_to(file) as archive:
        archive.add_numpy("scalar", scalar)
        archive.add_numpy("opaque", opaque, opaque_dtype="bfloat16")
        archive.add_numpy("empty", empty)
    with ArchiveReader.from_file(file) as reader:
        assert reader["scalar"].shape == () and reader["scalar"].item() == 31
        assert reader["opaque"].equal(tensor)
        assert reader.info("empty").shape == (0, 2)
        assert reader.info("empty").dtype == "uint32"
        reader.verify()


def test_numpy_writer_checks_dtype_and_digest_without_replacing_a_prior_archive(
    tmp_path,
):
    path = tmp_path / "values.tza"
    sentinel = np.array([1.25, 3.5], dtype=np.float32)
    with ArchiveWriter(path) as archive:
        archive.add_numpy("sentinel", sentinel)
    previous = path.read_bytes()

    with pytest.raises(IntegrityError, match="SHA-256 verification failed"):
        with ArchiveWriter(path) as archive:
            with pytest.raises(ArchiveError, match="Unsupported NumPy dtype"):
                archive.add_numpy("objects", np.array([object()], dtype=object))
            with pytest.raises(ArchiveError, match="plain scalar dtype"):
                archive.add_numpy(
                    "records", np.zeros(2, dtype=[("value", "f4")])
                )
            with pytest.raises(ArchiveError, match="matching native dtype"):
                archive.add_numpy(
                    "wrong", np.zeros(1, dtype="V2"), opaque_dtype="float32"
                )
            archive.add_numpy("last", sentinel, expected_sha256="0" * 64)
    assert path.read_bytes() == previous
