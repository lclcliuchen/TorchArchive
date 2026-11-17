import hashlib

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    import_numpy_array,
    numpy_io,
    save_state_dict,
)
from torcharchive.archive import CHUNK_BYTES
from torcharchive.cli import main


def test_numpy_import_converts_big_endian_complex_lanes_in_bounded_chunks(
    tmp_path, monkeypatch
):
    source, target = tmp_path / "values.npy", tmp_path / "archive.tza"
    count = CHUNK_BYTES // 8 + 5
    values = np.arange(count, dtype=np.float32)
    expected = np.array(values - 0.5 + 1j * (values + 3), dtype="<c8")
    canonical = expected.tobytes()
    fingerprint = hashlib.sha256(canonical).hexdigest()
    with source.open("wb") as file:
        np.lib.format.write_array(
            file, expected.astype(">c8"), version=(2, 0), allow_pickle=False
        )
    payload_sizes = []
    original = numpy_io._payload

    def trace(file, size, swap_lane):
        assert swap_lane == 4
        for block in original(file, size, swap_lane):
            payload_sizes.append(len(block))
            yield block

    def reject_materialization(*args, **kwargs):
        pytest.fail(
            "The import path must not materialize either array or tensor"
        )

    with monkeypatch.context() as guard:
        guard.setattr(numpy_io, "_payload", trace)
        guard.setattr(np, "load", reject_materialization)
        guard.setattr(torch, "empty", reject_materialization)
        assert (
            import_numpy_array(
                source,
                target,
                "values",
                compression="zlib",
                expected_sha256=fingerprint,
            )
            == target
        )
    assert payload_sizes == [CHUNK_BYTES, 40]
    with ArchiveReader(target) as reader:
        assert reader.info("values").sha256 == fingerprint
        assert b"".join(reader.iter_bytes("values")) == canonical
        assert (
            reader.read("values").numpy().tobytes()
            == expected.astype("=c8").tobytes()
        )


@pytest.mark.parametrize(
    ("make_array", "message"),
    [
        (
            lambda: np.array([{"data": 1}], dtype=object),
            "Unsupported NumPy dtype",
        ),
        (lambda: np.zeros(1, dtype=[("a", "f4")]), "plain scalar dtype"),
        (lambda: np.asfortranarray([[1, 2], [3, 4]]), "C-order array"),
    ],
)
def test_numpy_import_rejects_unsupported_layouts_before_writing(
    tmp_path, monkeypatch, make_array, message
):
    source, target = tmp_path / "values.npy", tmp_path / "archive.tza"
    np.save(source, make_array())
    target.write_bytes(b"existing checkpoint")

    def reject_payload(*args, **kwargs):
        pytest.fail(
            "Unsupported NumPy array should fail before reading payload data"
        )

    monkeypatch.setattr(numpy_io, "_payload", reject_payload)
    with pytest.raises(ArchiveError, match=message):
        import_numpy_array(source, target, "values")
    assert target.read_bytes() == b"existing checkpoint"


def test_numpy_import_bounds_header_and_validates_payload_length_and_digest(
    tmp_path,
):
    source, target = tmp_path / "values.npy", tmp_path / "archive.tza"
    with source.open("wb") as file:
        file.write(np.lib.format.magic(2, 0))
        file.write((1 << 30).to_bytes(4, "little"))
    target.write_bytes(b"existing checkpoint")
    with pytest.raises(ArchiveError, match="header exceeds its byte limit"):
        import_numpy_array(source, target, "values")
    np.save(source, np.arange(10, dtype=np.int32))
    valid = source.read_bytes()
    for malformed in (valid[:-1], valid + b"\0"):
        source.write_bytes(malformed)
        with pytest.raises(
            IntegrityError, match="does not match its declared payload"
        ):
            import_numpy_array(source, target, "values")
    source.write_bytes(valid)
    with pytest.raises(IntegrityError, match="SHA-256 verification failed"):
        import_numpy_array(source, target, "values", expected_sha256="0" * 64)
    assert target.read_bytes() == b"existing checkpoint"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_numpy_import_rejects_input_replaced_during_payload_read(
    tmp_path, monkeypatch
):
    source, replacement, target = (
        tmp_path / "values.npy",
        tmp_path / "replacement.npy",
        tmp_path / "archive.tza",
    )
    np.save(source, np.arange(20, dtype=np.int64))
    np.save(replacement, np.arange(20, dtype=np.int64) + 1)
    target.write_bytes(b"existing checkpoint")
    original = numpy_io._payload

    def replace(file, size, swap_lane):
        for block in original(file, size, swap_lane):
            replacement.replace(source)
            yield block

    monkeypatch.setattr(numpy_io, "_payload", replace)
    with pytest.raises(IntegrityError, match="input changed during conversion"):
        import_numpy_array(source, target, "values")
    assert target.read_bytes() == b"existing checkpoint"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_numpy_import_round_trips_opaque_scalar_and_empty_shapes(tmp_path):
    source, exported, target = (
        tmp_path / "initial.tza",
        tmp_path / "values.npy",
        tmp_path / "archive.tza",
    )
    scalar = torch.tensor(-3.75, dtype=torch.bfloat16)
    save_state_dict({"value": scalar}, source)
    with ArchiveReader(source) as reader:
        reader.export_numpy_array("value", exported, allow_opaque=True)
    with pytest.raises(ArchiveError, match="Unsupported NumPy dtype"):
        import_numpy_array(exported, target, "restored")
    with pytest.raises(ArchiveError, match="matching native dtype"):
        import_numpy_array(exported, target, "restored", opaque_dtype="float32")
    import_numpy_array(exported, target, "restored", opaque_dtype="bfloat16")
    with ArchiveReader(target) as reader:
        assert reader.info("restored").shape == ()
        assert reader.read("restored").equal(scalar)
    np.save(exported, np.empty((2, 0, 5), dtype=">f8"))
    import_numpy_array(exported, target, "empty", compression="zlib")
    with ArchiveReader(target) as reader:
        assert reader.info("empty").shape == (2, 0, 5)
        assert reader.info("empty").dtype == "float64"
        assert reader.info("empty").codec == "raw"
        reader.verify()


def test_cli_import_numpy_normalizes_endian_and_protects_the_archive(
    tmp_path, capsys
):
    pytest.importorskip("cryptography")
    source, target, key_path = (
        tmp_path / "array.npy",
        tmp_path / "archive.tza",
        tmp_path / "key.bin",
    )
    expected = np.arange(5, dtype="<i2") - 3
    np.save(source, expected.astype(">i2"))
    access_key = bytes(range(32))
    key_path.write_bytes(access_key)
    target.write_bytes(b"previous output")
    base = [
        "import-numpy",
        str(source),
        str(target),
        "values",
        "--compression",
        "zlib",
        "--key-file",
        str(key_path),
        "--expected-sha256",
    ]
    with pytest.raises(SystemExit, match="1"):
        main([*base, "0" * 64])
    assert "SHA-256 verification failed" in capsys.readouterr().err
    assert target.read_bytes() == b"previous output"
    canonical = expected.astype("<i2").tobytes()
    main([*base, hashlib.sha256(canonical).hexdigest()])
    with ArchiveReader(target, encryption_key=access_key) as reader:
        assert reader.info("values").codec == "zlib"
        assert b"".join(reader.iter_bytes("values")) == canonical
        np.testing.assert_array_equal(reader["values"].numpy(), expected)
