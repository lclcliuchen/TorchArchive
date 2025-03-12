import hashlib
from threading import Event

import numpy as np
import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    ShardPublicationCancelled,
    import_numpy_shards,
    shards,
)


def _numpy_files(directory):
    weights = np.arange(2048, dtype=">i4").reshape(512, 4)
    opaque = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    weight_path, opaque_path = (
        directory / "weights.npy",
        directory / "opaque.npy",
    )
    np.save(weight_path, weights, allow_pickle=False)
    bits = opaque.view(torch.int16).numpy().astype("<i2")
    np.save(opaque_path, bits.view("V2"), allow_pickle=False)
    return {"weights": weight_path, "opaque": opaque_path}, weights, opaque


def test_numpy_files_stream_into_mixed_verified_shards(tmp_path, monkeypatch):
    sources, weights, opaque = _numpy_files(tmp_path)
    manifest = tmp_path / "model.tzm"
    sha = hashlib.sha256(weights.astype("<i4").tobytes()).hexdigest()

    def prevent_allocation(*args, **kwargs):
        pytest.fail("NumPy file packing should not allocate a PyTorch tensor")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", prevent_allocation)
        assert (
            import_numpy_shards(
                sources,
                manifest,
                max_shard_bytes=weights.nbytes,
                compression="zlib",
                tensor_compression={"weights": "raw"},
                opaque_dtypes={"opaque": "bfloat16"},
                expected_sha256={"weights": sha},
                state_metadata={"": {"version": 5}},
            )
            == manifest
        )
    with ShardedArchiveReader(manifest) as reader:
        assert list(reader) == ["weights", "opaque"]
        assert reader.state_metadata == {"": {"version": 5}}
        assert reader["opaque"].equal(opaque)
        reader.verify()
        np.testing.assert_array_equal(reader.map_numpy("weights"), weights)
        with ArchiveReader(reader.shard_files[0]) as archive:
            assert archive.info("weights").codec == "raw"
            assert archive.info("weights").sha256 == sha
        with ArchiveReader(reader.shard_files[1]) as archive:
            assert archive.info("opaque").codec == "zlib"


def test_numpy_shards_reject_bad_size_type_budget_or_checksum(tmp_path):
    sources, weights, opaque = _numpy_files(tmp_path)
    destination = tmp_path / "model.tzm"
    settings = {
        "max_shard_bytes": weights.nbytes,
        "opaque_dtypes": {"opaque": "bfloat16"},
    }
    with pytest.raises(ArchiveError, match="exceeds the shard byte budget"):
        import_numpy_shards(
            sources, destination, max_shard_bytes=weights.nbytes - 1
        )
    path = sources["weights"]
    original = path.read_bytes()
    path.write_bytes(original + b"excess")
    with pytest.raises(IntegrityError, match="file size"):
        import_numpy_shards(sources, destination, **settings)
    path.write_bytes(original)
    with pytest.raises(IntegrityError, match="SHA-256 verification failed"):
        import_numpy_shards(
            sources,
            destination,
            expected_sha256={"weights": "0" * 64},
            **settings,
        )
    with pytest.raises(ArchiveError, match="Opaque NumPy items"):
        import_numpy_shards(
            sources,
            destination,
            max_shard_bytes=weights.nbytes,
            opaque_dtypes={"opaque": "float32"},
        )
    assert not destination.exists()
    assert not list(tmp_path.glob(".tensorizer-shards-*"))


def test_numpy_shards_recheck_source_inode_and_cancel_before_publication(
    tmp_path, monkeypatch
):
    sources, weights, _ = _numpy_files(tmp_path)
    destination = tmp_path / "model.tzm"
    settings = {
        "max_shard_bytes": weights.nbytes,
        "opaque_dtypes": {"opaque": "bfloat16"},
    }
    replacement = tmp_path / "replacement.npy"
    replacement.write_bytes(sources["weights"].read_bytes())
    write_manifest = shards._write_manifest

    def replace_file(file, manifest, key):
        replacement.replace(sources["weights"])
        return write_manifest(file, manifest, key)

    with monkeypatch.context() as patch:
        patch.setattr(shards, "_write_manifest", replace_file)
        with pytest.raises(IntegrityError, match="NumPy input .* changed"):
            import_numpy_shards(sources, destination, **settings)
    assert not destination.exists() and not list(
        tmp_path.glob(".tensorizer-shards-*")
    )

    event = Event()

    def request_cancellation(file, manifest, key):
        event.set()
        return write_manifest(file, manifest, key)

    with monkeypatch.context() as patch:
        patch.setattr(shards, "_write_manifest", request_cancellation)
        with pytest.raises(ShardPublicationCancelled):
            import_numpy_shards(sources, destination, cancel=event, **settings)
    assert not destination.exists() and not list(
        tmp_path.glob(".tensorizer-shards-*")
    )


def test_fortran_numpy_members_stream_in_c_order_and_keep_canonical_digests(
    tmp_path,
):
    from tensorizer import import_numpy_array

    source = tmp_path / "matrix.npy"
    matrix = np.asfortranarray(
        np.arange(131072 * 5, dtype=">i4").reshape(131072, 5)
    )
    assert matrix.flags.f_contiguous and not matrix.flags.c_contiguous
    np.save(source, matrix, allow_pickle=False)
    expected = hashlib.sha256(
        matrix.astype("<i4").tobytes(order="C")
    ).hexdigest()
    single = tmp_path / "single.tza"
    with pytest.raises(ArchiveError, match="requires a C-order array"):
        import_numpy_array(source, single, "matrix")
    assert not single.exists()
    target = tmp_path / "model.tzm"
    import_numpy_shards(
        {"matrix": source},
        target,
        max_shard_bytes=matrix.nbytes,
        expected_sha256={"matrix": expected},
    )
    with ShardedArchiveReader(target) as reader:
        assert reader.info("matrix").sha256 == expected
        restored = reader.map_numpy("matrix")
        assert restored.flags.c_contiguous and not restored.flags.writeable
        np.testing.assert_array_equal(restored, matrix)
