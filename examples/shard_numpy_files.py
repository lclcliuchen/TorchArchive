"""Pack NumPy files in different layouts directly into native shards."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    import_numpy_shards,
)


def main():
    torch.set_num_threads(1)
    matrix = np.asfortranarray(np.arange(524288, dtype=">f4").reshape(8192, 64))
    accumulator = np.zeros((1024, 128), dtype=np.int32)
    accumulator[-16:] = np.arange(128, dtype=np.int32)
    assert matrix.flags.f_contiguous and not matrix.flags.c_contiguous
    with TemporaryDirectory(prefix="torcharchive-array-shards-") as scratch:
        root = Path(scratch)
        weight_file = root / "encoder.npy"
        history_file = root / "history.npy"
        manifest = root / "model.tzm"
        np.save(weight_file, matrix, allow_pickle=False)
        np.save(history_file, accumulator, allow_pickle=False)
        sources = {
            "encoder.weight": weight_file,
            "optimizer.accumulator": history_file,
        }
        digest = hashlib.sha256(
            matrix.astype("<f4").tobytes(order="C")
        ).hexdigest()
        options = {
            "max_shard_bytes": matrix.nbytes,
            "compression": "zlib",
            "tensor_compression": {"encoder.weight": "raw"},
        }
        import_numpy_shards(
            sources,
            manifest,
            expected_sha256={"encoder.weight": digest},
            **options,
        )
        with ShardedArchiveReader(manifest) as model:
            assert list(model) == list(sources)
            mapped = model.map_numpy("encoder.weight")
            np.testing.assert_array_equal(mapped, matrix)
            assert mapped.flags.c_contiguous and not mapped.flags.writeable
            np.testing.assert_array_equal(
                model["optimizer.accumulator"].numpy(), accumulator
            )
            assert model.info("encoder.weight").sha256 == digest
            first, second = model.shard_files
        with ArchiveReader(first) as archive:
            assert archive.info("encoder.weight").codec == "raw"
        with ArchiveReader(second) as archive:
            assert archive.info("optimizer.accumulator").codec == "zlib"

        failing = root / "bad-digest.tzm"
        try:
            import_numpy_shards(
                sources,
                failing,
                expected_sha256={"encoder.weight": "0" * 64},
                **options,
            )
        except IntegrityError as error:
            assert "SHA-256 verification failed" in str(error)
        else:
            raise AssertionError("Expected mismatched source digest to fail")
        assert not failing.exists()
        assert len(list(root.glob(".torcharchive-shards-*"))) == 1
        print(
            json.dumps(
                {
                    "source_fortran_numpy_file_bytes": weight_file.stat().st_size,
                    "source_c_order_numpy_file_bytes": history_file.stat().st_size,
                    "published_shard_bytes": [
                        first.stat().st_size,
                        second.stat().st_size,
                    ],
                    "canonical_weight_sha256": digest,
                    "output_values_match": True,
                    "verified_raw_weight_stays_mappable": True,
                    "bad_digest_removed_unpublished_shards": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
