"""Run an inference calculation from verified read-only array views."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tensorizer import (
    ArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    save_state_dict,
    split_archive,
)


def main():
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="tensorizer-mapped-numpy-") as directory:
        directory = Path(directory)
        native = directory / "model.tza"
        manifest = directory / "model.tzm"
        broken = directory / "corrupt.tza"
        weight = torch.arange(512, dtype=torch.float32).reshape(8, 64) / 512
        bias = torch.arange(8, dtype=torch.float32)
        features = torch.arange(128, dtype=torch.float32).reshape(2, 64) / 128
        expected = features @ weight.T + bias
        names = ("weight", "bias")
        save_state_dict(
            {"weight": weight, "bias": bias, "unused": torch.ones(2048)}, native
        )
        with ArchiveReader(native, max_tensor_bytes=1) as reader:
            offset = reader.info("weight").offset
            views = reader.map_numpy_many(names, max_mapping_bytes=1 << 16)
        assert all(not view.flags.writeable for view in views.values())
        predicted = features.numpy() @ views["weight"].T + views["bias"]
        np.testing.assert_allclose(predicted, expected.numpy(), rtol=1e-6)

        split_archive(native, manifest, names=names, max_shard_bytes=2048)
        with ShardedArchiveReader(manifest, max_tensor_bytes=1) as shards:
            shard_views = shards.map_numpy_many(
                names, max_shard_mapping_bytes=1 << 16
            )
            assert len(shards.shard_files) == 2
        np.testing.assert_allclose(
            features.numpy() @ shard_views["weight"].T + shard_views["bias"],
            expected.numpy(),
            rtol=1e-6,
        )

        modified = bytearray(native.read_bytes())
        modified[offset] ^= 1
        broken.write_bytes(modified)
        with ArchiveReader(broken) as reader:
            try:
                reader.map_numpy_many(names)
            except IntegrityError:
                pass
            else:
                raise AssertionError("Invalid payload was mapped")
        print(
            json.dumps(
                {
                    "one_file_views": len(views),
                    "verified_shard_views": len(shard_views),
                    "selected_payload_bytes": weight.nbytes + bias.nbytes,
                    "read_only": True,
                    "inference_matches": True,
                    "corrupt_tensor_rejected": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
