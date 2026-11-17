"""Save a model directly as mixed-codec native shards and check the restore."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from shard_from_pipe import TiedDecoder

from torcharchive import (
    ShardedArchiveReader,
    save_sharded_state_dict,
    save_state_dict,
    split_archive,
)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(177)
    model = TiedDecoder("cpu").eval()
    state = model.state_dict()
    raw_weights = {
        "embedding.weight": "raw",
        "decoder.weight": "raw",
    }
    budget = state["embedding.weight"].nbytes
    with TemporaryDirectory(prefix="torcharchive-direct-shards-") as scratch:
        root = Path(scratch)
        single = root / "intermediate.tza"
        separate = root / "from-intermediate.tzm"
        direct = root / "direct.tzm"
        started = perf_counter()
        save_state_dict(
            state, single, compression="zlib", tensor_compression=raw_weights
        )
        split_archive(
            single, separate, max_shard_bytes=budget, compression="preserve"
        )
        intermediate_seconds = perf_counter() - started

        started = perf_counter()
        save_sharded_state_dict(
            state,
            direct,
            max_shard_bytes=budget,
            compression="zlib",
            tensor_compression=raw_weights,
        )
        direct_seconds = perf_counter() - started
        first, second = [
            json.loads(path.read_bytes()) for path in (separate, direct)
        ]
        assert (
            first.pop("directory") != second.pop("directory")
            and first == second
        )

        tokens = torch.tensor([1, 5, 1024, 45])
        restored = TiedDecoder("meta").eval()
        with ShardedArchiveReader(direct) as reader:
            mapped = reader.map_state_dict("embedding.weight")[
                "embedding.weight"
            ]
            assert mapped.equal(model.embedding.weight)
            reader.load_into_module(restored, device="cpu")
            assert len(reader.shard_files) == 3
            shard_bytes = [file.stat().st_size for file in reader.shard_files]
        assert restored.embedding.weight is restored.decoder.weight
        with torch.inference_mode():
            torch.testing.assert_close(
                restored(tokens), model(tokens), rtol=0, atol=0
            )
        print(
            json.dumps(
                {
                    "logical_shard_budget_bytes": budget,
                    "avoided_intermediate_bytes": single.stat().st_size,
                    "published_independent_shard_bytes": shard_bytes,
                    "direct_seconds": direct_seconds,
                    "write_then_split_seconds": intermediate_seconds,
                    "identical_verified_shard_digests": True,
                    "readable_raw_weight_mapping": True,
                    "cross_shard_parameter_identity": True,
                    "predictions_match": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
