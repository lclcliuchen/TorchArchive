"""Hydrate a tied CPU model from private maps of verified checkpoint weights."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from torcharchive import (
    ArchiveReader,
    ShardedArchiveReader,
    save_state_dict,
    split_archive,
)


class TiedEmbedding(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.embedding = torch.nn.Embedding(73, 17, device=device)
        self.output = torch.nn.Linear(17, 73, bias=False, device=device)
        self.output.weight = self.embedding.weight
        self.register_buffer(
            "bias", torch.arange(73, device=device, dtype=torch.float32)
        )

    def forward(self, indices):
        return self.output(self.embedding(indices)) + self.bias


def main():
    torch.set_num_threads(1)
    torch.manual_seed(14)
    model = TiedEmbedding().eval()
    sample = torch.tensor([1, 22, 8, 72])
    expected = model(sample).detach()
    with TemporaryDirectory(prefix="torcharchive-mapped-torch-") as directory:
        base = Path(directory)
        source, manifest = base / "model.tza", base / "model.tzm"
        save_state_dict(model.state_dict(), source)
        width = model.embedding.weight.nbytes
        split_archive(source, manifest, max_shard_bytes=width)

        trials = (
            (ArchiveReader, source, {"max_mapping_bytes": 1 << 17}),
            (
                ShardedArchiveReader,
                manifest,
                {"max_shard_mapping_bytes": 1 << 17},
            ),
        )
        for reader_type, path, mapping_limit in trials:
            model_on_meta = TiedEmbedding("meta").eval()
            with reader_type(path, max_tensor_bytes=1) as checkpoint:
                if isinstance(checkpoint, ShardedArchiveReader):
                    paths = checkpoint.shard_files
                else:
                    paths = (source,)
                hashes = [
                    hashlib.sha256(file.read_bytes()).hexdigest()
                    for file in paths
                ]
                checkpoint.hydrate_mapped_module(model_on_meta, **mapping_limit)
            assert model_on_meta.embedding.weight is model_on_meta.output.weight
            assert model_on_meta(sample).detach().equal(expected)
            with torch.no_grad():
                model_on_meta.bias.fill_(7)
                model_on_meta.embedding.weight.add_(1)
            assert [
                hashlib.sha256(file.read_bytes()).hexdigest() for file in paths
            ] == hashes
            del model_on_meta
        print(
            json.dumps(
                {
                    "ordinary_and_sharded_checkpoints": len(trials),
                    "predictions_and_tied_identity_verified": True,
                    "mapped_mutations_are_private": True,
                    "one_shared_parameter_bytes": width,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
