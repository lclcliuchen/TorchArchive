"""Publish a sharded model from a native pipe and restore shared weights."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from _pipe_input import source_pipe

from torcharchive import (
    ArchiveWriter,
    IntegrityError,
    ShardedArchiveReader,
    export_archive_index,
    split_archive,
    split_archive_stream,
)


class TiedDecoder(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.embedding = torch.nn.Embedding(4096, 64, device=device)
        self.norm = torch.nn.LayerNorm(64, device=device)
        self.decoder = torch.nn.Linear(64, 4096, bias=False, device=device)
        self.decoder.weight = self.embedding.weight

    def forward(self, tokens):
        return self.decoder(self.norm(self.embedding(tokens)))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(381)
    model = TiedDecoder("cpu").eval()
    state = model.state_dict()
    budget = state["embedding.weight"].nbytes
    probes = torch.tensor([[6, 18, 23], [43, 42, 41]])
    with (
        TemporaryDirectory(prefix="torcharchive-shard-pipe-") as scratch,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        root = Path(scratch)
        source = root / "source.tza"
        index = root / "source.index"
        forward = root / "from-pipe.tzm"
        direct = root / "from-file.tzm"
        options = {
            "names": list(state),
            "max_shard_bytes": budget,
            "compression": "preserve",
        }
        with ArchiveWriter(source, state_metadata=state._metadata) as writer:
            writer.add(
                "optimizer.history", torch.zeros(2 * budget, dtype=torch.uint8)
            )
            for name, value in state.items():
                writer.add(
                    name,
                    value,
                    compression="zlib" if name == "decoder.weight" else "raw",
                )
        anchor = export_archive_index(source, index)
        wire = source.read_bytes()
        source_pin = {
            "expected_index_sha256": anchor,
            "expected_archive_sha256": hashlib.sha256(wire).hexdigest(),
            "length": len(wire),
        }
        split_archive(source, direct, **options)
        with source_pipe(pool, source) as stream:
            split_archive_stream(
                stream, index, forward, **source_pin, **options
            )
        from_pipe = json.loads(forward.read_bytes())
        from_file = json.loads(direct.read_bytes())
        directories = [item.pop("directory") for item in (from_pipe, from_file)]
        assert directories[0] != directories[1] and from_pipe == from_file

        fresh = TiedDecoder("meta").eval()
        with ShardedArchiveReader(forward) as shards:
            assert len(shards.shard_files) == 3
            assert list(shards) == list(state)
            assert (
                shards.info("embedding.weight").shard
                != shards.info("decoder.weight").shard
            )
            shards.load_into_module(fresh, device="cpu")
            shard_sizes = [path.stat().st_size for path in shards.shard_files]
        assert fresh.embedding.weight is fresh.decoder.weight
        with torch.inference_mode():
            torch.testing.assert_close(
                fresh(probes), model(probes), rtol=0, atol=0
            )

        broken = root / "bad-trailer.tza"
        broken.write_bytes(wire[:-1] + bytes((wire[-1] ^ 1,)))
        failed = root / "failed.tzm"
        with source_pipe(pool, broken) as stream:
            try:
                split_archive_stream(
                    stream, index, failed, **source_pin, **options
                )
            except IntegrityError as error:
                assert "footer differs" in str(error)
            else:
                raise AssertionError(
                    "Expected the altered source trailer to fail"
                )
        assert not failed.exists()
        assert sorted(
            path.name for path in root.glob(".torcharchive-shards-*")
        ) == sorted(directories)
        print(
            json.dumps(
                {
                    "input_frame_bytes": len(wire),
                    "index_snapshot_bytes": index.stat().st_size,
                    "skipped_training_tensor_bytes": 2 * budget,
                    "verified_shard_file_bytes": shard_sizes,
                    "manifest_bytes": forward.stat().st_size,
                    "shard_byte_budget": budget,
                    "exact_manifest_member_digests": True,
                    "tied_weights_across_shards": True,
                    "predictions_match": True,
                    "altered_trailer_left_no_generation": True,
                    "following_record_retained": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
