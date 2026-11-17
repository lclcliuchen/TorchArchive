"""Restore several slices of a shared CPU arena and retry after shard damage."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    save_state_dict,
    split_archive,
)


def main():
    torch.set_num_threads(1)
    first = torch.linspace(-1, 1, steps=4096).reshape(64, 64)
    second = torch.linspace(-0.5, 0.5, steps=2048).reshape(32, 64)
    archive_values = {"encoder": first, "head": second}
    arena = torch.full(
        (first.numel() + second.numel() + 2,), -9, dtype=torch.float16
    )
    outputs = {
        "encoder": arena[1 : 1 + first.numel()].reshape(first.shape),
        "head": arena[-1 - second.numel() : -1].reshape(second.shape),
    }
    addresses = {name: value.data_ptr() for name, value in outputs.items()}
    reference = {name: value.half() for name, value in archive_values.items()}
    destination_bytes = sum(value.nbytes for value in outputs.values())

    with TemporaryDirectory(prefix="torcharchive-batch-restore-") as directory:
        workspace = Path(directory)
        path = workspace / "weights.tza"
        manifest = workspace / "weights.tzm"
        scratch = workspace / "journal"
        scratch.mkdir()
        save_state_dict(archive_values, path)
        split_archive(path, manifest, max_shard_bytes=first.nbytes)
        options = {
            "dtype_policy": "floating",
            "journal_dir": scratch,
            "max_journal_bytes": 2 * destination_bytes,
        }

        with ShardedArchiveReader(manifest, max_tensor_bytes=1) as reader:
            shards = reader.shard_files
            assert len(shards) == 2
            reader.read_into_many(outputs, **options)
        assert all(
            torch.equal(outputs[name], value)
            for name, value in reference.items()
        )

        with ArchiveReader(shards[-1]) as shard:
            head = shard.info("head")
        with shards[-1].open("r+b") as shard:
            offset = head.offset + head.stored_nbytes - 1
            shard.seek(offset)
            saved = shard.read(1)
            shard.seek(offset)
            shard.write(bytes((saved[0] ^ 1,)))

        arena[1:-1].fill_(-7)
        with ShardedArchiveReader(manifest, max_tensor_bytes=1) as reader:
            try:
                reader.read_into_many(outputs, **options)
            except IntegrityError:
                assert torch.all(arena[1:-1] == -7)
            else:
                raise AssertionError("The damaged shard must stop the batch")

        with ArchiveReader(path, max_tensor_bytes=1) as original:
            original.read_into_many(
                outputs,
                dtype_policy="floating",
                journal_dir=scratch,
                max_journal_bytes=destination_bytes,
                stage_payloads=False,
            )
            assert all(
                torch.equal(outputs[name], value)
                for name, value in reference.items()
            )
            arena[1:-1].fill_(0)
            original.read_into_many(
                outputs,
                transactional=False,
                dtype_policy="floating",
                max_journal_bytes=0,
            )
        assert all(
            torch.equal(outputs[name], value)
            for name, value in reference.items()
        )
        assert all(
            value.data_ptr() == addresses[name]
            for name, value in outputs.items()
        )
        assert arena[0].item() == arena[-1].item() == -9
        assert not list(scratch.iterdir())
        print(
            json.dumps(
                {
                    "shard_count": len(shards),
                    "selected_payload_bytes": sum(
                        value.nbytes for value in archive_values.values()
                    ),
                    "destination_bytes": destination_bytes,
                    "staged_journal_budget_bytes": 2 * destination_bytes,
                    "replay_journal_budget_bytes": destination_bytes,
                    "direct_journal_budget_bytes": 0,
                    "math_threads": torch.get_num_threads(),
                    "shared_arena_retained": True,
                    "damaged_late_shard_left_buffers_unchanged": True,
                    "native_retry_matches": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
