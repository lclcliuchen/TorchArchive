"""Protect an existing archive, rotate its key, and verify failed replacement."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    repack_archive,
    save_state_dict,
)


def main():
    torch.set_num_threads(1)
    weights = {
        "embedding": torch.arange(8192, dtype=torch.float32).reshape(256, 32),
        "scale": torch.linspace(0, 1, 32),
    }
    old_key = os.urandom(32)
    new_key = os.urandom(32)

    with TemporaryDirectory(prefix="torcharchive-encrypted-") as directory:
        plain, protected, rotated = (
            Path(directory) / name
            for name in ("plain.tza", "protected.tze", "rotated.tze")
        )
        save_state_dict(weights, plain)
        elapsed = perf_counter()
        repack_archive(plain, protected, destination_encryption_key=old_key)
        repack_archive(
            protected,
            rotated,
            source_encryption_key=old_key,
            destination_encryption_key=new_key,
        )
        protect_and_rotate_ms = (perf_counter() - elapsed) * 1000

        incumbent = protected.read_bytes()
        try:
            repack_archive(rotated, protected, source_encryption_key=old_key)
        except IntegrityError as error:
            assert "authentication" in str(error)
        else:
            raise AssertionError(
                "the previous key must not open the rotated archive"
            )
        assert protected.read_bytes() == incumbent

        with (
            ArchiveReader(plain) as original,
            ArchiveReader(protected, encryption_key=old_key) as before,
            ArchiveReader(rotated, encryption_key=new_key) as after,
        ):
            original.verify()
            before.verify()
            after.verify()
            for name, expected in weights.items():
                assert (
                    original.info(name).sha256
                    == before.info(name).sha256
                    == after.info(name).sha256
                )
                torch.testing.assert_close(
                    before[name], expected, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    after[name], expected, rtol=0, atol=0
                )

        print(
            json.dumps(
                {
                    "plain_archive_bytes": plain.stat().st_size,
                    "protected_archive_bytes": protected.stat().st_size,
                    "rotated_archive_bytes": rotated.stat().st_size,
                    "encryption_overhead_bytes": protected.stat().st_size
                    - plain.stat().st_size,
                    "protect_and_rotate_ms": round(protect_and_rotate_ms, 3),
                    "math_threads": torch.get_num_threads(),
                    "tensor_digests_and_values_match": True,
                    "wrong_key_preserves_previous_archives": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
