"""Fill a reusable CPU arena and compare rollback and direct-load settings."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)


def main():
    torch.set_num_threads(1)
    expected = torch.linspace(-1.0, 1.0, 1 << 20, dtype=torch.float32)
    arena = torch.full((expected.numel() + 2,), -1.0)
    destination = arena[1:-1]
    pointer = destination.data_ptr()
    rollback_budget = 2 * expected.nbytes

    with TemporaryDirectory(prefix="torcharchive-preallocated-") as directory:
        scratch = Path(directory)
        source = scratch / "weights.tza"
        journal_dir = scratch / "journals"
        journal_dir.mkdir()
        save_state_dict({"weight": expected}, source)

        with ArchiveReader(source, max_tensor_bytes=1) as archive:
            try:
                archive.read_into(
                    "weight",
                    destination,
                    journal_dir=journal_dir,
                    max_journal_bytes=rollback_budget - 1,
                )
            except ArchiveError as error:
                assert "journal bytes" in str(error)
            else:
                raise AssertionError(
                    "the journal limit must be checked before writing"
                )
            assert torch.all(arena == -1)

            start = perf_counter()
            archive.read_into(
                "weight",
                destination,
                journal_dir=journal_dir,
                max_journal_bytes=rollback_budget,
            )
            rollback_ms = (perf_counter() - start) * 1000
            assert torch.equal(destination, expected)
            last = archive.info("weight").offset + expected.nbytes - 1

        damaged = source.with_name("damaged.tza")
        shutil.copyfile(source, damaged)
        with damaged.open("r+b") as file:
            file.seek(last)
            previous = file.read(1)
            file.seek(last)
            file.write(bytes((previous[0] ^ 1,)))

        with ArchiveReader(damaged) as archive:
            try:
                archive.read_into("weight", destination, transactional=False)
            except IntegrityError as error:
                assert "SHA-256" in str(error)
            else:
                raise AssertionError(
                    "direct loads still check the tensor digest"
                )

        with ArchiveReader(source, max_tensor_bytes=1) as archive:
            start = perf_counter()
            archive.read_into(
                "weight", destination, transactional=False, max_journal_bytes=0
            )
            direct_ms = (perf_counter() - start) * 1000

        half = torch.empty_like(expected, dtype=torch.float16)
        half_budget = 2 * half.nbytes
        with ArchiveReader(source, max_tensor_bytes=1) as archive:
            archive.read_into(
                "weight",
                half,
                dtype_policy="floating",
                journal_dir=journal_dir,
                max_journal_bytes=half_budget,
            )
        torch.testing.assert_close(
            half, expected.to(torch.float16), rtol=0, atol=0
        )

        assert destination.data_ptr() == pointer
        assert torch.equal(destination, expected)
        assert arena[0].item() == arena[-1].item() == -1
        assert not list(journal_dir.iterdir())
        print(
            json.dumps(
                {
                    "archive_bytes": source.stat().st_size,
                    "payload_bytes": expected.nbytes,
                    "rollback_journal_budget_bytes": rollback_budget,
                    "direct_journal_budget_bytes": 0,
                    "float16_destination_bytes": half.nbytes,
                    "float16_journal_budget_bytes": half_budget,
                    "transactional_read_ms": round(rollback_ms, 3),
                    "direct_read_ms": round(direct_ms, 3),
                    "math_threads": torch.get_num_threads(),
                    "destination_storage_reused": True,
                    "budget_failure_and_digest_failure_checked": True,
                    "healthy_retry_matches": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
