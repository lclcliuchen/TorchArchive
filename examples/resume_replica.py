"""Resume an interrupted archive replica and reuse blocks on the next revision."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from torcharchive import (
    ArchiveReader,
    ArchiveReplicationCancelled,
    build_replica_manifest,
    plan_archive_replica,
    replicate_archive,
    save_state_dict,
)

CHUNK_BYTES = 4096


class StopAfterPrefix:
    def __init__(self, directory, threshold):
        self.directory = directory
        self.threshold = threshold

    def is_set(self):
        return any(
            path.stat().st_size >= self.threshold
            for path in self.directory.glob(".torcharchive-replica-*.part")
        )


def main():
    torch.set_num_threads(1)
    values = torch.arange(1 << 17, dtype=torch.uint8)
    with TemporaryDirectory(prefix="torcharchive-replica-") as directory:
        scratch = Path(directory)
        source, manifest, destination = (
            scratch / name
            for name in ("source.tza", "source.replica", "output.tza")
        )
        save_state_dict({"weights": values}, source)
        save_state_dict({"previous": torch.tensor(3)}, destination)
        incumbent = destination.read_bytes()
        pin = build_replica_manifest(source, manifest, chunk_bytes=CHUNK_BYTES)

        prefix_bytes = 3 * CHUNK_BYTES
        try:
            replicate_archive(
                source,
                destination,
                manifest,
                expected_manifest_sha256=pin,
                cancel=StopAfterPrefix(scratch, prefix_bytes),
            )
        except ArchiveReplicationCancelled:
            assert destination.read_bytes() == incumbent
        else:
            raise AssertionError("the prefix stop must interrupt the transfer")

        resume_plan = plan_archive_replica(
            destination, manifest, expected_manifest_sha256=pin
        )
        resumed = replicate_archive(
            source, destination, manifest, expected_manifest_sha256=pin
        )
        assert resumed.reused_bytes == prefix_bytes == resume_plan.staged_bytes
        assert resumed.transferred_bytes == resume_plan.remaining_bytes
        assert resumed.transferred_bytes + resumed.reused_bytes == resumed.size
        assert destination.read_bytes() == source.read_bytes()

        values[4 * CHUNK_BYTES + 23] ^= 1
        save_state_dict({"weights": values}, source)
        pin = build_replica_manifest(source, manifest, chunk_bytes=CHUNK_BYTES)
        update_plan = plan_archive_replica(
            destination,
            manifest,
            expected_manifest_sha256=pin,
            reuse_destination=True,
        )
        updated = replicate_archive(
            source,
            destination,
            manifest,
            expected_manifest_sha256=pin,
            reuse_destination=True,
        )
        assert updated.reused_bytes == update_plan.destination_bytes > 0
        assert updated.transferred_bytes == update_plan.remaining_bytes
        assert 0 < updated.transferred_bytes < updated.size
        assert destination.read_bytes() == source.read_bytes()
        assert not list(scratch.glob(".torcharchive-replica-*.part"))
        with ArchiveReader(destination) as archive:
            torch.testing.assert_close(
                archive.read("weights"), values, rtol=0, atol=0
            )

        print(
            json.dumps(
                {
                    "before_resume": asdict(resume_plan),
                    "after_interruption": asdict(resumed),
                    "before_refresh": asdict(update_plan),
                    "after_revision_change": asdict(updated),
                    "previous_output_preserved_on_cancel": True,
                    "replica_bytes_and_weights_match": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
