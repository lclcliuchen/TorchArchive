"""Append independent checkpoints to a binary file and restore them by range."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from torcharchive import ArchiveError, ArchiveReader, ArchiveWriter


def _append(file, model):
    state = model.state_dict()
    start = file.tell()
    with ArchiveWriter.append_to(
        file, compression="zlib", state_metadata=state._metadata
    ) as archive:
        for name, weight in state.items():
            archive.add(name, weight)
    return start, file.tell() - start


def main():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    model = torch.nn.Linear(8, 4)
    sample = torch.arange(8, dtype=torch.float32) / 8
    previous = model(sample).detach()
    with TemporaryDirectory(prefix="torcharchive-embedded-") as directory:
        path = Path(directory) / "checkpoints.data"
        with path.open("w+b") as file:
            prefix = b"two CPU checkpoints\n"
            file.write(prefix)
            first = _append(file, model)
            with torch.no_grad():
                model.bias.add_(0.5)
            latest = model(sample).detach()
            last = _append(file, model)
            before_fault = file.tell()

            try:
                with ArchiveWriter.append_to(file) as archive:
                    archive.add_bytes("incomplete", "uint8", (8,), (b"abc",))
            except ArchiveError as error:
                assert "declared size" in str(error)
            else:
                raise AssertionError(
                    "Incomplete checkpoint unexpectedly finalized"
                )
            assert file.tell() == before_fault

            trailer = b"end of container\n"
            file.write(trailer)
            combined_bytes = file.tell()
            file.seek(4)
            for (offset, length), expected in (
                (last, latest),
                (first, previous),
            ):
                restored = torch.nn.Linear(8, 4)
                with ArchiveReader.from_file(
                    file, offset=offset, length=length
                ) as archive:
                    archive.load_into_module(restored)
                assert not file.closed and file.tell() == 4
                torch.testing.assert_close(
                    restored(sample), expected, rtol=0, atol=0
                )
            assert path.stat().st_size == combined_bytes
            assert combined_bytes == len(prefix) + first[1] + last[1] + len(
                trailer
            )
        print(
            json.dumps(
                {
                    "container_bytes": combined_bytes,
                    "archive_offsets": [first[0], last[0]],
                    "archive_lengths": [first[1], last[1]],
                    "borrowed_cursor_restored": True,
                    "failed_append_removed": True,
                    "both_forward_results_match": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
