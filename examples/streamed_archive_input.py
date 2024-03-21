"""Receive two verified archive frames on an ordinary OS pipe."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import torch

from tensorizer import ArchiveReader, save_state_dict


def main():
    torch.set_num_threads(1)
    original = torch.arange(131_000, dtype=torch.int32)
    trailer = b"end of stream\n"
    with TemporaryDirectory(prefix="tensorizer-stream-input-") as directory:
        directory = Path(directory)
        paths = [directory / name for name in ("first.tza", "next.tza")]
        values = (original, original + 47)
        for path, tensor in zip(paths, values):
            save_state_dict({"weight": tensor}, path)
        sizes = [path.stat().st_size for path in paths]
        hashes = [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        ]
        read_end, write_end = os.pipe()
        failed = []

        def send():
            try:
                with os.fdopen(write_end, "wb") as sink:
                    for path in paths:
                        with path.open("rb") as source:
                            for block in iter(lambda: source.read(32768), b""):
                                sink.write(block)
                    sink.write(trailer)
            except OSError as error:
                failed.append(error)

        transfer = Thread(target=send)
        transfer.start()
        try:
            with os.fdopen(read_end, "rb") as received:
                assert not received.seekable()
                for size, digest, expected in zip(sizes, hashes, values):
                    with ArchiveReader.from_stream(
                        received,
                        length=size,
                        expected_archive_sha256=digest,
                        spool_dir=directory,
                    ) as archive:
                        assert archive["weight"].equal(expected)
                assert received.read(len(trailer)) == trailer
        finally:
            transfer.join(timeout=5)
        assert not transfer.is_alive() and not failed
        print(
            json.dumps(
                {
                    "archive_frame_bytes": sizes,
                    "wire_bytes": sum(sizes) + len(trailer),
                    "verified_frames": len(sizes),
                    "trailer_retained": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
