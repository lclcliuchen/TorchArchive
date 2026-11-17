"""Repack selected weights from one native pipe frame using a trusted index."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import torch

from torcharchive import (
    ArchiveReader,
    export_archive_index,
    repack_archive_stream,
    save_state_dict,
)


def main():
    torch.set_num_threads(1)
    weights = torch.arange(128, dtype=torch.float32).reshape(16, 8)
    other = torch.ones(1 << 20, dtype=torch.uint8)
    following = b"next application record"
    with TemporaryDirectory(
        prefix="torcharchive-forward-selection-"
    ) as directory:
        directory = Path(directory)
        native, index = directory / "source.tza", directory / "source.index"
        name = "encoder.weight"
        save_state_dict({"unused": other, name: weights}, native)
        trusted = export_archive_index(native, index)
        digest = hashlib.sha256()
        with native.open("rb") as checkpoint:
            for block in iter(lambda: checkpoint.read(65536), b""):
                digest.update(block)
        wire_sha256 = digest.hexdigest()
        read_fd, write_fd = os.pipe()
        failures = []

        def send():
            try:
                with (
                    os.fdopen(write_fd, "wb") as pipe,
                    native.open("rb") as original,
                ):
                    for block in iter(lambda: original.read(32768), b""):
                        pipe.write(block)
                    pipe.write(following)
            except OSError as error:
                failures.append(error)

        sender = Thread(target=send)
        sender.start()
        result = io.BytesIO()
        try:
            with os.fdopen(read_fd, "rb") as pipe:
                assert not pipe.seekable()
                repack_archive_stream(
                    pipe,
                    index,
                    result,
                    names=name,
                    expected_index_sha256=trusted,
                    expected_archive_sha256=wire_sha256,
                    max_archive_bytes=native.stat().st_size,
                )
                assert pipe.read(len(following)) == following
        finally:
            sender.join(timeout=5)
        assert not sender.is_alive() and not failures
        frame_size = result.tell()
        result.seek(0)
        with ArchiveReader.from_file(result) as archive:
            assert list(archive) == [name] and archive[name].equal(weights)
        print(
            json.dumps(
                {
                    "source_frame_bytes": native.stat().st_size,
                    "index_snapshot_bytes": index.stat().st_size,
                    "selected_frame_bytes": frame_size,
                    "selected_payload_bytes": weights.nbytes,
                    "following_record_retained": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
