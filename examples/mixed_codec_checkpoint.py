"""Keep frequently read weights mappable and compress inactive state."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from torcharchive import (
    ArchiveReader,
    ArchiveWriter,
    export_archive_index,
    repack_archive,
    repack_archive_stream,
)

TENSORS = ("encoder.weight", "optimizer.accumulator")


def describe(path):
    with ArchiveReader(path) as archive:
        archive.verify()
        return {
            "archive_bytes": path.stat().st_size,
            "index_sha256": archive.index_sha256,
            "entries": {
                name: {
                    "codec": info.codec,
                    "stored_bytes": info.stored_nbytes,
                    "logical_bytes": info.nbytes,
                    "sha256": info.sha256,
                }
                for name in archive
                for info in (archive.info(name),)
            },
        }


def main():
    torch.set_num_threads(1)
    torch.manual_seed(718)
    weights = torch.randn(2048, 128)
    history = torch.zeros_like(weights)
    history[-16:].fill_(1)
    with TemporaryDirectory(prefix="torcharchive-mixed-codecs-") as scratch:
        root = Path(scratch)
        source = root / "source.tza"
        all_raw = root / "raw.tza"
        retained = root / "retained.tza"
        streamed = root / "streamed.tza"
        source_index = root / "source.index"
        with ArchiveWriter(source, compression="zlib") as writer:
            writer.add("encoder.weight", weights, compression="raw")
            writer.add("optimizer.accumulator", history)
            writer.add("training.step", torch.tensor(24))

        repack_archive(source, all_raw, names=TENSORS)
        start = perf_counter()
        repack_archive(source, retained, names=TENSORS, compression="preserve")
        retained_seconds = perf_counter() - start
        expected_index = export_archive_index(source, source_index)
        with source.open("rb") as stream, streamed.open("wb") as output:
            repack_archive_stream(
                stream,
                source_index,
                output,
                names=TENSORS,
                compression="preserve",
                expected_index_sha256=expected_index,
                length=source.stat().st_size,
            )
        assert retained.read_bytes() == streamed.read_bytes()
        with ArchiveReader(retained) as archive:
            mapped = archive.map_numpy("encoder.weight")
            assert not mapped.flags.writeable
            np.testing.assert_array_equal(mapped, weights.numpy())
            assert archive["optimizer.accumulator"].equal(history)

        start = perf_counter()
        with (
            ArchiveReader(source) as reader,
            ArchiveWriter(root / "reencoded.tza") as writer,
        ):
            for name in TENSORS:
                info = reader.info(name)
                writer.add_bytes(
                    name,
                    info.dtype,
                    info.shape,
                    reader.iter_bytes(name, verify=False),
                    expected_sha256=info.sha256,
                    compression=info.codec,
                )
        reencoded_seconds = perf_counter() - start
        assert retained.read_bytes() == (root / "reencoded.tza").read_bytes()
        descriptions = {"raw": describe(all_raw), "mixed": describe(retained)}
        for name in TENSORS:
            assert (
                descriptions["raw"]["entries"][name]["sha256"]
                == descriptions["mixed"]["entries"][name]["sha256"]
            )
        print(
            json.dumps(
                {
                    **descriptions,
                    "retained_seconds": retained_seconds,
                    "reencode_matching_codecs_seconds": reencoded_seconds,
                    "file_and_stream_are_identical": True,
                    "raw_weights_remain_mappable": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
