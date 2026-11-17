"""Fill a memory-mapped NumPy file and export verified tensor values."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    import_numpy_array,
    save_state_dict,
)


def main():
    torch.set_num_threads(1)
    expected = torch.arange(1 << 19, dtype=torch.int32).reshape(512, 1024)
    bias = torch.arange(8, dtype=torch.int32)
    materialization_limit = 1 << 20
    assert expected.nbytes > materialization_limit

    with TemporaryDirectory(prefix="torcharchive-numpy-array-") as directory:
        directory = Path(directory)
        source = directory / "model.tza"
        damaged = directory / "damaged.tza"
        scratch = directory / "arena.npy"
        published = directory / "weight.npy"
        imported = directory / "restored.tza"
        save_state_dict({"weight": expected, "bias": bias}, source)
        shutil.copyfile(source, damaged)

        with ArchiveReader(source) as reader, damaged.open("r+b") as file:
            info = reader.info("weight")
            tail = info.offset + info.nbytes - 1
            file.seek(tail)
            last = file.read(1)
            file.seek(tail)
            file.write(bytes([last[0] ^ 1]))

        arena = np.lib.format.open_memmap(
            scratch, mode="w+", shape=(514, 1024), dtype=np.int32
        )
        arena[0] = arena[-1] = -1
        output = arena[1:-1]
        bias_output = np.full(bias.shape, -1, dtype=np.int32)
        with ArchiveReader(damaged) as reader:
            try:
                reader.read_numpy_into("weight", output)
            except IntegrityError:
                pass
            else:
                raise AssertionError("Damaged payload passed verification")

        with ArchiveReader(
            source, max_tensor_bytes=materialization_limit
        ) as reader:
            try:
                reader.read("weight")
            except ArchiveError as error:
                assert "materialization limit" in str(error)
            else:
                raise AssertionError("Materialized tensor exceeded the limit")

            batch = {"bias": bias_output, "weight": output}
            assert reader.read_numpy_into_many(batch) is batch
            reader.export_numpy_array("weight", published)
        arena.flush()
        np.testing.assert_array_equal(output, expected.numpy())
        np.testing.assert_array_equal(bias_output, bias.numpy())
        assert (arena[0] == -1).all() and (arena[-1] == -1).all()

        with ArchiveReader(damaged) as reader:
            try:
                reader.export_numpy_array("weight", published)
            except IntegrityError:
                pass
            else:
                raise AssertionError(
                    "Damaged archive replaced a published file"
                )
        restored = np.load(published, mmap_mode="r", allow_pickle=False)
        np.testing.assert_array_equal(restored, expected.numpy())
        import_numpy_array(
            published, imported, "weight", expected_sha256=info.sha256
        )
        with ArchiveReader(imported) as reader:
            assert reader.info("weight").sha256 == info.sha256
            torch.testing.assert_close(
                reader["weight"], expected, atol=0, rtol=0
            )
        print(
            json.dumps(
                {
                    "tensor_bytes": expected.nbytes,
                    "batch_destination_bytes": expected.nbytes + bias.nbytes,
                    "materialization_limit_bytes": materialization_limit,
                    "array_file_bytes": published.stat().st_size,
                    "mapped_arena_bytes": arena.nbytes,
                    "mapped_buffer_refilled_after_digest_failure": True,
                    "published_array_preserved_on_failed_export": True,
                    "reimported_tensor_matches_archive": True,
                    "neighboring_rows_preserved": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )
        del restored, output, arena


if __name__ == "__main__":
    main()
