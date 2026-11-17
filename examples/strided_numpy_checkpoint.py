"""Store a strided, endian-typed memory map through the NumPy writer."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from torcharchive import ArchiveReader, ArchiveWriter, IntegrityError


def main():
    with TemporaryDirectory(prefix="torcharchive-strided-numpy-") as directory:
        directory = Path(directory)
        source = np.lib.format.open_memmap(
            directory / "features.npy",
            mode="w+",
            shape=(1024, 512),
            dtype=">f4",
        )
        for start in range(0, len(source), 32):
            rows = np.arange(start, start + 32, dtype=np.float32)[:, None]
            columns = np.arange(source.shape[1], dtype=np.float32)
            source[start : start + 32] = rows / 4 + columns
        source.flush()
        selected = source[::-1, ::-1].T
        assert selected.nbytes == 2 << 20 and not selected.flags.c_contiguous

        archive_path = directory / "features.tza"
        with ArchiveWriter(archive_path, compression="zlib") as archive:
            info = archive.add_numpy("features", selected)
        incumbent = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        try:
            with ArchiveWriter(archive_path) as archive:
                archive.add_numpy(
                    "features", selected, expected_sha256="0" * 64
                )
        except IntegrityError as error:
            assert "SHA-256 verification failed" in str(error)
        else:
            raise AssertionError("Incorrect digest passed verification")
        assert (
            hashlib.sha256(archive_path.read_bytes()).hexdigest() == incumbent
        )

        destination = np.lib.format.open_memmap(
            directory / "restored.npy",
            mode="w+",
            shape=selected.shape,
            dtype="<f4",
        )
        with ArchiveReader(archive_path, max_tensor_bytes=1 << 20) as archive:
            archive.read_numpy_into("features", destination)
        np.testing.assert_array_equal(destination, selected)
        print(
            json.dumps(
                {
                    "payload_bytes": info.nbytes,
                    "stored_bytes": info.stored_nbytes,
                    "scalar_dtype": info.dtype,
                    "source_dtype": selected.dtype.str,
                    "source_strides": list(selected.strides),
                    "logical_order_preserved": True,
                    "digest_failure_preserved_previous_archive": True,
                },
                indent=2,
            )
        )
        del destination, selected, source


if __name__ == "__main__":
    main()
