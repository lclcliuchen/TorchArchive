"""Measure verified embedding row reads at multiple HTTP page sizes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from measure_lazy_checkpoint import MAX_RANGE_BYTES, _serve_archive, _traffic

from torcharchive import (
    ArchiveReader,
    ArchiveWriter,
    TensorRowReader,
    build_row_index,
)

NAME = "embedding.weight"
DENSE_ROWS = range(250, 400)
SPARSE_ROWS = [4095, 0, 4096, 8191, 31, 32, 34, 0, 33, 4095]


def expected_page_bytes(rows, stride, page_bytes, total):
    pages = {
        page
        for row in rows
        for page in range(
            row * stride // page_bytes,
            ((row + 1) * stride - 1) // page_bytes + 1,
        )
    }
    return sum(min(page_bytes, total - page * page_bytes) for page in pages)


def measure(lookup, rows, reference, output, body_sizes, page_bytes):
    before = len(body_sizes)
    start = perf_counter()
    returned = lookup()
    elapsed = perf_counter() - start
    assert returned is output
    np.testing.assert_array_equal(output, reference[list(rows)])
    counts = _traffic(body_sizes, before)
    verified = expected_page_bytes(
        rows, reference.strides[0], page_bytes, reference.nbytes
    )
    assert counts["body_bytes"] == verified
    return {
        **counts,
        "requested_rows": len(rows),
        "result_bytes": output.nbytes,
        "largest_response_body_bytes": max(body_sizes[before:]),
        "seconds": elapsed,
    }


def run(directory, pages):
    reference = np.random.default_rng(724).normal(size=(8192, 128))
    reference = reference.astype(np.float32)
    archive = directory / "embeddings.tza"
    sidecar = directory / "embeddings.rows"
    with ArchiveWriter(archive) as writer:
        writer.add_numpy(NAME, reference)
    dense = np.empty((len(DENSE_ROWS), reference.shape[1]), reference.dtype)
    sparse = np.empty((len(SPARSE_ROWS), reference.shape[1]), reference.dtype)
    samples = []
    with _serve_archive(archive) as (url, body_sizes):
        for page_bytes in pages:
            start = perf_counter()
            anchor = build_row_index(
                archive, sidecar, page_bytes=page_bytes, names=[NAME]
            )
            build_seconds = perf_counter() - start
            before_open = len(body_sizes)
            with ArchiveReader(url, http=True) as reader:
                rows = TensorRowReader(reader, sidecar, expected_sha256=anchor)
                opened = _traffic(body_sizes, before_open)
                samples.append(
                    {
                        "page_bytes": page_bytes,
                        "index_bytes": sidecar.stat().st_size,
                        "index_build_seconds": build_seconds,
                        "archive_open": opened,
                        "contiguous": measure(
                            lambda: rows.read_numpy_rows_into(
                                NAME, DENSE_ROWS.start, DENSE_ROWS.stop, dense
                            ),
                            DENSE_ROWS,
                            reference,
                            dense,
                            body_sizes,
                            page_bytes,
                        ),
                        "sparse": measure(
                            lambda: rows.gather_numpy_rows_into(
                                NAME, SPARSE_ROWS, sparse
                            ),
                            SPARSE_ROWS,
                            reference,
                            sparse,
                            body_sizes,
                            page_bytes,
                        ),
                    }
                )
        before_open = len(body_sizes)
        with ArchiveReader(url, http=True) as reader:
            full_open = _traffic(body_sizes, before_open)
            before_full = len(body_sizes)
            reader.verify()
            full = _traffic(body_sizes, before_full)
        assert full["body_bytes"] == reference.nbytes
        assert max(body_sizes) <= MAX_RANGE_BYTES
    return {
        "full_tensor_bytes": reference.nbytes,
        "row_bytes": reference.strides[0],
        "full_archive_open": full_open,
        "full_verification": full,
        "math_threads": torch.get_num_threads(),
        "loopback_http": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--page-bytes",
        nargs="+",
        type=int,
        default=[4096, 16384, 65536, 262144],
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="torcharchive-row-pages-") as directory:
        print(json.dumps(run(Path(directory), args.page_bytes), indent=2))


if __name__ == "__main__":
    main()
