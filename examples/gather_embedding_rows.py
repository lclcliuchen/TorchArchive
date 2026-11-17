"""Gather verified rows from a remote embedding without materializing the table."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from measure_lazy_checkpoint import _serve_archive, _traffic

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    TensorRowReader,
    build_row_index,
    save_state_dict,
)


def main():
    torch.manual_seed(33)
    torch.set_num_threads(1)
    embedding = torch.nn.Embedding(4096, 128)
    name = "embedding.weight"
    requested = torch.tensor([10, 11, 63, 10, 65, 64, 1])
    expected = embedding(requested).detach()
    with TemporaryDirectory(prefix="torcharchive-embedding-") as directory:
        source = Path(directory) / "weights.tza"
        index = Path(directory) / "row-index.tzr"
        save_state_dict({name: embedding.weight}, source)
        page_bytes = 4096
        anchor = build_row_index(
            source, index, names=name, page_bytes=page_bytes
        )
        with _serve_archive(source) as (url, bodies):
            with ArchiveReader(
                url, http=True, max_tensor_bytes=expected.nbytes
            ) as archive:
                rows = TensorRowReader(archive, index, expected_sha256=anchor)
                start = len(bodies)
                values = rows.gather_rows(name, requested)
                assert values.equal(expected)
                traffic = _traffic(bodies, start)
                assert traffic == {"requests": 2, "body_bytes": 4 * page_bytes}

                reused = np.empty(expected.shape, dtype=np.float32)
                start = len(bodies)
                assert (
                    rows.gather_numpy_rows_into(name, requested, reused)
                    is reused
                )
                np.testing.assert_array_equal(reused, expected.numpy())
                assert _traffic(bodies, start) == traffic

                location = archive.info(name).offset + 8 * page_bytes
                with source.open("r+b") as file:
                    file.seek(location)
                    old = file.read(1)
                    file.seek(location)
                    file.write(bytes((old[0] ^ 1,)))
                try:
                    rows.gather_rows(name, requested)
                except IntegrityError as error:
                    assert "row page 8 SHA-256" in str(error)
                else:
                    raise AssertionError(
                        "The changed row page had to fail verification"
                    )
                with source.open("r+b") as file:
                    file.seek(location)
                    file.write(old)
                assert rows.gather_rows(name, requested).equal(expected)
        with ArchiveReader(source, max_tensor_bytes=1) as archive:
            rows = TensorRowReader(archive, index, expected_sha256=anchor)
            mapped = rows.map_numpy_rows(
                name, 63, 66, max_mapping_bytes=1 << 16
            )
        local_expected = embedding(torch.arange(63, 66)).detach().numpy()
        np.testing.assert_array_equal(mapped, local_expected)
        assert not mapped.flags.writeable
        del mapped
        print(
            json.dumps(
                {
                    "embedding_payload_bytes": embedding.weight.nbytes,
                    "requested_rows": requested.numel(),
                    "returned_bytes": expected.nbytes,
                    "verified_payload_traffic": traffic,
                    "same_shape_and_values": True,
                    "verified_local_mapped_rows": len(local_expected),
                    "remote_numpy_destination_reused": True,
                    "changed_page_rejected_and_retry_matches": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
