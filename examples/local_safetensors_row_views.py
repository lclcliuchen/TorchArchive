"""Use verified local embedding rows as read-only or private tensor views."""

import hashlib
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import save_file

from torcharchive import (
    ArchiveError,
    build_local_safetensors_row_catalog,
    map_safetensors_numpy_rows,
    map_safetensors_tensor_rows,
)

NAME = "embedding.weight"
FIRST, LAST = 512, 527
BLOCK_BYTES = 4096


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(844)
    table = torch.nn.Embedding(4096, 128).eval()
    budget = mmap.ALLOCATIONGRANULARITY + 2 * BLOCK_BYTES
    with TemporaryDirectory(prefix="torcharchive-local-row-views-") as scratch:
        root = Path(scratch)
        member = root / "embedding.safetensors"
        index = root / "model.safetensors.index.json"
        catalog = root / "embedding.rows"
        weights = table.weight.detach()
        save_file({NAME: weights}, member)
        index.write_text(
            json.dumps(
                {
                    "weight_map": {NAME: member.name},
                    "metadata": {"total_size": weights.nbytes},
                }
            )
        )
        anchor = build_local_safetensors_row_catalog(
            index, catalog, names=[NAME], block_bytes=BLOCK_BYTES
        )
        digest = sha256(member)

        try:
            map_safetensors_tensor_rows(
                index,
                catalog,
                NAME,
                FIRST,
                LAST,
                expected_sha256=anchor,
                max_mapping_bytes=512,
            )
        except ArchiveError as error:
            assert "exceeding the limit" in str(error)
        else:
            raise AssertionError(
                "Expected an undersized mapping budget to fail"
            )

        options = {
            "expected_sha256": anchor,
            "max_mapping_bytes": budget,
        }
        shared = map_safetensors_numpy_rows(
            index, catalog, NAME, FIRST, LAST, **options
        )
        private = map_safetensors_tensor_rows(
            index, catalog, NAME, FIRST, LAST, **options
        )
        assert not shared.flags.writeable and not shared.flags.owndata
        relative_ids = torch.tensor([0, 7, 14, 7])
        with torch.inference_mode():
            expected = table(relative_ids + FIRST)
            observed = torch.nn.functional.embedding(relative_ids, private)
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            np.testing.assert_array_equal(shared, weights[FIRST:LAST].numpy())
            private[7].add_(2)
            assert not torch.nn.functional.embedding(
                relative_ids, private
            ).equal(expected)
        assert sha256(member) == digest
        np.testing.assert_array_equal(shared, weights[FIRST:LAST].numpy())
        print(
            json.dumps(
                {
                    "source_tensor_bytes": weights.nbytes,
                    "selected_row_bytes": private.nbytes,
                    "row_catalog_bytes": catalog.stat().st_size,
                    "mapping_budget_bytes": budget,
                    "selected_inference_values_match": True,
                    "source_and_shared_view_survive_private_write": True,
                    "verified_rows": LAST - FIRST,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
