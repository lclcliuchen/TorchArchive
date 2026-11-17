"""Restore a channels-last CPU module without allocating a whole weight tensor."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from torcharchive import ArchiveError, ArchiveReader, save_state_dict

SHAPE = (3, 32, 64, 64)
STORAGE_LIMIT = 1 << 20


def _model(device):
    model = torch.nn.Module()
    model.register_buffer(
        "features",
        torch.empty(SHAPE, device=device, memory_format=torch.channels_last),
    )
    model.register_buffer("shared", model.features)
    return model


def main():
    torch.set_num_threads(1)
    torch.manual_seed(70)
    expected = _model("cpu")
    expected.features.normal_()
    initialized = _model("cpu")
    destination = initialized.features
    stride = destination.stride()
    pointer = destination.data_ptr()
    payload_bytes = expected.features.nbytes
    assert payload_bytes > STORAGE_LIMIT

    with TemporaryDirectory(prefix="torcharchive-module-stream-") as directory:
        archive = Path(directory) / "features.tza"
        save_state_dict(expected.state_dict(), archive, compression="zlib")
        with ArchiveReader(archive, max_tensor_bytes=STORAGE_LIMIT) as reader:
            try:
                reader.restore_module(initialized)
            except ArchiveError as error:
                assert "materialization limit" in str(error)
            else:
                raise AssertionError(
                    "a whole-tensor restore should exceed the budget"
                )

            reader.restore_module(initialized, streaming=True)
            assert reader.verify_module(initialized).matches
        assert initialized.features is initialized.shared is destination
        assert destination.data_ptr() == pointer
        assert destination.stride() == stride
        assert destination.is_contiguous(memory_format=torch.channels_last)
        torch.testing.assert_close(
            destination, expected.features, rtol=0, atol=0
        )

        # Select either name of the shared state to update its existing storage.
        destination.zero_()
        journal_budget = 2 * payload_bytes
        with ArchiveReader(archive) as reader:
            reader.load_into_module(
                initialized, names=["shared"], max_journal_bytes=journal_budget
            )
        assert initialized.features is initialized.shared is destination
        assert (
            destination.data_ptr() == pointer and destination.stride() == stride
        )
        torch.testing.assert_close(
            destination, expected.features, rtol=0, atol=0
        )

        fresh = _model("meta")
        with ArchiveReader(archive) as reader:
            reader.load_into_module(fresh, max_journal_bytes=0)
            assert reader.verify_module(fresh).matches
        assert fresh.features is fresh.shared
        assert fresh.features.is_contiguous(memory_format=torch.channels_last)
        torch.testing.assert_close(
            fresh.features, expected.features, rtol=0, atol=0
        )

        print(
            json.dumps(
                {
                    "logical_bytes_per_registration": payload_bytes,
                    "archive_bytes": archive.stat().st_size,
                    "streaming_reader_materialization_limit_bytes": STORAGE_LIMIT,
                    "selective_update_journal_budget_bytes": journal_budget,
                    "fresh_meta_journal_budget_bytes": 0,
                    "existing_channels_last_storage_preserved": True,
                    "existing_and_fresh_ties_preserved": True,
                    "both_module_values_match": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
