import hashlib

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    export_archive_index,
    save_state_dict,
)
from tensorizer.format import FOOTER, HEADER


@pytest.mark.parametrize("codec", ["raw", "zlib"])
def test_index_export_copies_exact_checked_native_trailer_without_reading_payload(
    tmp_path, monkeypatch, codec
):
    from tensorizer import archive_index

    checkpoint, exported = tmp_path / "source.tza", tmp_path / "known.index"
    save_state_dict(
        {"large": torch.arange(1 << 20), "small": torch.ones(7)},
        checkpoint,
        compression=codec,
    )
    original = checkpoint.read_bytes()
    _, start, size, digest = FOOTER.unpack_from(
        original, len(original) - FOOTER.size
    )
    calls = []
    ordinary = archive_index._regular_file

    class TracedFile:
        def __init__(self, file):
            self.file = file

        def read(self, count):
            calls.append((self.file.tell(), count))
            return self.file.read(count)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.file.close()

        def __getattr__(self, attr):
            return getattr(self.file, attr)

    def open_archive(*args, **kwargs):
        file, stat_result = ordinary(*args, **kwargs)
        return TracedFile(file), stat_result

    monkeypatch.setattr(archive_index, "_regular_file", open_archive)
    assert export_archive_index(checkpoint, exported) == digest.hex()
    assert exported.read_bytes() == original[start:]
    assert calls == [
        (0, HEADER.size),
        (len(original) - FOOTER.size, FOOTER.size),
        (start, size),
    ]
    with ArchiveReader(checkpoint) as reader:
        assert reader.index_sha256 == digest.hex()
    assert (
        hashlib.sha256(exported.read_bytes()[: -FOOTER.size]).digest() == digest
    )


def test_index_export_preserves_previous_output_on_bad_fingerprint_or_mutation(
    tmp_path,
):
    checkpoint, exported = tmp_path / "source.tza", tmp_path / "known.index"
    save_state_dict({"small": torch.arange(14)}, checkpoint)
    expected = export_archive_index(checkpoint, exported)
    previous = exported.read_bytes()
    with pytest.raises(IntegrityError, match="trusted SHA-256"):
        export_archive_index(
            checkpoint, exported, expected_index_sha256="0" * 64
        )
    with pytest.raises(ArchiveError, match="configured"):
        export_archive_index(checkpoint, exported, max_index_bytes=3)
    assert exported.read_bytes() == previous
    data = bytearray(checkpoint.read_bytes())
    data[-FOOTER.size - 1] ^= 1
    checkpoint.write_bytes(data)
    with pytest.raises(IntegrityError, match="index SHA-256"):
        export_archive_index(
            checkpoint, exported, expected_index_sha256=expected
        )
    assert exported.read_bytes() == previous
