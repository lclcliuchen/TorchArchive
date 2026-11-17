import hashlib
import struct
import zlib
from pathlib import Path

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    LegacyArchiveReader,
)
from torcharchive.cli import main
from torcharchive.legacy import migrate_legacy_archive

_UPSTREAM_META = {
    4: "a8c87beecee00828269c2547fcbf4aa4094990cbdfc1eb36bd6331016dee1773",
    5: "c6cc255323421bfca892e3db46328b9451aaa9f4d12b6244529ccaddd8e91e05",
}


def _checkpoint(tmp_path, version):
    # Pinned upstream TensorSerializer stored no bytes for "missing". Its
    # CPU reader materializes a zero-filled tensor for this (2, 3) descriptor.
    fixture = (
        Path(__file__).with_name("fixtures")
        / f"legacy-v{version}-plaintext-meta.tensors.zlib"
    )
    raw = zlib.decompress(fixture.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == _UPSTREAM_META[version]
    source = tmp_path / f"meta-v{version}.tensors"
    source.write_bytes(raw)
    return source


@pytest.mark.parametrize("version", (4, 5))
def test_opt_in_preserves_real_metadata_without_materializing_weights(
    tmp_path, version
):
    source = _checkpoint(tmp_path, version)
    with pytest.raises(ArchiveError, match="Metadata-only legacy tensor"):
        LegacyArchiveReader(source)

    with LegacyArchiveReader(
        source, preserve_metadata=True, max_tensor_bytes=1
    ) as reader:
        assert reader.format_version == version
        info = reader.info("missing")
        assert (
            info.metadata_only and info.nbytes == 24 and info.stored_nbytes == 0
        )
        reader.verify("missing")
        tensor = reader["missing"]
        assert (
            tensor.is_meta
            and tensor.shape == (2, 3)
            and tensor.dtype == torch.float32
        )
        (selected,) = reader.load_state_dict(["missing"]).values()
        assert selected.is_meta
        with pytest.raises(ArchiveError, match="has no payload"):
            next(reader.iter_bytes("missing"))
        if version == 5:
            assert not reader.info("wide_empty").metadata_only
            assert reader["wide_empty"].shape == (1 << 32, 0)
            assert not reader["wide_empty"].is_meta


def test_migration_stores_header_only_descriptors_and_only_selected_weights(
    tmp_path, monkeypatch
):
    source = _checkpoint(tmp_path, 5)
    destination = tmp_path / "modern.tza"
    with LegacyArchiveReader(source, preserve_metadata=True) as reader:
        legacy_digest = reader.info("missing").legacy_sha256

    def no_allocations(*args, **kwargs):
        pytest.fail("Migration should stream without creating tensor objects")

    with monkeypatch.context() as patcher:
        patcher.setattr(torch, "empty", no_allocations)
        migrate_legacy_archive(
            source,
            destination,
            names=["missing", "dense"],
            preserve_metadata=True,
        )
    with ArchiveReader(destination) as reader:
        assert list(reader) == ["dense"]
        torch.testing.assert_close(
            reader["dense"], torch.tensor([1.25, -4.5, 9])
        )
        assert reader.state_metadata == {
            "__torcharchive_legacy__": {
                "wire_version": 5,
                "metadata_only": [
                    {
                        "name": "missing",
                        "dtype": "float32",
                        "shape": [2, 3],
                        "nbytes": 24,
                        "legacy_sha256": legacy_digest,
                    }
                ],
            }
        }
    previous = destination.read_bytes()
    with pytest.raises(ArchiveError, match="Duplicate tensor names"):
        migrate_legacy_archive(
            source,
            destination,
            names=["missing", "missing"],
            preserve_metadata=True,
        )
    assert destination.read_bytes() == previous


def test_malformed_metadata_digest_prevents_publication(tmp_path):
    source = _checkpoint(tmp_path, 5)
    with LegacyArchiveReader(source, preserve_metadata=True) as reader:
        payload_start = reader.info("missing").offset
    raw = bytearray(source.read_bytes())
    # The last header bytes are the recorded SHA-256 followed by a zero length.
    raw[payload_start - 9] ^= 1
    source.write_bytes(raw)
    destination = tmp_path / "modern.tza"
    destination.write_bytes(b"keep prior")
    with pytest.raises(IntegrityError, match="failed hash verification"):
        migrate_legacy_archive(source, destination, preserve_metadata=True)
    assert destination.read_bytes() == b"keep prior"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_wire_versions_before_metadata_records_still_reject_nonempty_descriptors(
    tmp_path,
):
    source = _checkpoint(tmp_path, 4)
    raw = bytearray(source.read_bytes())
    struct.pack_into("<I", raw, 5, 2)
    source.write_bytes(raw)
    with pytest.raises(ArchiveError, match="wire version 4 or 5"):
        LegacyArchiveReader(source, preserve_metadata=True)


def test_cli_can_import_only_the_metadata_descriptor(tmp_path):
    source = _checkpoint(tmp_path, 5)
    destination = tmp_path / "only-metadata.tza"
    main(
        [
            "import-legacy",
            str(source),
            str(destination),
            "missing",
            "--preserve-metadata",
        ]
    )
    with ArchiveReader(destination) as reader:
        assert not list(reader)
        (descriptor,) = reader.state_metadata["__torcharchive_legacy__"][
            "metadata_only"
        ]
        assert descriptor["name"] == "missing"
        assert descriptor["shape"] == [2, 3]
