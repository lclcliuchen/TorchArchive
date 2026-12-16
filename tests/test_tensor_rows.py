import hashlib
import json
import os
from collections import OrderedDict

import pytest
import torch
import torcharchive.rows as rows_module

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive.cli import main
from torcharchive.rows import TensorRowReader, build_row_index


def test_row_cli_binds_export_to_the_trusted_index(tmp_path, capsys):
    source, index, output = (
        tmp_path / name for name in ("model.tza", "model.tzr", "rows.tza")
    )
    tensor = torch.arange(40).view(10, 4)
    save_state_dict({"weight": tensor}, source)
    main(
        [
            "build-row-index",
            str(source),
            str(index),
            "weight",
            "--page-bytes",
            "4096",
        ]
    )
    anchor = json.loads(capsys.readouterr().out)["sha256"]
    command = [
        "read-rows",
        str(source),
        str(index),
        "weight",
        "3",
        "6",
        str(output),
    ]
    main([*command, "--index-sha256", anchor])
    with ArchiveReader(output) as saved:
        assert list(saved) == ["weight"]
        torch.testing.assert_close(
            saved.read("weight"), tensor[3:6], rtol=0, atol=0
        )
    previous = output.read_bytes()
    with pytest.raises(SystemExit) as failed:
        main([*command, "--index-sha256", "0" * 64])
    assert failed.value.code == 1
    assert "SHA-256" in capsys.readouterr().err
    assert output.read_bytes() == previous


@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.float64, torch.complex64, torch.bool]
)
def test_reads_unaligned_rows_and_enforces_slice_materialization_budget(
    tmp_path, dtype
):
    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    values = torch.arange(947 * 17).reshape(947, 17)
    tensor = (values % 2).to(dtype) if dtype == torch.bool else values.to(dtype)
    if dtype == torch.complex64:
        tensor = torch.complex(tensor.real, tensor.real * -0.25)
    save_state_dict({"wide": tensor}, source)
    anchor = build_row_index(source, index, names="wide", page_bytes=4096)
    assert anchor == hashlib.sha256(index.read_bytes()).hexdigest()
    with ArchiveReader(
        source, max_tensor_bytes=tensor[60:65].nbytes
    ) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor.upper())
        torch.testing.assert_close(
            rows.read_rows("wide", 60, 65), tensor[60:65], rtol=0, atol=0
        )
        torch.testing.assert_close(
            rows.read_rows("wide", 943, 947), tensor[943:947], rtol=0, atol=0
        )
        with pytest.raises(ArchiveError, match="row selection exceeds"):
            rows.read_rows("wide", 60, 66)
        with pytest.raises(ArchiveError, match="materialization limit"):
            archive.read("wide")


def test_empty_rows_bounds_and_sidecar_selection(tmp_path):
    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    values = {
        "normal": torch.arange(10),
        "absent": torch.empty(0, 3),
        "no_width": torch.empty(3, 0, 2),
        "scalar": torch.tensor(2),
    }
    save_state_dict(values, source)
    anchor = build_row_index(source, index)
    with ArchiveReader(source) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        assert tuple(rows.read_rows("normal", 10, 10).shape) == (0,)
        assert tuple(rows.read_rows("absent", 0, 0).shape) == (0, 3)
        assert tuple(rows.read_rows("no_width", 1, 2).shape) == (1, 0, 2)
        with pytest.raises(KeyError, match="absent from the row index"):
            rows.read_rows("scalar", 0, 0)
        for left, right in [(-1, 0), (2, 1), (0, 11)]:
            with pytest.raises(ValueError, match="row bounds"):
                rows.read_rows("normal", left, right)
        for left in (True, 0.5):
            with pytest.raises(TypeError):
                rows.read_rows("normal", left, 2)
    with pytest.raises(ValueError, match="closed"):
        rows.read_rows("normal", 0, 1)


def test_sidecar_anchor_and_archive_identity_bind_module_metadata_and_offsets(
    tmp_path,
):
    source, changed, reordered, index = (
        tmp_path / name
        for name in ("source", "changed", "reordered", "row-index")
    )
    checkpoint = OrderedDict(weights=torch.arange(3), offset=torch.zeros(20))
    checkpoint._metadata = {"": {"version": 1}}
    save_state_dict(checkpoint, source)
    anchor = build_row_index(source, index, names="weights")
    checkpoint._metadata = {"": {"version": 2}}
    save_state_dict(checkpoint, changed)
    reversed_checkpoint = OrderedDict(reversed(list(checkpoint.items())))
    reversed_checkpoint._metadata = {"": {"version": 1}}
    save_state_dict(reversed_checkpoint, reordered)
    for altered in (changed, reordered):
        with (
            ArchiveReader(altered) as archive,
            pytest.raises(IntegrityError, match="archive index identity"),
        ):
            TensorRowReader(archive, index, expected_sha256=anchor)

    with ArchiveReader(source) as archive:
        with pytest.raises(ValueError, match="trusted hexadecimal"):
            TensorRowReader(archive, index, expected_sha256="recalculate me")
        with index.open("r+b") as file:
            file.seek(-1, os.SEEK_END)
            byte = file.read(1)
            file.seek(-1, os.SEEK_END)
            file.write(bytes([byte[0] ^ 1]))
        with pytest.raises(IntegrityError, match="trusted anchor"):
            TensorRowReader(archive, index, expected_sha256=anchor)
        altered_anchor = hashlib.sha256(index.read_bytes()).hexdigest()
        rows = TensorRowReader(archive, index, expected_sha256=altered_anchor)
        with pytest.raises(IntegrityError, match="page 0 SHA-256"):
            rows.read_rows("weights", 0, 1)


def test_reuses_canonical_archive_identity_across_row_bindings(
    tmp_path, monkeypatch
):
    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    save_state_dict({"weight": torch.arange(16).view(4, 4)}, source)
    anchor = build_row_index(source, index)
    import torcharchive.rows as rows_module

    original = rows_module.encode_index
    encoded = []

    def count_encode(entries, metadata):
        encoded.append(1)
        return original(entries, metadata)

    monkeypatch.setattr(rows_module, "encode_index", count_encode)
    with ArchiveReader(source) as archive:
        TensorRowReader(archive, index, expected_sha256=anchor)
        TensorRowReader(archive, index, expected_sha256=anchor)
    assert len(encoded) == 1


def test_verifies_entire_covering_page_but_does_not_read_an_unselected_page(
    tmp_path,
):
    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    tensor = torch.arange(12000, dtype=torch.int32)
    save_state_dict({"tensor": tensor}, source)
    anchor = build_row_index(source, index, page_bytes=4096)
    with ArchiveReader(source) as archive:
        offset = archive.info("tensor").offset
    with source.open("r+b") as file:
        file.seek(offset + 4096 + 120)
        file.write(b"BAD!")
    with ArchiveReader(source) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        torch.testing.assert_close(rows.read_rows("tensor", 3, 7), tensor[3:7])
        with pytest.raises(IntegrityError, match="page 1 SHA-256"):
            rows.read_rows("tensor", 1024, 1025)


def test_source_revision_is_checked_even_when_mtime_is_restored(tmp_path):
    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    save_state_dict({"tensor": torch.arange(12000)}, source)
    anchor = build_row_index(source, index, page_bytes=4096)
    with ArchiveReader(source) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        stat = source.stat()
        with source.open("r+b") as file:
            file.seek(archive.info("tensor").offset + 5000)
            file.write(b"change outside selection")
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with pytest.raises(IntegrityError, match="source changed"):
            rows.read_rows("tensor", 0, 1)


def test_failed_build_does_not_replace_existing_sidecar(tmp_path):
    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    save_state_dict({"tensor": torch.arange(22000, dtype=torch.int32)}, source)
    index.write_bytes(b"previous sidecar")
    with ArchiveReader(source) as archive:
        last = archive.info("tensor").offset + archive.info("tensor").nbytes - 1
    with source.open("r+b") as file:
        file.seek(last)
        file.write(b"\xff")
    with pytest.raises(IntegrityError, match="SHA-256"):
        build_row_index(source, index, page_bytes=4096)
    assert index.read_bytes() == b"previous sidecar"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_rejects_compression_encryption_scalar_and_trailing_index_data(
    tmp_path,
):
    source, encrypted, index = (
        tmp_path / name for name in ("source", "encrypted", "index")
    )
    save_state_dict({"ranked": torch.arange(7)}, source, compression="zlib")
    with pytest.raises(ArchiveError, match="raw storage"):
        build_row_index(source, index, names="ranked")
    save_state_dict({"scalar": torch.tensor(7)}, source)
    with pytest.raises(ArchiveError, match="raw tensor with a row axis"):
        build_row_index(source, index)
    save_state_dict({"ranked": torch.arange(7)}, source)
    for size in (True, 0, 4095, (1 << 20) + 1):
        with pytest.raises(ValueError, match="page size"):
            build_row_index(source, index, page_bytes=size)
    anchor = build_row_index(source, index)
    with ArchiveReader(source) as archive:
        with index.open("ab") as file:
            file.write(b"extra")
        with pytest.raises(ArchiveError, match="trailing bytes"):
            TensorRowReader(
                archive,
                index,
                expected_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
            )

    pytest.importorskip("torcharchive._aead")
    key = bytes(range(32))
    save_state_dict({"ranked": torch.arange(7)}, encrypted, encryption_key=key)
    with pytest.raises(ArchiveError, match="matching key option"):
        build_row_index(encrypted, index)
    with (
        ArchiveReader(encrypted, encryption_key=key) as archive,
        pytest.raises(ArchiveError, match="matching key option"),
    ):
        TensorRowReader(archive, index, expected_sha256=anchor)


def test_sparse_encrypted_rows_preserve_duplicates_and_unaligned_row_order(
    tmp_path,
):
    pytest.importorskip("cryptography")
    source, index = tmp_path / "source.tze", tmp_path / "rows.tzr"
    key = b"r" * 32
    value = torch.arange(51 * 2053, dtype=torch.float32).reshape(51, 2053)
    chosen = (31, 0, 16, 31, 1, 0)
    reference = value[list(chosen)]
    save_state_dict({"weight": value}, source, encryption_key=key)
    anchor = build_row_index(source, index, encryption_key=key, page_bytes=4096)
    with ArchiveReader(
        source, encryption_key=key, max_tensor_bytes=reference.nbytes
    ) as archive:
        reader = TensorRowReader(
            archive, index, expected_sha256=anchor, encryption_key=key
        )
        actual = reader.gather_rows("weight", torch.tensor(chosen))
        assert actual.is_contiguous() and actual.equal(reference)
        with pytest.raises(ArchiveError, match="row selection exceeds"):
            reader.gather_rows("weight", (*chosen, 1))
        for invalid in (True, torch.tensor(False), 2.5):
            with pytest.raises(TypeError):
                reader.gather_rows("weight", [invalid])
        for invalid in (-1, len(value)):
            with pytest.raises(ValueError, match="row index"):
                reader.gather_rows("weight", [invalid])


def test_sparse_empty_and_zero_width_selections_preserve_shape(tmp_path):
    source, index = tmp_path / "source", tmp_path / "rows"
    save_state_dict(
        {"empty": torch.empty((2, 0, 3)), "full": torch.arange(8)}, source
    )
    anchor = build_row_index(source, index)
    with ArchiveReader(source) as archive:
        reader = TensorRowReader(archive, index, expected_sha256=anchor)
        assert reader.gather_rows("empty", [1, 0, 1]).shape == (3, 0, 3)
        assert reader.gather_rows("full", []).shape == (0,)
        with pytest.raises(ValueError, match="row index"):
            reader.gather_rows("empty", [2])


def test_sparse_row_cli_keeps_encryption_and_preserves_output_on_corruption(
    tmp_path, capsys
):
    aead = pytest.importorskip("torcharchive._aead")
    source, index, key_file, output = (
        tmp_path / name
        for name in ("source.tze", "rows.tzr", "key", "gathered.tze")
    )
    key = b"q" * 32
    key_file.write_bytes(key)
    values = torch.arange(6000).reshape(3000, 2)
    save_state_dict({"weights": values}, source, encryption_key=key)
    fingerprint = build_row_index(
        source, index, encryption_key=key, page_bytes=4096
    )
    args = [
        "gather-rows",
        str(source),
        str(index),
        "weights",
        str(output),
        "2200",
        "3",
        "2200",
        "--index-sha256",
        fingerprint,
        "--key-file",
        str(key_file),
    ]
    main(args)
    with ArchiveReader(output, encryption_key=key) as gathered:
        assert gathered.read("weights").equal(values[[2200, 3, 2200]])
    original = output.read_bytes()
    with source.open("r+b") as archive:
        archive.seek(aead.HEADER.size + values[2200].nbytes * 2200)
        previous = archive.read(1)
        archive.seek(-1, os.SEEK_CUR)
        archive.write(bytes((previous[0] ^ 1,)))
    with pytest.raises(SystemExit, match="1"):
        main(args)
    assert output.read_bytes() == original
    assert "authentication" in capsys.readouterr().err.lower()


def test_map_numpy_rows_checks_only_intersecting_pages_and_remains_read_only(
    tmp_path, monkeypatch
):
    import mmap

    import numpy as np

    source, index = tmp_path / "model.tza", tmp_path / "rows.tzr"
    values = torch.arange(2048 * 37, dtype=torch.int16).reshape(2048, 37)
    save_state_dict({"weights": values}, source)
    anchor = build_row_index(source, index, page_bytes=4096)
    selected = (47, 69)
    with ArchiveReader(source, max_tensor_bytes=1) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        assert rows.map_numpy_rows(
            "weights", 4, 4, max_mapping_bytes=0
        ).shape == (0, 37)
        with pytest.raises(ValueError, match="row bounds"):
            rows.map_numpy_rows("weights", 7, 4)
        with pytest.raises(ArchiveError, match="exceeding the limit"):
            rows.map_numpy_rows("weights", *selected, max_mapping_bytes=1)
        verified = []
        original = rows._verify_page

        def track(info, page, data):
            verified.append((page, len(data)))
            original(info, page, data)

        def no_copy(*args, **kwargs):
            pytest.fail("mapped row selection used ordinary tensor reads")

        monkeypatch.setattr(rows, "_verify_page", track)
        monkeypatch.setattr(rows, "_read_page", no_copy)
        observed = rows.map_numpy_rows(
            "weights",
            *selected,
            max_mapping_bytes=mmap.ALLOCATIONGRANULARITY + 8192,
        )
        assert verified == [(0, 4096), (1, 4096)]
    assert not observed.flags.owndata and not observed.flags.writeable
    np.testing.assert_array_equal(observed, values[slice(*selected)].numpy())


def test_map_numpy_rows_reports_corrupt_selected_pages_and_skips_other_payloads(
    tmp_path,
):
    import numpy as np

    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    values = torch.arange(8000, dtype=torch.int32).reshape(2000, 4)
    save_state_dict({"weights": values}, source)
    anchor = build_row_index(source, index, page_bytes=4096)
    with ArchiveReader(source) as archive:
        offset = archive.info("weights").offset
    with source.open("r+b") as file:
        file.seek(offset + 4096)
        initial = file.read(1)
        file.seek(offset + 4096)
        file.write(bytes([initial[0] ^ 1]))
    with ArchiveReader(source) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        np.testing.assert_array_equal(
            rows.map_numpy_rows("weights", 7, 11), values[7:11].numpy()
        )
        with pytest.raises(IntegrityError, match="row page 1 SHA-256"):
            rows.map_numpy_rows("weights", 255, 259)


def test_map_numpy_rows_rejects_an_open_source_revision_change_and_supports_opaque(
    tmp_path, monkeypatch
):
    import numpy as np

    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    values = torch.arange(1200, dtype=torch.bfloat16).reshape(200, 6)
    save_state_dict({"weights": values}, source)
    anchor = build_row_index(source, index)
    with ArchiveReader(source) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        with pytest.raises(ArchiveError, match="allow_opaque"):
            rows.map_numpy_rows("weights", 1, 3)
        opaque = rows.map_numpy_rows("weights", 1, 3, allow_opaque=True)
        assert opaque.dtype == np.dtype("V2") and opaque.shape == (2, 6)
        assert (
            opaque.tobytes() == values[1:3].view(torch.uint8).numpy().tobytes()
        )
        del opaque

        original = source.stat()
        os.utime(
            source, ns=(original.st_atime_ns, original.st_mtime_ns + 2000000000)
        )
        monkeypatch.setattr(
            "torcharchive.rows._open_mapping",
            lambda *args: pytest.fail("a changed source reached the OS mapper"),
        )
        with pytest.raises(IntegrityError, match="source changed"):
            rows.map_numpy_rows("weights", 1, 3, allow_opaque=True)


def test_map_numpy_rows_does_not_expose_an_encrypted_source(tmp_path):
    pytest.importorskip("cryptography")
    source, index = tmp_path / "model.tze", tmp_path / "model.tzr"
    key = bytes(range(32))
    save_state_dict({"weights": torch.arange(48)}, source, encryption_key=key)
    anchor = build_row_index(source, index, encryption_key=key)
    with ArchiveReader(source, encryption_key=key) as archive:
        rows = TensorRowReader(
            archive, index, expected_sha256=anchor, encryption_key=key
        )
        with pytest.raises(ArchiveError, match="local unencrypted archive"):
            rows.map_numpy_rows("weights", 1, 3)


def test_read_numpy_rows_into_reuses_caller_storage_and_handles_byte_order(
    tmp_path, monkeypatch
):
    import numpy as np

    source, index = tmp_path / "table.tza", tmp_path / "table.tzr"
    values = torch.arange(2087 * 37, dtype=torch.int32).reshape(2087, 37)
    save_state_dict({"weights": values}, source)
    anchor = build_row_index(source, index, page_bytes=4096)
    out = np.full((22, 37), -15, dtype=">i4")
    expected = values[21:41].numpy()
    target = out[1:-1]

    def no_tensor_allocation(*args, **kwargs):
        pytest.fail("NumPy row output unexpectedly allocated a tensor")

    with ArchiveReader(source, max_tensor_bytes=1) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        monkeypatch.setattr(torch, "empty", no_tensor_allocation)
        assert rows.read_numpy_rows_into("weights", 21, 41, target) is target
        with pytest.raises(ArchiveError, match="C-contiguous"):
            rows.read_numpy_rows_into("weights", 21, 41, target[:, ::-1])
        with pytest.raises(ArchiveError, match="shape or dtype"):
            rows.read_numpy_rows_into("weights", 21, 41, target[:-1])
    np.testing.assert_array_equal(target, expected)
    assert target.dtype == np.dtype(">i4") and (out[[0, -1]] == -15).all()


def test_gather_numpy_rows_into_handles_encrypted_pages_opaque_values_and_empty_targets(
    tmp_path, monkeypatch
):
    import numpy as np

    pytest.importorskip("cryptography")
    source, index = tmp_path / "weights.tze", tmp_path / "index.tzr"
    key = bytes(range(32))
    weights = torch.arange(129 * 61, dtype=torch.bfloat16).reshape(129, 61)
    save_state_dict(
        {"weights": weights, "empty": torch.empty((5, 0, 2))},
        source,
        encryption_key=key,
    )
    anchor = build_row_index(source, index, page_bytes=4096, encryption_key=key)
    indices = [67, 12, 0, 67, 96, 2]
    expected = weights[indices].view(torch.uint8).numpy().tobytes()
    target = np.zeros((len(indices), 61), dtype="V2")

    def reject_alloc(*args, **kwargs):
        pytest.fail(
            "caller NumPy destination must not allocate a PyTorch tensor"
        )

    with ArchiveReader(
        source, encryption_key=key, max_tensor_bytes=1
    ) as archive:
        rows = TensorRowReader(
            archive, index, expected_sha256=anchor, encryption_key=key
        )
        monkeypatch.setattr(torch, "empty", reject_alloc)
        assert (
            rows.gather_numpy_rows_into(
                "weights", indices, target, allow_opaque=True
            )
            is target
        )
        assert target.tobytes() == expected
        no_width = np.empty((2, 0, 2), dtype=np.float32)
        assert (
            rows.gather_numpy_rows_into("empty", [4, 2], no_width) is no_width
        )
        with pytest.raises(ValueError, match="row index"):
            rows.gather_numpy_rows_into("empty", [5, 1], no_width)
        with pytest.raises(TypeError):
            rows.gather_numpy_rows_into("empty", [True, 1], no_width)
