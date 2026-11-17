import json
import mmap
import os
import struct

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    IntegrityError,
    build_local_safetensors_row_catalog,
    map_safetensors_numpy_rows,
    map_safetensors_tensor_rows,
    safetensors_rows,
)


@pytest.fixture
def cached_rows(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    member = tmp_path / "embedding.safetensors"
    omitted = tmp_path / "other.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    values = torch.arange(8196, dtype=torch.float32).reshape(2049, 4)
    bfloat = torch.arange(36, dtype=torch.bfloat16).reshape(12, 3)
    safetensors.save_file({"embedding": values, "opaque": bfloat}, member)
    safetensors.save_file({"omitted": torch.ones(3)}, omitted)
    index.write_text(
        json.dumps(
            {
                "weight_map": {
                    "embedding": member.name,
                    "opaque": member.name,
                    "omitted": omitted.name,
                },
                "metadata": {"total_size": values.nbytes + bfloat.nbytes + 12},
            }
        )
    )
    catalog = tmp_path / "model.rows"
    anchor = build_local_safetensors_row_catalog(
        index, catalog, names=["embedding", "opaque"], block_bytes=4096
    )
    omitted.unlink()
    return index, member, catalog, anchor, values, bfloat


def test_local_safetensors_maps_only_the_verified_row_blocks(
    cached_rows, monkeypatch
):
    index, _, catalog, anchor, values, opaque = cached_rows
    checked = []
    verify = safetensors_rows._verify_row_block

    def watch(name, block, table, data, expected):
        checked.append((name, block, len(data)))
        return verify(name, block, table, data, expected)

    monkeypatch.setattr(safetensors_rows, "_verify_row_block", watch)
    with pytest.raises(ArchiveError, match="exceeding the limit"):
        map_safetensors_numpy_rows(
            index,
            catalog,
            "embedding",
            253,
            259,
            expected_sha256=anchor,
            max_mapping_bytes=4096,
        )
    assert not checked
    selected = map_safetensors_numpy_rows(
        index,
        catalog,
        "embedding",
        253,
        259,
        expected_sha256=anchor,
        max_mapping_bytes=mmap.ALLOCATIONGRANULARITY + 8192,
    )
    assert checked == [("embedding", 0, 4096), ("embedding", 1, 4096)]
    assert not selected.flags.owndata and not selected.flags.writeable
    np.testing.assert_array_equal(selected, values[253:259].numpy())
    empty = map_safetensors_numpy_rows(
        index,
        catalog,
        "embedding",
        8,
        8,
        expected_sha256=anchor,
        max_mapping_bytes=0,
    )
    assert empty.shape == (0, 4) and not empty.flags.writeable
    with pytest.raises(ArchiveError, match="allow_opaque"):
        map_safetensors_numpy_rows(
            index, catalog, "opaque", 1, 3, expected_sha256=anchor
        )
    opaque_rows = map_safetensors_numpy_rows(
        index,
        catalog,
        "opaque",
        1,
        3,
        expected_sha256=anchor,
        allow_opaque=True,
    )
    assert opaque_rows.shape == (2, 3) and opaque_rows.dtype == np.dtype("V2")
    assert (
        opaque_rows.tobytes() == opaque[1:3].view(torch.uint8).numpy().tobytes()
    )


def test_local_safetensors_row_map_rejects_selected_corruption_and_replacement(
    cached_rows, monkeypatch
):
    index, member, catalog, anchor, values, _ = cached_rows
    wire = member.read_bytes()
    length = struct.unpack_from("<Q", wire)[0]
    header = json.loads(wire[8 : 8 + length])
    tensor = 8 + length + header["embedding"]["data_offsets"][0]
    skipped = tensor + 2 * 4096
    altered = wire[:skipped] + bytes((wire[skipped] ^ 1,)) + wire[skipped + 1 :]
    member.write_bytes(altered)
    np.testing.assert_array_equal(
        map_safetensors_numpy_rows(
            index, catalog, "embedding", 253, 259, expected_sha256=anchor
        ),
        values[253:259].numpy(),
    )
    with pytest.raises(IntegrityError, match="row block 2"):
        map_safetensors_numpy_rows(
            index, catalog, "embedding", 510, 520, expected_sha256=anchor
        )

    member.write_bytes(wire)
    verify = safetensors_rows._verify_row_block
    initial = member.stat()

    def change_metadata_after_verification(*args):
        verify(*args)
        os.utime(
            member,
            ns=(initial.st_atime_ns, initial.st_mtime_ns + 2_000_000_000),
        )

    monkeypatch.setattr(
        safetensors_rows,
        "_verify_row_block",
        change_metadata_after_verification,
    )
    with pytest.raises(IntegrityError, match="changed"):
        map_safetensors_numpy_rows(
            index, catalog, "embedding", 5, 9, expected_sha256=anchor
        )


def test_mapped_torch_rows_match_embedding_inference_and_keep_edits_private(
    cached_rows, monkeypatch
):
    import sys

    if sys.byteorder != "little":
        pytest.skip("copy-on-write Torch maps require little-endian CPU")
    index, member, catalog, anchor, values, bfloat = cached_rows
    original = member.read_bytes()
    span = (253, 259)
    chosen = torch.tensor([2, 0, 5, 2])
    expected = torch.nn.functional.embedding(chosen, values[slice(*span)])

    def reject_allocation(*args, **kwargs):
        pytest.fail(
            "Mapped PyTorch rows should avoid allocating an output tensor"
        )

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", reject_allocation)
        mapped = map_safetensors_tensor_rows(
            index,
            catalog,
            "embedding",
            *span,
            expected_sha256=anchor,
            max_mapping_bytes=mmap.ALLOCATIONGRANULARITY + 8192,
        )
    assert mapped.device.type == "cpu" and mapped.dtype == torch.float32
    assert torch.nn.functional.embedding(chosen, mapped).equal(expected)
    mapped[2].add_(15)
    assert not torch.nn.functional.embedding(chosen, mapped).equal(expected)
    assert member.read_bytes() == original
    pristine = map_safetensors_tensor_rows(
        index, catalog, "embedding", *span, expected_sha256=anchor
    )
    assert torch.nn.functional.embedding(chosen, pristine).equal(expected)
    short = map_safetensors_tensor_rows(
        index, catalog, "opaque", 1, 3, expected_sha256=anchor
    )
    assert short.dtype == torch.bfloat16 and short.equal(bfloat[1:3])
    empty = map_safetensors_tensor_rows(
        index,
        catalog,
        "opaque",
        4,
        4,
        expected_sha256=anchor,
        max_mapping_bytes=0,
    )
    assert empty.dtype == torch.bfloat16 and empty.shape == (0, 3)


def test_gather_local_safetensors_rows_reuses_a_page_buffer_and_output(
    cached_rows, monkeypatch
):
    from torcharchive import gather_safetensors_numpy_rows_into

    index, _, catalog, anchor, values, _ = cached_rows
    indices = (522, 3, 521, 3, 259)
    arena = np.full((8, 4), -43, dtype=">f4")
    destination = arena[2:7]
    observed = []
    verify = safetensors_rows._verify_row_block

    def checked(name, block, table, data, expected):
        observed.append((block, len(data), id(data.obj)))
        return verify(name, block, table, data, expected)

    monkeypatch.setattr(safetensors_rows, "_verify_row_block", checked)
    assert (
        gather_safetensors_numpy_rows_into(
            index,
            catalog,
            "embedding",
            indices,
            destination,
            expected_sha256=anchor,
        )
        is destination
    )
    expected = values[list(indices)].numpy()
    np.testing.assert_array_equal(destination, expected)
    np.testing.assert_array_equal(arena[:2], -43)
    np.testing.assert_array_equal(arena[7:], -43)
    assert [entry[:2] for entry in observed] == [
        (0, 4096),
        (1, 4096),
        (2, 4096),
    ]
    assert len({pointer for _, _, pointer in observed}) == 1

    before = destination.tobytes()
    with pytest.raises(ValueError, match="row index"):
        gather_safetensors_numpy_rows_into(
            index,
            catalog,
            "embedding",
            [0, -1, 2, 3, 4],
            destination,
            expected_sha256=anchor,
        )
    assert destination.tobytes() == before
    assert len(observed) == 3


def test_gather_local_safetensors_rows_keeps_source_intact_and_rejects_late_digest(
    cached_rows, tmp_path
):
    from torcharchive import gather_safetensors_numpy_rows_into

    index, member, catalog, anchor, expected, _ = cached_rows
    wire = member.read_bytes()
    length = struct.unpack_from("<Q", wire)[0]
    header = json.loads(wire[8 : 8 + length])
    offset = 8 + length + header["embedding"]["data_offsets"][0]
    alternate = tmp_path / "same-safetensors-member"
    os.link(member, alternate)
    mapped = np.memmap(
        alternate, mode="r+", dtype="<f4", offset=offset, shape=(4, 4)
    )
    indices = [525, 7, 526, 7]
    with pytest.raises(
        ArchiveError, match="separate from the Safetensors member"
    ):
        gather_safetensors_numpy_rows_into(
            index, catalog, "embedding", indices, mapped, expected_sha256=anchor
        )
    del mapped
    assert member.read_bytes() == wire
    catalog_bytes = catalog.read_bytes()
    catalog_map = np.memmap(catalog, mode="r+", dtype="<f4", shape=(4, 4))
    with pytest.raises(
        ArchiveError, match="separate from the Safetensors row catalog"
    ):
        gather_safetensors_numpy_rows_into(
            index,
            catalog,
            "embedding",
            indices,
            catalog_map,
            expected_sha256=anchor,
        )
    del catalog_map
    assert catalog.read_bytes() == catalog_bytes

    target = np.full((4, 4), -1, dtype=np.float32)
    bad = offset + 2 * 4096
    member.write_bytes(wire[:bad] + bytes((wire[bad] ^ 1,)) + wire[bad + 1 :])
    with pytest.raises(IntegrityError, match="row block 2"):
        gather_safetensors_numpy_rows_into(
            index, catalog, "embedding", indices, target, expected_sha256=anchor
        )
    np.testing.assert_array_equal(target[[0, 2]], -1)
    np.testing.assert_array_equal(target[[1, 3]], expected[[7, 7]].numpy())
    member.write_bytes(wire)
    gather_safetensors_numpy_rows_into(
        index, catalog, "embedding", indices, target, expected_sha256=anchor
    )
    np.testing.assert_array_equal(target, expected[indices].numpy())


def test_sparse_safetensors_export_publishes_numpy_in_requested_order(
    cached_rows, tmp_path, monkeypatch
):
    from torcharchive import export_safetensors_numpy_rows

    index, member, catalog, anchor, expected, opaque = cached_rows
    output = tmp_path / "selected.npy"
    indices = [524, 13, 524, 257]
    oracle = expected[indices].numpy()

    def no_tensor(*args, **kwargs):
        pytest.fail(
            "Sparse NumPy export should write verified blocks to its staged file"
        )

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", no_tensor)
        assert (
            export_safetensors_numpy_rows(
                index,
                catalog,
                output,
                "embedding",
                indices,
                expected_sha256=anchor,
            )
            == output
        )
    mapped = np.load(output, mmap_mode="r", allow_pickle=False)
    assert not mapped.flags.writeable
    np.testing.assert_array_equal(mapped, oracle)
    del mapped

    opaque_output = tmp_path / "opaque.npy"
    export_safetensors_numpy_rows(
        index,
        catalog,
        opaque_output,
        "opaque",
        [3, 2, 3],
        expected_sha256=anchor,
        allow_opaque=True,
    )
    opaque_values = np.load(opaque_output, mmap_mode="r", allow_pickle=False)
    assert opaque_values.dtype == np.dtype("V2")
    assert (
        opaque_values.tobytes()
        == opaque[[3, 2, 3]].view(torch.uint8).numpy().tobytes()
    )
    del opaque_values

    original_output = output.read_bytes()
    wire = member.read_bytes()
    length = struct.unpack_from("<Q", wire)[0]
    prefix = 8 + length
    row_offset = json.loads(wire[8:prefix])["embedding"]["data_offsets"][0]
    corrupt_at = prefix + row_offset + 2 * 4096
    member.write_bytes(
        wire[:corrupt_at]
        + bytes((wire[corrupt_at] ^ 1,))
        + wire[corrupt_at + 1 :]
    )
    with pytest.raises(IntegrityError, match="row block 2"):
        export_safetensors_numpy_rows(
            index, catalog, output, "embedding", indices, expected_sha256=anchor
        )
    assert output.read_bytes() == original_output
    assert not list(tmp_path.glob(".torcharchive-*"))

    with pytest.raises(ValueError, match="Input and output"):
        export_safetensors_numpy_rows(
            index, catalog, member, "embedding", [1], expected_sha256=anchor
        )
    export_safetensors_numpy_rows(
        index, catalog, output, "embedding", [], expected_sha256=anchor
    )
    assert np.load(output, allow_pickle=False).shape == (0, 4)
