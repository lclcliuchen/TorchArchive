import os

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive.archive import CHUNK_BYTES
from torcharchive.cli import main
from test_http import endpoint as _http_endpoint

endpoint = _http_endpoint


def test_numpy_export_streams_a_named_array_to_a_standard_mappable_file(
    tmp_path, endpoint, monkeypatch
):
    source, target = tmp_path / "source.tza", tmp_path / "values.npy"
    expected = torch.arange(CHUNK_BYTES // 4 + 24, dtype=torch.int32)
    expected = expected.reshape(4, -1)
    save_state_dict({"weight": expected, "other": expected + 5}, source)
    endpoint.archive = source.read_bytes()
    chunk_sizes = []
    allocated = np.empty

    def scalar_only(shape, *args, **kwargs):
        assert shape == (), "Only scalar shape validation may allocate an array"
        return allocated(shape, *args, **kwargs)

    def reject_tensor(*args, **kwargs):
        pytest.fail("NumPy export must not materialize the tensor in PyTorch")

    with ArchiveReader(
        endpoint.url, http=True, max_tensor_bytes=1, prefetch_workers=2
    ) as reader:
        info = reader.info("weight")
        endpoint.requests.clear()
        original = reader.iter_bytes

        def trace(name):
            for chunk in original(name):
                chunk_sizes.append(len(chunk))
                yield chunk

        with monkeypatch.context() as guard:
            guard.setattr(torch, "empty", reject_tensor)
            guard.setattr(np, "empty", scalar_only)
            guard.setattr(reader, "iter_bytes", trace)
            assert reader.export_numpy_array("weight", target) == target

        expected_offset = info.offset
        for start, end, etag, *_ in sorted(endpoint.requests):
            assert start == expected_offset and etag == endpoint.etag
            expected_offset = end + 1
        assert expected_offset == info.offset + info.stored_nbytes

    actual = np.load(target, mmap_mode="r", allow_pickle=False)
    assert actual.dtype == np.dtype("<i4")
    assert chunk_sizes == [CHUNK_BYTES, 96]
    np.testing.assert_array_equal(actual, expected.numpy())


def test_numpy_export_does_not_publish_corrupted_data_or_replace_the_source(
    tmp_path, endpoint
):
    source, target, alias = (
        tmp_path / "source.tza",
        tmp_path / "values.npy",
        tmp_path / "input-hardlink",
    )
    expected = torch.arange(CHUNK_BYTES + 29, dtype=torch.uint8)
    save_state_dict({"weight": expected}, source)
    os.link(source, alias)
    original = source.read_bytes()
    np.save(target, np.array([1, 2]))
    incumbent = target.read_bytes()
    with ArchiveReader(source) as reader:
        for same in (source, alias):
            with pytest.raises(ValueError, match="separate files"):
                reader.export_numpy_array("weight", same)
        offset = reader.info("weight").offset + expected.numel() - 1
    assert source.read_bytes() == alias.read_bytes() == original

    endpoint.archive = original
    with ArchiveReader(endpoint.url, http=True) as reader:
        damaged = bytearray(original)
        damaged[offset] ^= 1
        endpoint.archive = damaged
        with pytest.raises(IntegrityError, match="weight.*SHA-256"):
            reader.export_numpy_array("weight", target)
        assert target.read_bytes() == incumbent
        assert not list(tmp_path.glob(".torcharchive-*"))
        endpoint.archive = original
        reader.export_numpy_array("weight", target)
    np.testing.assert_array_equal(np.load(target, allow_pickle=False), expected)


def test_numpy_export_requires_plaintext_and_opaque_opt_in(tmp_path):
    pytest.importorskip("cryptography")
    source, target = tmp_path / "encrypted.tza", tmp_path / "value.npy"
    key = bytes(range(32))
    save_state_dict(
        {
            "value": torch.tensor(3.125, dtype=torch.bfloat16),
            "empty": torch.empty((3, 0), dtype=torch.float32),
        },
        source,
        compression="zlib",
        encryption_key=key,
    )
    with ArchiveReader(source, encryption_key=key) as reader:
        with pytest.raises(ArchiveError, match="plaintext_output=True"):
            reader.export_numpy_array("value", target, allow_opaque=True)
        with pytest.raises(ArchiveError, match="requires allow_opaque"):
            reader.export_numpy_array("value", target, plaintext_output=True)
        assert not target.exists()
        reader.export_numpy_array(
            "value", target, allow_opaque=True, plaintext_output=True
        )
        scalar = np.load(target, mmap_mode="r", allow_pickle=False)
        assert scalar.shape == () and scalar.dtype == np.dtype("V2")
        assert scalar.tobytes() == b"".join(reader.iter_bytes("value"))
        reader.export_numpy_array("empty", target, plaintext_output=True)
        empty = np.load(target, mmap_mode="r", allow_pickle=False)
        assert empty.shape == (3, 0) and empty.dtype == np.dtype("<f4")


def test_cli_exports_an_explicit_plaintext_array_from_a_pinned_archive(
    tmp_path, endpoint, capsys
):
    pytest.importorskip("cryptography")
    source, target, key_path = (
        tmp_path / "archive.tza",
        tmp_path / "weight.npy",
        tmp_path / "key.bin",
    )
    key = bytes(range(32))
    key_path.write_bytes(key)
    save_state_dict(
        {"weight": torch.tensor([1, -2], dtype=torch.bfloat16)},
        source,
        encryption_key=key,
    )
    endpoint.archive = source.read_bytes()
    with ArchiveReader(source, encryption_key=key) as reader:
        digest = reader.index_sha256
        expected = b"".join(reader.iter_bytes("weight"))
    command = [
        "export-numpy",
        endpoint.url,
        str(target),
        "weight",
        "--http",
        "--key-file",
        str(key_path),
        "--allow-opaque",
        "--expected-index-sha256",
    ]
    np.save(target, np.array([2.5]))
    incumbent = target.read_bytes()
    with pytest.raises(SystemExit, match="1"):
        main([*command, digest])
    assert "requires plaintext_output=True" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="1"):
        main([*command, "1" * 64, "--plaintext-output"])
    assert "index does not match its trusted SHA-256" in capsys.readouterr().err
    assert target.read_bytes() == incumbent
    main([*command, digest, "--plaintext-output"])
    output = np.load(target, mmap_mode="r", allow_pickle=False)
    assert output.dtype == np.dtype("V2") and output.tobytes() == expected
