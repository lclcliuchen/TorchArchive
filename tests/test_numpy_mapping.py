import io
import mmap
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
from test_http import endpoint as _http_endpoint

endpoint = _http_endpoint


def test_raw_numpy_mapping_is_read_only_and_outlives_archive_reader(
    tmp_path, monkeypatch
):
    source = tmp_path / "tensor.tza"
    expected = torch.arange(1 << 18, dtype=torch.float32).reshape(512, 512)
    save_state_dict(
        {"prefix": torch.arange(7, dtype=torch.uint8), "data": expected}, source
    )
    with ArchiveReader(source, max_tensor_bytes=1) as reader:
        offset = reader.info("data").offset
        assert offset % mmap.ALLOCATIONGRANULARITY
        position = reader._raw_file.tell()

        def unexpected_read(*args, **kwargs):
            pytest.fail("direct mapping called the standard payload reader")

        monkeypatch.setattr(reader, "iter_bytes", unexpected_read)
        monkeypatch.setattr(reader, "_read_at", unexpected_read)
        observed = reader.map_numpy("data")
        assert reader._raw_file.tell() == position
        assert not observed.flags.owndata and not observed.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            observed.setflags(write=True)
    np.testing.assert_array_equal(observed, expected.numpy())
    assert observed[7][8] == expected[7][8].item()
    np.testing.assert_array_equal(observed[:, ::17], expected.numpy()[:, ::17])


def test_mapping_preserves_opaque_empty_and_scalar_values(tmp_path):
    source = tmp_path / "tensor.tza"
    state = {
        "scalar": torch.tensor(-71, dtype=torch.int16),
        "empty": torch.empty((1, 0, 3), dtype=torch.float64),
        "opaque": torch.arange(6, dtype=torch.bfloat16),
    }
    save_state_dict(state, source)
    with ArchiveReader(source) as reader:
        with pytest.raises(ArchiveError, match="allow_opaque"):
            reader.map_numpy("opaque")
        opaque = reader.map_numpy("opaque", allow_opaque=True)
        assert opaque.dtype == np.dtype("V2")
        assert opaque.tobytes() == b"".join(reader.iter_bytes("opaque"))
        scalar, empty = (reader.map_numpy(name) for name in ("scalar", "empty"))
        assert scalar.shape == () and scalar.item() == -71
        assert empty.shape == (1, 0, 3) and empty.dtype == np.dtype("<f8")
        assert not empty.flags.writeable


def test_mapping_rejects_corrupt_payload_and_truncated_file_before_returning(
    tmp_path,
):
    source = tmp_path / "tensor.tza"
    values = torch.arange(87, dtype=torch.int16)
    save_state_dict({"weight": values}, source)
    with ArchiveReader(source) as reader, source.open("r+b") as edit:
        offset = reader.info("weight").offset
        edit.seek(offset)
        good = edit.read(1)
        edit.seek(offset)
        edit.write(bytes([good[0] ^ 1]))
        edit.flush()
        with pytest.raises(IntegrityError, match="weight.*SHA-256"):
            reader.map_numpy("weight")
        edit.seek(offset)
        edit.write(good)
        edit.flush()
        np.testing.assert_array_equal(
            reader.map_numpy("weight"), values.numpy()
        )
        os.ftruncate(edit.fileno(), offset + 1)
        with pytest.raises(IntegrityError, match="extent"):
            reader.map_numpy("weight")


def test_mapping_rejects_nonlocal_and_encoded_sources_before_payload_read(
    tmp_path, endpoint
):
    path = tmp_path / "model.tza"
    values = {"weight": torch.ones(256)}
    save_state_dict(values, path, compression="zlib")
    with ArchiveReader(path) as compressed:
        with pytest.raises(ArchiveError, match="unencrypted raw"):
            compressed.map_numpy("weight")
    save_state_dict(values, path)
    endpoint.archive = path.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as replica:
        endpoint.requests.clear()
        with pytest.raises(ArchiveError, match="local regular"):
            replica.map_numpy("weight")
        assert not endpoint.requests
    with ArchiveReader.from_file(io.BytesIO(endpoint.archive)) as embedded:
        with pytest.raises(ArchiveError, match="local regular"):
            embedded.map_numpy("weight")


def test_mapping_rejects_a_protected_archive(tmp_path):
    pytest.importorskip("cryptography")
    path = tmp_path / "model.tze"
    key = bytes(range(32))
    save_state_dict({"weight": torch.ones(8)}, path, encryption_key=key)
    with ArchiveReader(path, encryption_key=key) as reader:
        with pytest.raises(ArchiveError, match="unencrypted raw"):
            reader.map_numpy("weight")


def test_raw_mapping_honors_regular_file_region_and_preserves_the_caller_cursor(
    tmp_path,
):
    from torcharchive import ArchiveWriter

    path = tmp_path / "container.bin"
    values = torch.arange(1 << 17, dtype=torch.int16)
    first = b"another record" * 31
    trailing = b"this is outside the archive"
    with path.open("w+b") as file:
        file.write(first)
        start = file.tell()
        with ArchiveWriter.append_to(file) as archive:
            archive.add("mapped", values)
        length = file.tell() - start
        file.write(trailing)
        file.flush()
        file.seek(4)
        with ArchiveReader.from_file(
            file, offset=start, length=length, max_tensor_bytes=1
        ) as reader:
            opened_position = file.tell()
            mapped = reader.map_numpy("mapped")
            assert file.tell() == opened_position
        assert file.tell() == 4
        file.seek(start + length)
        assert file.read() == trailing
    np.testing.assert_array_equal(mapped, values.numpy())


def test_numpy_mapping_rejects_transformed_wrappers_even_with_a_descriptor(
    tmp_path,
):
    class Wrapper(io.BufferedReader):
        pass

    path = tmp_path / "archive.tza"
    save_state_dict({"value": torch.arange(8)}, path)
    with Wrapper(path.open("rb", buffering=0)) as wrapper:
        with ArchiveReader.from_file(wrapper) as reader:
            with pytest.raises(ArchiveError, match="local regular"):
                reader.map_numpy("value")


def test_numpy_batch_maps_one_aligned_span_and_only_checks_selected_tensors(
    tmp_path, monkeypatch
):
    source = tmp_path / "batch.tza"
    states = {
        "first": torch.arange(128, dtype=torch.int16),
        "skipped": torch.ones(1 << 17, dtype=torch.uint8),
        "last": torch.arange(20, dtype=torch.float32).reshape(4, 5),
        "empty": torch.empty(0, dtype=torch.int32),
    }
    save_state_dict(states, source)
    original = mmap.mmap
    observations = []

    def track(file_descriptor, length, *, access, offset):
        observations.append((offset, length, access))
        return original(file_descriptor, length, access=access, offset=offset)

    monkeypatch.setattr(mmap, "mmap", track)
    with ArchiveReader(source) as reader:
        start = reader.info("first").offset
        stop = reader.info("last").offset + reader.info("last").nbytes
        base = start - start % mmap.ALLOCATIONGRANULARITY
        span = stop - base
        with pytest.raises(ArchiveError, match="exceeding the limit"):
            reader.map_numpy_many(("first", "last"), max_mapping_bytes=span - 1)
        assert not observations
        with pytest.raises(ArchiveError, match="more than once"):
            reader.map_numpy_many(("first", "first"))
        with pytest.raises(ValueError, match="mapping byte limit"):
            reader.map_numpy_many(("first",), max_mapping_bytes=-1)
        assert not observations

        assert reader.map_numpy_many((), max_mapping_bytes=0) == {}
        empty = reader.map_numpy_many("empty", max_mapping_bytes=0)["empty"]
        assert not empty.flags.writeable and not observations

        with source.open("r+b") as edit:
            edit.seek(reader.info("skipped").offset)
            edit.write(b"\x05")
        names = ("last", "first", "empty")
        selected = reader.map_numpy_many(names, max_mapping_bytes=span)
        assert list(selected) == list(names)
        assert observations == [(base, span, mmap.ACCESS_READ)]
    for name in names:
        np.testing.assert_array_equal(selected[name], states[name].numpy())


def test_numpy_batch_closes_failed_mapping_on_last_selected_digest(
    tmp_path, monkeypatch
):
    source = tmp_path / "batch.tza"
    values = torch.arange(41, dtype=torch.int32)
    save_state_dict({"first": values, "last": values + 7}, source)
    mappings = []
    original = mmap.mmap

    def track(*args, **kwargs):
        opened = original(*args, **kwargs)
        mappings.append(opened)
        return opened

    monkeypatch.setattr(mmap, "mmap", track)
    with ArchiveReader(source) as reader:
        end = reader.info("last").offset + reader.info("last").nbytes
        with source.open("r+b") as edited:
            edited.seek(end - 1)
            changed = edited.read(1)
            edited.seek(end - 1)
            edited.write(bytes([changed[0] ^ 1]))
        with pytest.raises(IntegrityError, match="last.*SHA-256"):
            reader.map_numpy_many()
        assert len(mappings) == 1 and mappings[0].closed
        assert reader.map_numpy("first").sum() == values.sum()


def test_numpy_mapping_rejects_an_inode_revision_change_during_verification(
    tmp_path, monkeypatch
):
    from torcharchive import _mapped_numpy

    source = tmp_path / "batch.tza"
    save_state_dict({"data": torch.arange(7)}, source)
    original = _mapped_numpy._check_digest

    def change_revision(info, data):
        original(info, data)
        observed = source.stat()
        os.utime(
            source, ns=(observed.st_atime_ns, observed.st_mtime_ns + 2000000000)
        )

    with ArchiveReader(source) as reader:
        monkeypatch.setattr(_mapped_numpy, "_check_digest", change_revision)
        with pytest.raises(IntegrityError, match="changed while mapping"):
            reader.map_numpy("data")


def test_local_shards_open_each_selected_file_once_and_preserve_requested_order(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    from torcharchive import ShardedArchiveReader, split_archive

    source, manifest = tmp_path / "state.tza", tmp_path / "state.tzm"
    values = {
        "first": torch.arange(32, dtype=torch.int16),
        "second": torch.arange(16, dtype=torch.float32),
        "separate": torch.arange(20, dtype=torch.int32),
        "unspecified": torch.ones(128, dtype=torch.uint8),
    }
    save_state_dict(values, source)
    split_archive(source, manifest, max_shard_bytes=128)
    names = ("separate", "second", "first")
    opened = []
    with ShardedArchiveReader(manifest, max_tensor_bytes=1) as reader:
        assert len(reader.shard_files) == 3
        reader.shard_files[-1].write_bytes(b"unselected shard is truncated")
        original = reader._open

        @contextmanager
        def count(filename):
            opened.append(filename)
            with original(filename) as admitted:
                yield admitted

        monkeypatch.setattr(reader, "_open", count)
        mapped = reader.map_numpy_many(names, max_shard_mapping_bytes=1024)
        assert opened == [
            reader.info("separate").shard,
            reader.info("second").shard,
        ]
        assert not reader._open_archives
        assert list(mapped) == list(names)
        with pytest.raises(ArchiveError, match="exceeding the limit"):
            reader.map_numpy("first", max_mapping_bytes=8)
        with pytest.raises(IntegrityError, match="SHA-256"):
            reader.map_numpy_many(names + ("unspecified",))
    for name, value in mapped.items():
        assert not value.flags.writeable
        np.testing.assert_array_equal(value, values[name].numpy())
