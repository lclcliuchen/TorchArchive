from contextlib import closing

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


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_direct_numpy_stream_shapes_and_dtypes_without_pytorch_allocation(
    tmp_path, monkeypatch, compression
):
    state = {
        "complex": torch.tensor(-7 + 2j, dtype=torch.complex64),
        "strided": torch.arange(20, dtype=torch.int16).reshape(4, 5).T,
        "empty": torch.empty((0, 3), dtype=torch.float32),
        "flags": torch.tensor([True, False]),
    }
    path = tmp_path / "state.tza"
    save_state_dict(state, path, compression=compression)
    expected = {name: tensor.numpy() for name, tensor in state.items()}

    def allocation_attempt(*args, **kwargs):
        pytest.fail("A direct NumPy stream allocated a PyTorch tensor")

    monkeypatch.setattr(torch, "empty", allocation_attempt)
    with ArchiveReader(path) as reader:
        actual = dict(reader.iter_numpy_arrays(list(reversed(state))))
    assert list(actual) == list(reversed(state))
    for name, array in actual.items():
        assert array.shape == expected[name].shape
        assert array.dtype == expected[name].dtype
        assert array.flags.c_contiguous and array.flags.writeable
        assert array.tobytes() == expected[name].tobytes()


def test_numpy_stream_supports_opaque_values_by_explicit_opt_in(tmp_path):
    path = tmp_path / "opaque.tza"
    tensor = torch.tensor([[1, -2], [0, 0.5]], dtype=torch.bfloat16)
    only = torch.empty((0, 3), dtype=torch.bfloat16)
    save_state_dict({"opaque": tensor, "empty": only}, path)
    with ArchiveReader(path) as reader:
        with pytest.raises(ArchiveError, match="requires allow_opaque"):
            next(reader.iter_numpy_arrays("opaque"))
        actual = dict(reader.iter_numpy_arrays(allow_opaque=True))
        assert actual["opaque"].dtype == np.dtype("V2")
        assert actual["opaque"].shape == (2, 2)
        assert actual["opaque"].tobytes() == b"".join(
            reader.iter_bytes("opaque")
        )
        assert actual["empty"].dtype == np.dtype("V2")
        assert actual["empty"].shape == (0, 3)
        assert not reader._tensor_streams
    with ArchiveReader(path, max_tensor_bytes=4) as reader:
        with pytest.raises(ArchiveError, match="materialization limit"):
            next(reader.iter_numpy_arrays("opaque", allow_opaque=True))


def test_numpy_stream_shares_batched_remote_protocol_and_verifies_before_yield(
    tmp_path, endpoint
):
    path = tmp_path / "state.tza"
    good = torch.arange(13, dtype=torch.float64)
    bad = torch.ones(129, dtype=torch.float32)
    save_state_dict({"good": good, "bad": bad}, path)
    endpoint.archive = path.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as reader:
        offset = reader.info("bad").offset
        changed = bytearray(endpoint.archive)
        changed[offset] ^= 1
        endpoint.archive = bytes(changed)
        endpoint.requests.clear()
        with closing(reader.iter_numpy_arrays()) as stream:
            name, array = next(stream)
            assert name == "good" and np.array_equal(array, good.numpy())
            with pytest.raises(IntegrityError, match="bad"):
                next(stream)
        assert len(endpoint.requests) == 1
        assert endpoint.requests[0][2] == endpoint.etag
        assert not reader._tensor_streams
        assert np.array_equal(
            dict(reader.iter_numpy_arrays("good"))["good"], good.numpy()
        )


def test_sharded_numpy_stream_checks_selected_shards_without_torch_materialization(
    tmp_path, monkeypatch
):
    from torcharchive import ShardedArchiveReader, split_archive

    path, manifest = tmp_path / "source.tza", tmp_path / "checkpoint.tzm"
    state = {
        "first": torch.arange(16, dtype=torch.float32),
        "unused": torch.arange(16, dtype=torch.float32),
        "last": torch.arange(16, dtype=torch.float32) - 5,
    }
    save_state_dict(state, path)
    split_archive(path, manifest, max_shard_bytes=64)
    expected = {name: tensor.numpy() for name, tensor in state.items()}

    def allocation_attempt(*args, **kwargs):
        pytest.fail("A direct NumPy stream allocated a PyTorch tensor")

    monkeypatch.setattr(torch, "empty", allocation_attempt)
    with ShardedArchiveReader(manifest) as reader:
        reader.shard_files[1].write_bytes(b"damaged unused shard")
        actual = dict(reader.iter_numpy_arrays(["last", "first"]))
        assert list(actual) == ["last", "first"]
        assert all(
            np.array_equal(array, expected[name])
            for name, array in actual.items()
        )
        with pytest.raises(IntegrityError):
            dict(reader.iter_numpy_arrays())
        with closing(reader.iter_numpy_arrays("first")) as stream:
            assert next(stream)[0] == "first"
        assert not reader._open_archives


def test_sharded_numpy_stream_reads_pinned_remote_ranges(tmp_path):
    import hashlib

    from torcharchive import RemoteShardedArchiveReader
    from test_remote_shards import _endpoint, _fixture

    manifest, shards, state = _fixture(tmp_path)
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with _endpoint(manifest, shards) as (origin, paths, records, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            expected_manifest_sha256=anchor,
            range_only=True,
        ) as reader:
            actual = dict(reader.iter_numpy_arrays("right"))
        assert list(actual) == ["right"]
        assert np.array_equal(actual["right"], state["right"].numpy())
        assert {item[1] for item in requests} == {paths[0], paths[-1]}
        assert sum(item[4] for item in requests) < sum(
            map(len, records.values())
        )
