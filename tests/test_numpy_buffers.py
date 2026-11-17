import hashlib
from contextlib import ExitStack, closing

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    RemoteShardedArchiveReader,
    ShardedArchiveReader,
    save_state_dict,
)
from torcharchive.archive import CHUNK_BYTES
from test_http import endpoint as _http_endpoint
from test_raw_readinto import _TrackedFile
from test_remote_shards import _endpoint, _fixture

endpoint = _http_endpoint


def test_raw_numpy_read_uses_a_caller_memmap_without_allocating_full_output(
    tmp_path, monkeypatch
):
    source, target = tmp_path / "source.tza", tmp_path / "array.npy"
    size = CHUNK_BYTES + 129
    expected = torch.arange(size, dtype=torch.uint8).numpy()
    save_state_dict({"weight": torch.from_numpy(expected)}, source)
    mapped = np.lib.format.open_memmap(
        target, mode="w+", dtype=expected.dtype, shape=(size + 2,)
    )
    mapped.fill(47)
    output = mapped[1:-1]

    def reject_allocation(*args, **kwargs):
        pytest.fail("Reading into a mapped array must not allocate the output")

    with ArchiveReader._from_stream(_TrackedFile(source), None) as reader:
        with monkeypatch.context() as guard:
            guard.setattr(torch, "empty", reject_allocation)
            guard.setattr(torch, "from_numpy", reject_allocation)
            guard.setattr(np, "empty", reject_allocation)
            guard.setattr(reader, "iter_bytes", reject_allocation)
            assert reader.read_numpy_into("weight", output) is output
        assert max(reader._file.readinto_sizes) == CHUNK_BYTES
        assert len(reader._file.readinto_sizes) > 2
    mapped.flush()
    reopened = np.load(target, mmap_mode="r", allow_pickle=False)
    assert reopened[[0, -1]].tolist() == [47, 47]
    np.testing.assert_array_equal(reopened[1:-1], expected)


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_numpy_buffer_decoding_preserves_explicit_byte_order_and_opaque_items(
    tmp_path, compression
):
    source = tmp_path / "source.tza"
    complex_value = torch.tensor(-7 + 2j, dtype=torch.complex64)
    int_values = torch.tensor([[1, -2], [300, -700]], dtype=torch.int16)
    opaque = torch.tensor([-4, 5], dtype=torch.bfloat16)
    save_state_dict(
        {
            "complex": complex_value,
            "ints": int_values,
            "opaque": opaque,
            "empty": torch.empty(0, 3),
        },
        source,
        compression=compression,
    )
    with ArchiveReader(source, max_tensor_bytes=1) as reader:
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.read("complex")
        for name, expected, dtype in (
            ("complex", complex_value.numpy(), ">c8"),
            ("ints", int_values.numpy(), ">i2"),
            ("ints", int_values.numpy(), "<i2"),
        ):
            out = np.empty(expected.shape, dtype=dtype)
            assert reader.read_numpy_into(name, out) is out
            assert out.dtype == np.dtype(dtype)
            assert out.tobytes() == expected.astype(dtype).tobytes()
        out = np.zeros((2,), dtype="V2")
        with pytest.raises(ArchiveError, match="requires allow_opaque"):
            reader.read_numpy_into("opaque", out)
        assert out.tobytes() == bytes(4)
        assert reader.read_numpy_into("opaque", out, allow_opaque=True) is out
        assert out.tobytes() == b"".join(reader.iter_bytes("opaque"))
        empty = np.empty((0, 3), dtype=">f4")
        assert reader.read_numpy_into("empty", empty) is empty


def test_invalid_output_and_unselected_tensor_do_not_fetch_remote_payload(
    tmp_path, endpoint
):
    path = tmp_path / "archive.tza"
    expected = torch.arange(20, dtype=torch.int16).reshape(4, 5)
    save_state_dict(
        {"weight": expected, "skipped": expected + 20},
        path,
        compression="zlib",
    )
    endpoint.archive = path.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as reader:
        info = reader.info("weight")
        output = np.full((4, 5), -1, dtype=np.int16)
        output.setflags(write=False)
        endpoint.requests.clear()
        for invalid in (np.empty((5, 4), dtype=np.int16), output.astype("u2")):
            with pytest.raises(ArchiveError, match="shape or dtype"):
                reader.read_numpy_into("weight", invalid)
        for invalid in (output, np.empty((5, 4), dtype=np.int16).T):
            with pytest.raises(ArchiveError, match="writable and C-contiguous"):
                reader.read_numpy_into("weight", invalid)
        with pytest.raises(TypeError, match="NumPy array"):
            reader.read_numpy_into("weight", memoryview(output))
        assert not endpoint.requests
        output.setflags(write=True)
        reader.read_numpy_into("weight", output)
        assert [item[:3] for item in endpoint.requests] == [
            (info.offset, info.offset + info.stored_nbytes - 1, endpoint.etag)
        ]
    np.testing.assert_array_equal(output, expected.numpy())


def test_numpy_buffer_raises_on_late_digest_failure_and_allows_refill(
    tmp_path, endpoint
):
    path = tmp_path / "archive.tza"
    expected = torch.arange(CHUNK_BYTES + 31, dtype=torch.uint8)
    save_state_dict({"weight": expected}, path)
    original = path.read_bytes()
    endpoint.archive = original
    output = np.full(expected.shape, 200, dtype=np.uint8)
    with ArchiveReader(endpoint.url, http=True) as reader:
        info = reader.info("weight")
        changed = bytearray(original)
        changed[info.offset + info.nbytes - 1] ^= 1
        endpoint.archive = changed
        with pytest.raises(IntegrityError, match="weight.*SHA-256"):
            reader.read_numpy_into("weight", output)
        np.testing.assert_array_equal(output[:-1], expected.numpy()[:-1])
        assert output[-1] == expected.numpy()[-1] ^ 1
        endpoint.archive = original
        assert reader.read_numpy_into("weight", output) is output
    np.testing.assert_array_equal(output, expected.numpy())


def test_local_sharded_numpy_reuses_a_map_and_ignores_unselected_shards(
    tmp_path,
):
    manifest, shards, state = _fixture(tmp_path)
    values = state["big"].numpy()
    mapped = np.lib.format.open_memmap(
        tmp_path / "weights.npy",
        mode="w+",
        dtype=values.dtype,
        shape=values.shape,
    )
    shards[-1].write_bytes(b"damaged unused shard")
    with ShardedArchiveReader(manifest, max_tensor_bytes=1) as reader:
        with pytest.raises(ArchiveError, match="shape or dtype"):
            reader.read_numpy_into("right", np.empty((0,), dtype=np.int16))
        assert reader.read_numpy_into("big", mapped) is mapped
        with pytest.raises(IntegrityError, match="size or SHA-256"):
            reader.read_numpy_into("right", np.empty((10,), dtype=np.int16))
        assert not reader._open_archives
    np.testing.assert_array_equal(mapped, values)


@pytest.mark.parametrize("s3", [False, True])
def test_range_shard_numpy_validates_output_before_fetching_and_checks_digest(
    tmp_path, s3
):
    manifest, shards, state = _fixture(tmp_path)
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with ArchiveReader(shards[0]) as archive:
        tensor = archive.info("left")
    span = f"bytes={tensor.offset}-{tensor.offset + tensor.nbytes - 1}"
    with (
        _endpoint(manifest, shards, s3=s3) as (
            origin,
            paths,
            data,
            faults,
            requests,
        ),
        ExitStack() as resources,
    ):
        if s3:
            boto3 = pytest.importorskip("boto3")
            from botocore.config import Config

            client = resources.enter_context(
                closing(
                    boto3.client(
                        "s3",
                        endpoint_url=origin,
                        region_name="us-east-1",
                        aws_access_key_id="test",
                        aws_secret_access_key="test",
                        config=Config(s3={"addressing_style": "path"}),
                    )
                )
            )
            uri = (
                "s3://private-bucket/checkpoints/model.tzm?versionId=version-0"
            )
            options = {"s3": True, "s3_client": client}
        else:
            uri = origin + paths[0]
            options = {"http": True}

        with RemoteShardedArchiveReader(
            uri,
            range_only=True,
            expected_manifest_sha256=pin,
            max_tensor_bytes=1,
            **options,
        ) as reader:
            requests.clear()
            with pytest.raises(ArchiveError, match="shape or dtype"):
                reader.read_numpy_into("left", np.empty(32, dtype="i4"))
            assert not requests
            output = np.empty(32, dtype=">f4")
            assert reader.read_numpy_into("left", output) is output
            assert {item[1] for item in requests} == {paths[1]}
            (payload,) = [item for item in requests if item[2] == span]
            assert payload[3] and payload[4] == output.nbytes
            if s3:
                assert payload[5] == "versionId=version-1"
            np.testing.assert_array_equal(output, state["left"].numpy())
            assert not reader._range_archives

            good = data[paths[1]]
            damaged = bytearray(good)
            damaged[tensor.offset + tensor.nbytes - 1] ^= 1
            data[paths[1]] = damaged
            with pytest.raises(IntegrityError, match="left.*SHA-256"):
                reader.read_numpy_into("left", output)
            assert not reader._range_archives
            data[paths[1]] = good
            assert reader.read_numpy_into("left", output) is output
            faults[paths[1]] = "revision"
            output.fill(-9)
            with pytest.raises(IntegrityError, match="changed"):
                reader.read_numpy_into("left", output)
            assert (output == -9).all()
            assert not reader._range_archives
            faults.clear()
            reader.read_numpy_into("left", output)
        np.testing.assert_array_equal(output, state["left"].numpy())


def test_numpy_batch_loads_disjoint_mapped_views_in_one_http_range(
    tmp_path, endpoint
):
    source, mapped_path = tmp_path / "weights.tza", tmp_path / "values.npy"
    values = {
        "first": torch.arange(64, dtype=torch.float32),
        "second": torch.arange(64, dtype=torch.float32) + 100,
        "third": torch.arange(64, dtype=torch.float32) + 200,
        "unused": torch.arange(8192, dtype=torch.float32),
    }
    save_state_dict(values, source)
    endpoint.archive = source.read_bytes()
    mapping = np.lib.format.open_memmap(
        mapped_path, mode="w+", dtype=">f4", shape=(194,)
    )
    mapping.fill(-1)
    outputs = {
        "third": mapping[129:193],
        "first": mapping[1:65],
        "second": mapping[65:129],
    }
    with ArchiveReader(endpoint.url, http=True, max_tensor_bytes=1) as reader:
        endpoint.requests.clear()
        assert reader.read_numpy_into_many({}) == {}
        with pytest.raises(ArchiveError, match="overlap"):
            reader.read_numpy_into_many(
                {"first": outputs["first"], "second": mapping[2:66]}
            )
        with pytest.raises(ArchiveError, match="shape or dtype"):
            reader.read_numpy_into_many(
                {"first": outputs["first"], "third": mapping[:2]}
            )
        assert not endpoint.requests
        assert (mapping == -1).all()
        assert reader.read_numpy_into_many(outputs) is outputs
        first, last = reader.info("first"), reader.info("third")
        assert [item[:3] for item in endpoint.requests] == [
            (first.offset, last.offset + last.stored_nbytes - 1, endpoint.etag)
        ]
    assert mapping[0] == mapping[-1] == -1
    for name, output in outputs.items():
        np.testing.assert_array_equal(output, values[name].numpy())


def test_numpy_batch_checks_each_digest_and_can_refill_a_disposable_arena(
    tmp_path, endpoint
):
    path = tmp_path / "weights.tza"
    tensors = {"good": torch.arange(12), "last": torch.arange(12) + 100}
    save_state_dict(tensors, path)
    original = path.read_bytes()
    endpoint.archive = original
    arena = np.full((2, 12), -7, dtype=np.int64)
    outputs = {"last": arena[1], "good": arena[0]}
    with ArchiveReader(endpoint.url, http=True) as reader:
        last = reader.info("last")
        corrupted = bytearray(original)
        corrupted[last.offset + last.nbytes - 1] ^= 1
        endpoint.archive = corrupted
        with pytest.raises(IntegrityError, match="last.*SHA-256"):
            reader.read_numpy_into_many(outputs)
        np.testing.assert_array_equal(arena[0], tensors["good"].numpy())
        endpoint.archive = original
        reader.read_numpy_into_many(outputs)
    np.testing.assert_array_equal(arena[1], tensors["last"].numpy())


def test_sharded_numpy_batch_groups_one_pinned_open_per_selected_shard(
    tmp_path,
):
    manifest, shards, state = _fixture(tmp_path)
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    destinations = {
        name: np.full(state[name].shape, -3, dtype=state[name].numpy().dtype)
        for name in ("scalar", "right", "left")
    }
    with ArchiveReader(shards[0]) as archive:
        left = archive.info("left")
        scalar = archive.info("scalar")
        span = f"bytes={left.offset}-{scalar.offset + scalar.stored_nbytes - 1}"
    with _endpoint(manifest, shards) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=pin,
            max_tensor_bytes=1,
        ) as reader:
            requests.clear()
            with pytest.raises(ArchiveError, match="shape or dtype"):
                reader.read_numpy_into_many(
                    {**destinations, "big": np.empty(1)}
                )
            assert not requests
            assert reader.read_numpy_into_many(destinations) is destinations
            assert {item[1] for item in requests} == {paths[1], paths[3]}
            for selected_shard in (paths[1], paths[3]):
                assert (
                    len(
                        [
                            item
                            for item in requests
                            if item[1] == selected_shard and item[3] is None
                        ]
                    )
                    == 1
                )
            assert [item[4] for item in requests if item[2] == span] == [
                left.nbytes + scalar.nbytes
            ]
            assert not reader._range_archives
    for name, destination in destinations.items():
        np.testing.assert_array_equal(destination, state[name].numpy())
