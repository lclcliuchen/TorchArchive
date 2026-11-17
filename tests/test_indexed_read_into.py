import hashlib

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    RemoteSafetensorsIndexReader,
    RemoteShardedArchiveReader,
    ShardedArchiveReader,
    save_state_dict,
    shards,
    split_archive,
)
from test_remote_shard_ranges import _checkpoint
from test_remote_shards import _endpoint, _fixture
from test_safetensors_remote import FIRST, THIRD, _extent, _parts
from test_safetensors_remote import official_checkpoint as _official_checkpoint
from test_safetensors_remote import storage_server as _storage_server

official_checkpoint = _official_checkpoint
storage_server = _storage_server


@pytest.mark.parametrize("transactional", [True, False])
def test_local_shards_can_load_separate_views_of_the_same_cpu_buffer(
    tmp_path, transactional
):
    values = {
        "first": torch.arange(7, dtype=torch.int16),
        "second": torch.arange(7, dtype=torch.int16) + 9,
    }
    native, manifest = tmp_path / "model.tza", tmp_path / "model.tzm"
    save_state_dict(values, native)
    split_archive(native, manifest, max_shard_bytes=14)
    backing = torch.full((16,), -1, dtype=torch.int16)
    with ShardedArchiveReader(manifest, max_tensor_bytes=1) as source:
        assert len(source.shard_files) == 2
        source.read_into("second", backing[8:15], transactional=transactional)
        assert backing[:8].tolist() == [-1] * 8
        source.read_into("first", backing[:7], transactional=transactional)
    assert torch.equal(backing[:7], values["first"])
    assert torch.equal(backing[8:15], values["second"])
    assert backing[7].item() == backing[-1].item() == -1


def test_late_shard_revision_failure_precedes_destination_publication(
    tmp_path, monkeypatch
):
    manifest, _, _, expected = _checkpoint(tmp_path)
    output = torch.full_like(expected, -1)
    assert_unchanged = shards._assert_unchanged

    def late_revision(file, initial, message):
        if message == "Shard file 'shard-00001.tza' changed during read":
            raise IntegrityError(message)
        assert_unchanged(file, initial, message)

    monkeypatch.setattr(shards, "_assert_unchanged", late_revision)
    with ShardedArchiveReader(manifest) as source:
        with pytest.raises(IntegrityError, match="changed during read"):
            source.read_into("selected", output)
    assert output.tolist() == [-1] * len(expected)


@pytest.mark.parametrize("transactional", [True, False])
def test_remote_shards_read_into_uses_only_selected_verified_ranges(
    tmp_path, transactional
):
    manifest, files, anchor, expected = _checkpoint(tmp_path)
    output = torch.zeros_like(expected)
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=anchor,
            max_tensor_bytes=1,
        ) as source:
            assert (
                source.read_into(
                    "selected", output, transactional=transactional
                )
                is output
            )
        assert torch.equal(output, expected)
        assert 0 < sum(row[4] for row in requests if row[1] == paths[1]) < 1024


def test_safetensors_read_into_checks_pinned_digest_before_mutating_buffer(
    storage_server,
    official_checkpoint,
):
    values, _, anchor = official_checkpoint
    weight = values["weight"]
    checksum = hashlib.sha256(weight.numpy().tobytes()).hexdigest()
    result = torch.empty_like(weight)
    with RemoteSafetensorsIndexReader(
        storage_server.index,
        http=True,
        expected_index_sha256=anchor,
        tensor_sha256={"weight": checksum},
        max_tensor_bytes=1,
        max_selection_bytes=1,
    ) as source:
        assert source.read_into("weight", result) is result
        assert torch.equal(result, weight)
        result.zero_()
        assert source.read_into("weight", result, transactional=False) is result
        assert torch.equal(result, weight)
        assert not _parts(storage_server, THIRD)
        physical = bytearray(storage_server.objects[FIRST].data)
        begin, end = _extent(physical, "weight")
        assert (begin, end - 1) in [
            item[:2] for item in _parts(storage_server, FIRST)
        ]
        physical[end - 1] ^= 1
        storage_server.objects[FIRST].data = bytes(physical)
        result.fill_(-11)
        with pytest.raises(IntegrityError, match="SHA-256"):
            source.read_into("weight", result)
        assert torch.equal(result, torch.full_like(weight, -11))


@pytest.mark.parametrize("transactional", [True, False])
def test_batch_shard_selection_opens_each_required_shard_once(
    tmp_path, monkeypatch, transactional
):
    manifest, _, values = _fixture(tmp_path)
    output = {
        name: torch.zeros_like(values[name])
        for name in ("left", "right", "scalar")
    }
    with ShardedArchiveReader(manifest, max_tensor_bytes=1) as source:
        expected_shards = {source.info(name).shard for name in output}
        sentinels = source.info("big").shard
        observed = []
        open_shard = source._open

        def track_shard(filename, **kwargs):
            observed.append(filename)
            return open_shard(filename, **kwargs)

        monkeypatch.setattr(source, "_open", track_shard)
        assert (
            source.read_into_many(output, transactional=transactional) is output
        )
        assert len(observed) == len(expected_shards) == 2
        assert set(observed) == expected_shards and sentinels not in observed
    assert all(
        torch.equal(result, values[name]) for name, result in output.items()
    )


@pytest.mark.parametrize("transactional", [True, False])
def test_http_batch_shard_corruption_checks_selected_payloads(
    tmp_path, transactional
):
    manifest, files, values = _fixture(tmp_path)
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with ArchiveReader(files[-1]) as last:
        offset = last.info("right").offset
    output = {
        name: torch.zeros_like(values[name])
        for name in ("right", "scalar", "left")
    }
    with _endpoint(manifest, files) as (origin, paths, data, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            expected_manifest_sha256=anchor,
            range_only=True,
            max_tensor_bytes=1,
        ) as source:
            original = data[paths[-1]]
            corrupted = bytearray(original)
            corrupted[offset] ^= 1
            data[paths[-1]] = bytes(corrupted)
            with pytest.raises(IntegrityError, match="right"):
                source.read_into_many(output, transactional=transactional)
            if transactional:
                assert all(
                    torch.count_nonzero(value) == 0 for value in output.values()
                )
            else:
                assert output["left"].equal(values["left"])
                assert output["scalar"].equal(values["scalar"])
            assert {entry[1] for entry in requests} == {
                paths[0],
                paths[1],
                paths[3],
            }
            data[paths[-1]] = original
            source.read_into_many(output)
    assert all(
        torch.equal(result, values[name]) for name, result in output.items()
    )


def test_replay_batch_rolls_back_previous_cpu_buffer_after_late_remote_shard_change(
    tmp_path, monkeypatch
):
    manifest, files, values = _fixture(tmp_path)
    fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
    output = {
        name: torch.full_like(values[name], -1) for name in ("left", "right")
    }
    with _endpoint(manifest, files) as (origin, paths, _, faults, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=fingerprint,
            max_tensor_bytes=1,
        ) as source:
            open_shard = source._open
            right_shard = source.info("right").shard
            right_visits = 0

            def change_right_shard(filename):
                nonlocal right_visits
                if filename == right_shard:
                    right_visits += 1
                    if right_visits == 2:
                        assert output["left"].equal(values["left"])
                        faults[paths[-1]] = "revision"
                return open_shard(filename)

            monkeypatch.setattr(source, "_open", change_right_shard)
            with pytest.raises(IntegrityError, match="changed"):
                source.read_into_many(
                    output,
                    stage_payloads=False,
                    max_journal_bytes=sum(
                        value.nbytes for value in output.values()
                    ),
                )
            assert right_visits == 2
        assert {entry[1] for entry in requests} == {
            paths[0],
            paths[1],
            paths[-1],
        }
    assert all(torch.all(value == -1) for value in output.values())


def test_remote_shard_state_budget_rejects_before_admitting_shards(tmp_path):
    manifest, files, values = _fixture(tmp_path)
    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
    chosen = ("right", "left")
    payload = sum(values[name].nbytes for name in chosen)
    with _endpoint(manifest, files) as (origin, paths, _, _, requests):
        with RemoteShardedArchiveReader(
            origin + paths[0],
            http=True,
            range_only=True,
            expected_manifest_sha256=expected,
        ) as source:
            requests.clear()
            with pytest.raises(ArchiveError, match=f"requires {payload} bytes"):
                source.load_state_dict(chosen, max_selection_bytes=payload - 1)
            assert not requests
            state = source.load_state_dict(chosen, max_selection_bytes=payload)
        assert {entry[1] for entry in requests} == {paths[1], paths[-1]}
    assert list(state) == list(chosen)
    assert all(state[name].equal(values[name]) for name in chosen)
