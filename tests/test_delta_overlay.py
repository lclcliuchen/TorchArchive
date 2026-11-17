import itertools
import os
from collections import OrderedDict
from contextlib import closing, nullcontext
from urllib.parse import quote

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    DeltaArchiveReader,
    IntegrityError,
    apply_delta,
    create_delta,
    extract_delta,
    save_state_dict,
)
from torcharchive._http import HTTPRangeFile
from torcharchive._s3 import S3RangeFile
from torcharchive.archive import CHUNK_BYTES
from torcharchive.cli import main
from torcharchive.delta import _MARKER
from torcharchive.format import ENCRYPTED_MAGIC
from test_remote_shards import _endpoint

_OLD_KEY = bytes(range(32))
_NEW_KEY = bytes(reversed(_OLD_KEY))
_OUT_KEY = b"o" * 32


def _checkpoint(folder, *, encrypted=False, large=False, metadata=None):
    folder.mkdir()
    base, target, delta = (
        folder / f"{name}.{'tze' if encrypted else 'tza'}"
        for name in ("base", "target", "delta")
    )
    first = OrderedDict(
        removed=torch.full(
            (2 * CHUNK_BYTES + 23 if large else 13,), 5, dtype=torch.uint8
        ),
        same=torch.arange(5, dtype=torch.int16),
        change=torch.tensor([1, 2], dtype=torch.float32),
        large=torch.full(
            (2 * CHUNK_BYTES + 91 if large else 9,), 19, dtype=torch.uint8
        ),
    )
    last = OrderedDict(
        change=torch.tensor([3, -2], dtype=torch.float32),
        large=first["large"],
        same=first["same"],
        added=torch.tensor([4, 5], dtype=torch.int8),
    )
    if metadata is not None:
        last._metadata = metadata
    key = _OLD_KEY if encrypted else None
    save_state_dict(first, base, encryption_key=key)
    save_state_dict(last, target, encryption_key=key)
    create_delta(
        base, target, delta, base_encryption_key=key, target_encryption_key=key
    )
    return base, delta, first, last


def _damage(path, name):
    with ArchiveReader(path) as archive:
        offset = archive.info(name).offset
    with path.open("r+b") as file:
        file.seek(offset)
        data = file.read(1)
        file.seek(offset)
        file.write(bytes((data[0] ^ 1,)))


def _bits(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class _Module(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.register_buffer(
            "same", torch.zeros(5, dtype=torch.int16, device=device)
        )
        self.register_buffer(
            "change", torch.zeros(2, dtype=torch.float32, device=device)
        )


def test_order_metadata_info_and_names_match_target_without_rebuild(tmp_path):
    metadata = {"": {"version": 2}, "custom": {"note": "retained"}}
    base, delta, _, target = _checkpoint(tmp_path / "inputs", metadata=metadata)
    with DeltaArchiveReader(base, delta) as overlay:
        assert list(overlay) == list(target)
        assert overlay.state_metadata == metadata
        overlay.state_metadata[""]["version"] = 3
        assert overlay.state_metadata == metadata
        assert overlay.info("same").nbytes == target["same"].nbytes
        assert "removed" not in overlay
        with pytest.raises(KeyError, match="removed"):
            overlay.read("removed")
        overlay.verify()
        assert torch.equal(overlay["change"], target["change"])
        assert b"".join(overlay.iter_bytes("same", chunk_bytes=3)) == _bits(
            target["same"]
        )
        state = overlay.load_state_dict(["same", "change", "added"])
        assert list(state) == ["same", "change", "added"]
        assert state._metadata == metadata
        assert all(
            torch.equal(value, target[name]) for name, value in state.items()
        )
        anchor = overlay.target_sha256
    with pytest.raises(ValueError, match="closed"):
        overlay.read("change")
    with DeltaArchiveReader(
        base, delta, expected_target_sha256=anchor.upper()
    ) as overlay:
        assert overlay.target_sha256 == anchor
    with pytest.raises(IntegrityError, match="supplied target SHA-256"):
        DeltaArchiveReader(base, delta, expected_target_sha256="0" * 64)
    with pytest.raises(ValueError, match="64 hexadecimal"):
        DeltaArchiveReader(base, delta, expected_target_sha256="garbage")


def test_ordered_chain_removes_and_reintroduces_with_correct_source(tmp_path):
    old, middle, new, first_delta, second_delta = (
        tmp_path / name for name in ("old", "middle", "new", "first", "second")
    )
    prior = {
        "again": torch.tensor(1),
        "keep": torch.arange(2),
        "removed": torch.ones(8),
    }
    move = {
        "change": torch.tensor(2),
        "keep": prior["keep"],
        "gone": torch.ones(6),
    }
    final = {
        "again": prior["again"],
        "change": torch.tensor(3),
        "keep": prior["keep"],
    }
    for path, state in zip((old, middle, new), (prior, move, final)):
        save_state_dict(state, path)
    create_delta(old, middle, first_delta)
    create_delta(middle, new, second_delta)
    with DeltaArchiveReader(old, iter((first_delta, second_delta))) as overlay:
        assert list(overlay) == ["again", "change", "keep"]
        assert all(
            torch.equal(overlay[name], value) for name, value in final.items()
        )
        assert overlay._sources["again"] is overlay._sources["change"]
        assert overlay._sources["keep"] is not overlay._sources["change"]
        assert "gone" not in overlay and "removed" not in overlay
        overlay.verify()
    with pytest.raises(IntegrityError, match="base identity"):
        DeltaArchiveReader(old, [second_delta, first_delta])
    with pytest.raises(IntegrityError, match="base identity"):
        DeltaArchiveReader(middle, first_delta)
    with pytest.raises(ValueError, match="between 1 and 8"):
        DeltaArchiveReader(old, itertools.repeat(first_delta))
    with pytest.raises(ValueError, match="between 1 and 8"):
        DeltaArchiveReader(old, [])
    with pytest.raises(ValueError, match="one key option"):
        DeltaArchiveReader(
            old, [first_delta, second_delta], delta_encryption_keys=[None]
        )
    with pytest.raises(ValueError, match="shared delta key or per-delta"):
        DeltaArchiveReader(
            old,
            first_delta,
            delta_encryption_key=_OLD_KEY,
            delta_encryption_keys=[None],
        )


def test_removals_and_overwritten_payloads_are_not_read(tmp_path):
    base, delta, _, target = _checkpoint(tmp_path / "inputs")
    _damage(base, "removed")
    _damage(base, "change")
    with DeltaArchiveReader(base, delta) as overlay:
        overlay.verify()
        assert all(
            torch.equal(overlay[name], value) for name, value in target.items()
        )
    output = tmp_path / "output"
    extract_delta(base, delta, output, names=["same", "change"])
    with ArchiveReader(output) as archive:
        assert list(archive) == ["same", "change"]
        archive.verify()
    with pytest.raises(IntegrityError, match="SHA-256"):
        apply_delta(base, delta, tmp_path / "rebuilt")


def test_module_hydration_rolls_back_on_corrupt_selected_delta(tmp_path):
    base, delta, _, target = _checkpoint(tmp_path / "inputs")
    with DeltaArchiveReader(base, delta) as overlay:
        model = _Module(device="meta")
        assert (
            overlay.load_into_module(
                model, names=("same", "change"), device="cpu"
            )
            is model
        )
        assert torch.equal(model.same, target["same"])
        assert torch.equal(model.change, target["change"])

    _damage(delta, "change")
    model = _Module()
    prior = {name: value.clone() for name, value in model.state_dict().items()}
    with DeltaArchiveReader(base, delta) as overlay:
        assert torch.equal(overlay.read("same"), target["same"])
        with pytest.raises(IntegrityError, match="'change' SHA-256"):
            b"".join(overlay.iter_bytes("change", chunk_bytes=3))
        with pytest.raises(IntegrityError, match="'change' SHA-256"):
            overlay.load_into_module(model, names=("same", "change"))
    assert all(
        torch.equal(model.state_dict()[name], value)
        for name, value in prior.items()
    )

    output = tmp_path / "existing"
    output.write_bytes(b"previous")
    with pytest.raises(IntegrityError, match="'change' SHA-256"):
        extract_delta(base, delta, output, names=("same", "change"))
    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


@pytest.mark.parametrize("which", ["base", "delta"])
def test_revisions_including_unselected_local_input_stay_pinned(
    tmp_path, which
):
    base, delta, _, _ = _checkpoint(tmp_path / "inputs")
    with DeltaArchiveReader(base, delta) as overlay:
        path, name = (base, "removed") if which == "base" else (delta, "added")
        before = path.stat()
        _damage(path, name)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(
            IntegrityError, match="changed during delta operation"
        ):
            overlay.read("same")


@pytest.mark.parametrize("failure", ["target", "base_order", "changes"])
def test_malformed_overlay_link_rejected_before_payload_access(
    tmp_path, failure
):
    base, delta, prior, _ = _checkpoint(tmp_path / "inputs")
    altered = tmp_path / "altered"
    if failure == "base_order":
        save_state_dict(OrderedDict(reversed(prior.items())), altered)
        with pytest.raises(IntegrityError, match="base identity"):
            DeltaArchiveReader(altered, delta)
        return
    with ArchiveReader(delta) as archive:
        state = archive.load_state_dict()
    if failure == "target":
        state._metadata[_MARKER]["target_sha256"] = "0" * 64
    else:
        state["change"] = torch.tensor([-1, 2], dtype=torch.float32)
    save_state_dict(state, altered)
    with pytest.raises(IntegrityError, match="target identity|payload index"):
        DeltaArchiveReader(base, altered)


def test_source_alias_metadata_budget_and_invalid_selection_preserve_outputs(
    tmp_path,
):
    base, delta, _, _ = _checkpoint(tmp_path / "inputs")
    output, alias = tmp_path / "existing", tmp_path / "alias"
    output.write_bytes(b"previous")
    os.link(delta, alias)
    for target in (base, delta, alias):
        with pytest.raises(ValueError, match="separate files"):
            extract_delta(base, delta, target)
    with pytest.raises(ArchiveError, match="Duplicate target tensor"):
        extract_delta(base, delta, output, names=("same", "same"))
    with pytest.raises(KeyError, match="removed"):
        extract_delta(base, delta, output, names=["removed"])
    with pytest.raises(ArchiveError, match="configured .*byte limit"):
        DeltaArchiveReader(base, delta, max_index_bytes=1)
    assert output.read_bytes() == b"previous"


def test_overlay_input_validation_and_closed_module_do_not_read_payloads(
    tmp_path,
):
    base, delta, _, _ = _checkpoint(tmp_path / "inputs")
    with pytest.raises(ValueError, match="local paths, HTTP"):
        DeltaArchiveReader("ftp://example.test/base.tza", delta)
    with pytest.raises(ValueError, match="exactly 32 raw bytes"):
        DeltaArchiveReader(base, delta, base_encryption_key=b"short")
    with pytest.raises(ValueError, match="at least one S3"):
        DeltaArchiveReader(base, delta, s3_client=object())
    with DeltaArchiveReader(base, delta) as overlay:
        pass
    with pytest.raises(ValueError, match="closed"):
        overlay.load_into_module(_Module())


def test_interrupted_selective_export_leaves_previous_output(
    tmp_path, monkeypatch
):
    base, delta, _, _ = _checkpoint(tmp_path / "inputs")
    output = tmp_path / "existing"
    output.write_bytes(b"previous")
    iter_bytes = ArchiveReader.iter_bytes

    def interrupt(reader, name, **kwargs):
        if name == "change":
            raise KeyboardInterrupt
        yield from iter_bytes(reader, name, **kwargs)

    monkeypatch.setattr(ArchiveReader, "iter_bytes", interrupt)
    with pytest.raises(KeyboardInterrupt):
        extract_delta(base, delta, output, names=("same", "change"))
    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_distinct_encrypted_sources_require_explicit_output_key(tmp_path):
    pytest.importorskip("torcharchive._aead")
    base, target, delta, output = (
        tmp_path / name for name in ("base", "target", "delta", "output")
    )
    before = {"a": torch.arange(3), "b": torch.tensor(-1)}
    after = {"a": before["a"], "b": torch.tensor(2)}
    save_state_dict(before, base, encryption_key=_OLD_KEY)
    save_state_dict(after, target, encryption_key=_NEW_KEY)
    create_delta(
        base,
        target,
        delta,
        base_encryption_key=_OLD_KEY,
        target_encryption_key=_NEW_KEY,
        destination_encryption_key=_NEW_KEY,
    )
    options = {
        "base_encryption_key": _OLD_KEY,
        "delta_encryption_key": _NEW_KEY,
    }
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="Different source keys"):
        extract_delta(base, delta, output, **options)
    with pytest.raises(IntegrityError, match="authentication failed"):
        DeltaArchiveReader(
            base,
            delta,
            base_encryption_key=_OLD_KEY,
            delta_encryption_key=_OLD_KEY,
        )
    assert output.read_bytes() == b"previous"
    extract_delta(
        base,
        delta,
        output,
        names="b",
        destination_encryption_key=_OUT_KEY,
        **options,
    )
    assert output.read_bytes().startswith(ENCRYPTED_MAGIC)
    with ArchiveReader(output, encryption_key=_OUT_KEY) as archive:
        assert list(archive) == ["b"] and torch.equal(
            archive.read("b"), after["b"]
        )
    extract_delta(
        base, delta, output, names="a", plaintext_output=True, **options
    )
    with ArchiveReader(output) as archive:
        assert list(archive) == ["a"] and torch.equal(
            archive.read("a"), after["a"]
        )


def _download(location, path, client):
    with (
        closing(
            HTTPRangeFile(location)
            if client is None
            else S3RangeFile(location, client=client)
        ) as source,
        path.open("wb") as output,
    ):
        while chunk := source.read(CHUNK_BYTES):
            output.write(chunk)


@pytest.mark.parametrize("transport", ["http", "s3"])
def test_remote_selection_compared_with_download_apply_and_read(
    tmp_path, transport
):
    pytest.importorskip("torcharchive._aead")
    s3 = transport == "s3"
    if s3:
        boto3 = pytest.importorskip("boto3")
        from botocore.config import Config
    base, delta, _, target = _checkpoint(
        tmp_path / "inputs", encrypted=True, large=True
    )
    with _endpoint(base, (delta,), s3=s3) as (origin, paths, _, _, requests):
        if s3:
            client = boto3.client(
                "s3",
                endpoint_url=origin,
                region_name="us-east-1",
                aws_access_key_id="fixture",
                aws_secret_access_key="synthetic-only",
                config=Config(proxies={}, s3={"addressing_style": "path"}),
            )
            sources = tuple(
                "s3://"
                + quote(path.lstrip("/"), safe="/")
                + f"?versionId=version-{number}"
                for number, path in enumerate(paths)
            )
        else:
            client = None
            sources = tuple(origin + path for path in paths)
        with closing(client) if s3 else nullcontext():
            key_options = {
                "base_encryption_key": _OLD_KEY,
                "delta_encryption_key": _OLD_KEY,
            }
            with DeltaArchiveReader(
                *sources, s3_client=client, **key_options
            ) as overlay:
                model = _Module()
                overlay.load_into_module(model, names=("same", "change"))
                assert torch.equal(model.same, target["same"])
                assert torch.equal(model.change, target["change"])
            selected_bytes = sum(item[4] for item in requests)
            start = len(requests)

            raw_base, raw_delta, rebuilt = (
                tmp_path / name for name in ("raw-base", "raw-delta", "rebuilt")
            )
            for href, target_file in zip(sources, (raw_base, raw_delta)):
                _download(href, target_file, client)
            apply_delta(raw_base, raw_delta, rebuilt, **key_options)
            with ArchiveReader(rebuilt, encryption_key=_OLD_KEY) as archived:
                for name in ("same", "change"):
                    assert _bits(archived.read(name)) == _bits(
                        model.state_dict()[name]
                    )
            full_bytes = sum(item[4] for item in requests[start:])
            assert full_bytes >= base.stat().st_size + delta.stat().st_size
            assert selected_bytes < full_bytes // 3


def test_cli_selects_latest_values_and_retains_encryption(tmp_path):
    pytest.importorskip("torcharchive._aead")
    base, delta, _, target = _checkpoint(tmp_path / "inputs", encrypted=True)
    output = tmp_path / "output"
    key = tmp_path / "synthetic.key"
    key.write_bytes(_OLD_KEY)
    with DeltaArchiveReader(
        base, delta, base_encryption_key=_OLD_KEY, delta_encryption_key=_OLD_KEY
    ) as reader:
        expected = reader.target_sha256
    command = [
        "extract-delta",
        str(base),
        str(delta),
        str(output),
        "change",
        "--base-key-file",
        str(key),
        "--delta-key-file",
        str(key),
        "--target-sha256",
    ]
    main([*command, expected])
    previous = output.read_bytes()
    assert previous.startswith(ENCRYPTED_MAGIC)
    with ArchiveReader(output, encryption_key=_OLD_KEY) as archive:
        assert list(archive) == ["change"]
        assert _bits(archive.read("change")) == _bits(target["change"])
    with pytest.raises(SystemExit) as failure:
        main([*command, "f" * 64])
    assert failure.value.code == 1 and output.read_bytes() == previous


def test_remote_revision_failure_during_module_hydration_preserves_state(
    tmp_path,
):
    pytest.importorskip("torcharchive._aead")
    base, delta, _, target = _checkpoint(
        tmp_path / "inputs", encrypted=True, large=True
    )
    with _endpoint(base, (delta,)) as (origin, paths, _, faults, _):
        with DeltaArchiveReader(
            *(origin + path for path in paths),
            base_encryption_key=_OLD_KEY,
            delta_encryption_key=_OLD_KEY,
        ) as overlay:
            model = _Module()
            prior = {
                name: tensor.clone()
                for name, tensor in model.state_dict().items()
            }
            faults[paths[0]] = "revision"
            with pytest.raises(IntegrityError, match="changed since"):
                overlay.load_into_module(model, names=("same", "change"))
            assert all(
                torch.equal(tensor, prior[name])
                for name, tensor in model.state_dict().items()
            )
            del faults[paths[0]]
            overlay.load_into_module(model, names=("same", "change"))
            assert torch.equal(model.same, target["same"])
            assert torch.equal(model.change, target["change"])


@pytest.mark.parametrize("compression", ["raw", "preserve"])
def test_reshard_delta_overlay_streams_changed_and_inherited_values(
    tmp_path, compression
):
    from torcharchive.shards import ShardedArchiveReader, split_archive

    metadata = {"": {"version": 2}}
    base, delta, _, target = _checkpoint(tmp_path / "inputs", metadata=metadata)
    selection = ("added", "same", "change")
    destination = tmp_path / "model.tzm"
    with DeltaArchiveReader(base, delta) as overlay:
        split_archive(
            overlay,
            destination,
            names=selection,
            max_shard_bytes=10,
            compression=compression,
        )
        assert overlay.read("added").equal(target["added"])
    with ShardedArchiveReader(destination) as output:
        assert list(output) == list(selection)
        assert output.state_metadata == metadata
        assert all(output[name].equal(target[name]) for name in selection)


def test_delta_iterates_selected_native_tensors_and_numpy_arrays(
    tmp_path, monkeypatch
):
    import numpy as np

    base, delta, _, target = _checkpoint(tmp_path / "inputs")
    _damage(base, "removed")
    names = ("same", "added", "change", "large")
    reference = {name: target[name].numpy() for name in names}
    with DeltaArchiveReader(base, delta) as reader:
        with closing(reader.iter_tensors(names, prefetch_workers=2)) as tensors:
            name, first = next(tensors)
            assert name == "same" and first.equal(target[name])

        def allocation_attempt(*args, **kwargs):
            pytest.fail(
                "A direct NumPy overlay stream allocated a PyTorch tensor"
            )

        monkeypatch.setattr(torch, "empty", allocation_attempt)
        actual = dict(reader.iter_numpy_arrays(names))
        assert list(actual) == list(names)
        assert all(
            np.array_equal(actual[name], reference[name]) for name in names
        )
        with pytest.raises(ArchiveError, match="Duplicate target tensor"):
            next(reader.iter_numpy_arrays(["same", "same"]))
        assert list(reader.iter_numpy_arrays([])) == []


def test_delta_tensor_stream_checks_revisions_and_releases_early(tmp_path):
    base, delta, _, target = _checkpoint(tmp_path / "inputs")
    with DeltaArchiveReader(base, delta) as reader:
        original = reader._sources["same"]
        with closing(reader.iter_tensors(["same", "large"])) as stream:
            assert next(stream)[1].equal(target["same"])
        assert not original._tensor_streams
        with closing(reader.iter_tensors(["same", "large"])) as stream:
            assert next(stream)[1].equal(target["same"])
            _damage(base, "large")
            with pytest.raises(IntegrityError, match="changed"):
                next(stream)
        assert not original._tensor_streams


def test_remote_delta_numpy_stream_fetches_only_selected_payload_ranges(
    tmp_path,
):
    import numpy as np

    base, delta, _, target = _checkpoint(tmp_path / "inputs", large=True)
    names = ("same", "change", "added")
    with _endpoint(base, (delta,)) as (origin, paths, _, _, requests):
        with DeltaArchiveReader(*(origin + path for path in paths)) as overlay:
            requests.clear()
            result = dict(overlay.iter_numpy_arrays(names))
            assert list(result) == list(names)
            assert all(
                np.array_equal(result[name], target[name].numpy())
                for name in names
            )
            assert {item[1] for item in requests} == set(paths)
            assert sum(item[4] for item in requests) == sum(
                overlay.info(name).nbytes for name in names
            )


def test_remote_delta_numpy_buffer_uses_only_its_selected_layer(tmp_path):
    import numpy as np

    base, delta, _, target = _checkpoint(tmp_path / "inputs", large=True)
    with _endpoint(base, (delta,)) as (origin, paths, data, _, requests):
        with DeltaArchiveReader(
            *(origin + path for path in paths), max_tensor_bytes=1
        ) as overlay:
            changed = np.empty(2, dtype=">f4")
            inherited = np.empty(5, dtype="<i2")
            requests.clear()
            with pytest.raises(ArchiveError, match="shape or dtype"):
                overlay.read_numpy_into("change", inherited)
            with pytest.raises(KeyError, match="removed"):
                overlay.read_numpy_into("removed", inherited)
            assert not requests

            assert overlay.read_numpy_into("change", changed) is changed
            assert overlay.read_numpy_into("same", inherited) is inherited
            assert [(item[1], item[4]) for item in requests] == [
                (paths[1], changed.nbytes),
                (paths[0], inherited.nbytes),
            ]
            np.testing.assert_array_equal(changed, target["change"].numpy())
            np.testing.assert_array_equal(inherited, target["same"].numpy())

            original = data[paths[1]]
            damaged = bytearray(original)
            info = overlay.info("change")
            damaged[info.offset + info.nbytes - 1] ^= 1
            data[paths[1]] = damaged
            with pytest.raises(IntegrityError, match="change.*SHA-256"):
                overlay.read_numpy_into("change", changed)
            data[paths[1]] = original
            overlay.read_numpy_into("change", changed)
            np.testing.assert_array_equal(changed, target["change"].numpy())


def test_local_delta_numpy_buffer_checks_revision_before_replacing_values(
    tmp_path,
):
    import numpy as np

    base, delta, _, target = _checkpoint(tmp_path / "inputs")
    with DeltaArchiveReader(base, delta) as overlay:
        mapped = np.lib.format.open_memmap(
            tmp_path / "values.npy", mode="w+", dtype=np.int16, shape=(5,)
        )
        overlay.read_numpy_into("same", mapped)
        np.testing.assert_array_equal(mapped, target["same"].numpy())
        _damage(base, "large")
        mapped.fill(-51)
        with pytest.raises(IntegrityError, match="changed"):
            overlay.read_numpy_into("same", mapped)
        assert (mapped == -51).all()


def test_delta_numpy_batch_coalesces_final_payload_ranges_by_source(tmp_path):
    import numpy as np

    base, delta, _, target = _checkpoint(tmp_path / "inputs", large=True)
    chosen = ("added", "same", "change")
    outputs = {name: np.empty_like(target[name].numpy()) for name in chosen}
    with _endpoint(base, (delta,)) as (origin, paths, _, _, requests):
        with DeltaArchiveReader(
            *(origin + path for path in paths), max_tensor_bytes=1
        ) as reader:
            requests.clear()
            assert reader.read_numpy_into_many(outputs) is outputs
            assert [(item[1], item[4]) for item in requests] == [
                (paths[1], outputs["added"].nbytes + outputs["change"].nbytes),
                (paths[0], outputs["same"].nbytes),
            ]
    for name in chosen:
        np.testing.assert_array_equal(outputs[name], target[name].numpy())


def test_delta_read_into_reuses_shared_arena_and_checks_journal_budget(
    tmp_path,
):
    base, delta, _, target = _checkpoint(tmp_path / "inputs")
    old = torch.full((9,), -1, dtype=target["same"].dtype)
    output = old[2:7]
    with DeltaArchiveReader(base, delta, max_tensor_bytes=1) as reader:
        with pytest.raises(ArchiveError, match="journal bytes"):
            reader.read_into("same", output, max_journal_bytes=1)
        assert old.tolist() == [-1] * 9
        assert (
            reader.read_into(
                "same", output, transactional=False, max_journal_bytes=0
            )
            is output
        )
        assert torch.equal(output, target["same"])
        changed = torch.full_like(target["change"], -1)
        reader.read_into(
            "change", changed, max_journal_bytes=2 * changed.nbytes
        )
        assert changed.equal(target["change"])
    assert old[:2].tolist() == old[7:].tolist() == [-1, -1]
    with pytest.raises(ValueError, match="closed"):
        reader.read_into("same", output)


def test_delta_read_into_checks_selected_digest_before_transactional_publish(
    tmp_path,
):
    base, delta, _, target = _checkpoint(tmp_path / "inputs")
    _damage(delta, "change")
    result = torch.full_like(target["change"], -27)
    with DeltaArchiveReader(base, delta) as reader:
        with pytest.raises(IntegrityError, match="change.*SHA-256"):
            reader.read_into("change", result)
        assert result.tolist() == [-27, -27]
        still_valid = torch.zeros_like(target["same"])
        reader.read_into("same", still_valid, transactional=False)
        assert still_valid.equal(target["same"])


def test_full_overlay_module_restore_streams_inherited_and_changed_values(
    tmp_path, monkeypatch
):
    base, delta, _, expected = _checkpoint(tmp_path / "inputs", large=True)
    target = torch.nn.Module()
    for name, value in expected.items():
        target.register_buffer(name, torch.zeros_like(value))
    storage = {
        name: value.data_ptr() for name, value in target.state_dict().items()
    }

    def no_full_read(*args, **kwargs):
        pytest.fail("A streaming overlay restore tried to read a whole tensor")

    monkeypatch.setattr(ArchiveReader, "read", no_full_read)
    with DeltaArchiveReader(base, delta, max_tensor_bytes=1) as reader:
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.restore_module(target)
        reader.restore_module(target, streaming=True)
    for name, value in target.state_dict().items():
        assert value.data_ptr() == storage[name]
        assert value.equal(expected[name])


def test_overlay_full_module_restore_validates_entire_state_before_writes(
    tmp_path,
):
    base, delta, _, expected = _checkpoint(tmp_path / "inputs")
    _damage(delta, "added")
    target = torch.nn.Module()
    for name, value in expected.items():
        target.register_buffer(name, torch.full_like(value, -4))
    with DeltaArchiveReader(base, delta, max_tensor_bytes=1) as reader:
        with pytest.raises(IntegrityError, match="added.*SHA-256"):
            reader.restore_module(target, streaming=True)
    assert all(torch.all(value == -4) for value in target.state_dict().values())


@pytest.mark.parametrize("transactional", [True, False])
def test_batch_overlay_loads_inherited_and_changed_cpu_buffers(
    tmp_path, transactional
):
    base, delta, _, values = _checkpoint(tmp_path / "inputs", large=True)
    output = {
        name: torch.zeros_like(values[name])
        for name in ("large", "change", "same", "added")
    }
    pointers = {name: value.data_ptr() for name, value in output.items()}
    with DeltaArchiveReader(base, delta, max_tensor_bytes=1) as reader:
        assert (
            reader.read_into_many(output, transactional=transactional) is output
        )
    assert all(
        value.data_ptr() == pointers[name] for name, value in output.items()
    )
    assert all(value.equal(values[name]) for name, value in output.items())


@pytest.mark.parametrize("stage_payloads", [True, False])
def test_batch_overlay_validates_sources_again_before_publishing(
    tmp_path, monkeypatch, stage_payloads
):
    base, delta, _, values = _checkpoint(tmp_path / "inputs")
    output = {
        name: torch.full_like(values[name], -1)
        for name in ("same", "change", "added")
    }
    with DeltaArchiveReader(base, delta, max_tensor_bytes=1) as reader:
        delta_source = reader._sources["added"]
        original = delta_source.iter_bytes
        last_reads = 0

        def revise_base_after_last_payload(name):
            nonlocal last_reads
            yield from original(name)
            if name == "added":
                last_reads += 1
                if last_reads == (1 if stage_payloads else 2):
                    if not stage_payloads:
                        assert output["same"].equal(values["same"])
                    _damage(base, "same")

        monkeypatch.setattr(
            delta_source, "iter_bytes", revise_base_after_last_payload
        )
        with pytest.raises(IntegrityError, match="changed"):
            reader.read_into_many(output, stage_payloads=stage_payloads)
    assert all(torch.all(value == -1) for value in output.values())


def test_remote_overlay_state_budget_checks_all_keys_before_fetching(tmp_path):
    base, delta, _, values = _checkpoint(tmp_path / "inputs", large=True)
    names = ("same", "change", "added")
    selected = sum(values[name].nbytes for name in names)
    with _endpoint(base, (delta,)) as (origin, paths, _, _, requests):
        with DeltaArchiveReader(*(origin + path for path in paths)) as reader:
            requests.clear()
            with pytest.raises(
                ArchiveError, match=f"requires {selected} bytes"
            ):
                reader.load_state_dict(names, max_selection_bytes=selected - 1)
            assert not requests
            result = reader.load_state_dict(names, max_selection_bytes=selected)
            assert sum(item[4] for item in requests) == selected
    assert list(result) == list(names)
    assert all(result[name].equal(values[name]) for name in names)
