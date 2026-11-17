import hashlib
import json
import os
from contextlib import closing, nullcontext

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveReplicationCancelled,
    IntegrityError,
    build_replica_manifest,
    plan_archive_replica,
    replicate_archive,
    replication,
    save_state_dict,
)
from torcharchive.cli import main
from test_remote_shards import _endpoint

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="requires POSIX file locking"
)
_CHUNK = 4096
_KEY = bytes(range(32))


def _fixture(folder, key=None):
    source, manifest, output = (
        folder / name for name in ("source", "manifest", "output")
    )
    state = {
        "first": torch.arange(5 * _CHUNK + 73, dtype=torch.uint8),
        "second": torch.tensor([1.5, -7.25]),
        "empty": torch.empty(0),
    }
    save_state_dict(state, source, encryption_key=key, encode_workers=2)
    fingerprint = build_replica_manifest(source, manifest, chunk_bytes=_CHUNK)
    save_state_dict({"previous": torch.arange(3)}, output)
    return source, manifest, output, fingerprint, state


def _stage(destination):
    return destination.with_name(replication._stage_name(destination))


def _write_stage(path, contents):
    descriptor = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as file:
        file.write(contents)


class _CancelAfter:
    def __init__(self, stage, blocks):
        self.stage = stage
        self.bytes = blocks * _CHUNK

    def is_set(self):
        return self.stage.exists() and self.stage.stat().st_size >= self.bytes


@pytest.mark.parametrize("transport", ["http", "s3"])
def test_loopback_replica_resumes_ciphertext_without_fetching_the_prefix(
    tmp_path, transport
):
    source, manifest, output, fingerprint, expected = _fixture(tmp_path, _KEY)
    previous = output.read_bytes()
    stage = _stage(output)
    s3 = transport == "s3"
    with _endpoint(source, (), s3=s3) as (origin, paths, _, faults, requests):
        if s3:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "s3",
                endpoint_url=origin,
                region_name="us-east-1",
                aws_access_key_id="fixture",
                aws_secret_access_key="synthetic-only",
                config=Config(proxies={}, s3={"addressing_style": "path"}),
            )
            remote = "s3://" + paths[0].lstrip("/") + "?versionId=version-0"
        else:
            client = None
            remote = origin + paths[0]
        options = {
            "expected_manifest_sha256": fingerprint,
            "http": not s3,
            "s3": s3,
            "s3_client": client,
        }
        with closing(client) if s3 else nullcontext():
            with pytest.raises(ArchiveReplicationCancelled):
                replicate_archive(
                    remote,
                    output,
                    manifest,
                    cancel=_CancelAfter(stage, 2),
                    **options,
                )
            assert output.read_bytes() == previous
            assert stage.read_bytes() == source.read_bytes()[: 2 * _CHUNK]

            faults[paths[0]] = "revision"
            with pytest.raises(IntegrityError, match="changed"):
                replicate_archive(remote, output, manifest, **options)
            assert stage.stat().st_size == 2 * _CHUNK
            assert output.read_bytes() == previous

            del faults[paths[0]]
            requests.clear()
            result = replicate_archive(remote, output, manifest, **options)
            payload_requests = [row for row in requests if row[4] > 1]
            assert (
                sum(row[4] for row in payload_requests)
                == result.transferred_bytes
            )
            for _, _, span, condition, _, query in payload_requests:
                assert (
                    int(span.removeprefix("bytes=").split("-", 1)[0])
                    >= 2 * _CHUNK
                )
                assert condition and (not s3 or query == "versionId=version-0")

    assert result.reused_bytes == 2 * _CHUNK
    assert result.size == source.stat().st_size
    assert result.transferred_bytes + result.reused_bytes == result.size
    assert result.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert not stage.exists() and output.read_bytes() == source.read_bytes()
    with ArchiveReader(output, encryption_key=_KEY) as reader:
        reader.verify()
        assert all(
            torch.equal(reader[name], tensor)
            for name, tensor in expected.items()
        )


def test_damaged_progress_reuses_valid_blocks_after_a_bad_block(tmp_path):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    original = source.read_bytes()
    stage = _stage(output)
    partial = bytearray(original[: 3 * _CHUNK + 7])
    partial[_CHUNK + 17] ^= 1
    _write_stage(stage, partial)
    result = replicate_archive(
        source, output, manifest, expected_manifest_sha256=fingerprint
    )
    assert result.reused_bytes == 2 * _CHUNK
    assert result.transferred_bytes == len(original) - 2 * _CHUNK
    assert output.read_bytes() == original


def test_failed_middle_block_repair_preserves_verified_suffix(tmp_path, capsys):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    original, previous = source.read_bytes(), output.read_bytes()
    stage = _stage(output)
    first_bad, second_bad = _CHUNK + 17, 3 * _CHUNK + 19
    partial = bytearray(original)
    partial[first_bad] ^= 1
    partial[second_bad] ^= 1
    _write_stage(stage, partial)
    with _endpoint(source, ()) as (origin, paths, objects, _, requests):
        remote = origin + paths[0]
        objects[paths[0]] = (
            original[:second_bad]
            + bytes([original[second_bad] ^ 1])
            + original[second_bad + 1 :]
        )
        with pytest.raises(IntegrityError, match=f"block at byte {3 * _CHUNK}"):
            replicate_archive(
                remote,
                output,
                manifest,
                http=True,
                expected_manifest_sha256=fingerprint,
            )
        assert output.read_bytes() == previous
        partial[first_bad] = original[first_bad]
        assert stage.read_bytes() == partial

        objects[paths[0]] = original
        requests.clear()
        main(
            [
                "replicate-archive",
                remote,
                str(output),
                str(manifest),
                "--http",
                "--manifest-sha256",
                fingerprint,
            ]
        )
        report = json.loads(capsys.readouterr().out)
        assert report["transferred_bytes"] == _CHUNK
        assert report["reused_bytes"] == len(original) - _CHUNK
        payload_reads = [row for row in requests if row[4] > 1]
        assert [(row[2], row[4]) for row in payload_reads] == [
            (f"bytes={3 * _CHUNK}-{4 * _CHUNK - 1}", _CHUNK)
        ]
    assert output.read_bytes() == original
    assert not stage.exists()


def test_local_origin_changes_are_rejected_and_resume_reuses_verified_progress(
    tmp_path,
):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    original, previous = source.read_bytes(), output.read_bytes()
    stage = _stage(output)

    class ChangeOrigin:
        changed = False

        def is_set(self):
            if (
                not self.changed
                and stage.exists()
                and stage.stat().st_size >= _CHUNK
            ):
                with source.open("r+b") as stream:
                    stream.seek(3 * _CHUNK + 19)
                    stream.write(bytes((original[3 * _CHUNK + 19] ^ 1,)))
                self.changed = True
            return False

    with pytest.raises(
        IntegrityError, match="failed SHA-256|changed during replication"
    ):
        replicate_archive(
            source,
            output,
            manifest,
            expected_manifest_sha256=fingerprint,
            cancel=ChangeOrigin(),
        )
    assert output.read_bytes() == previous
    retained = stage.read_bytes()
    assert len(retained) >= _CHUNK and retained == original[: len(retained)]
    source.write_bytes(original)
    result = replicate_archive(
        source, output, manifest, expected_manifest_sha256=fingerprint
    )
    assert result.reused_bytes == len(retained)
    assert output.read_bytes() == original


def test_tampered_manifest_and_complete_readback_leave_output_intact(tmp_path):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    previous = output.read_bytes()
    original = manifest.read_bytes()
    changed = original[:-1] + bytes((original[-1] ^ 1,))
    manifest.write_bytes(changed)
    with pytest.raises(IntegrityError, match="manifest SHA-256"):
        replicate_archive(
            source, output, manifest, expected_manifest_sha256=fingerprint
        )
    assert not _stage(output).exists()
    with pytest.raises(IntegrityError, match="complete SHA-256"):
        replicate_archive(
            source,
            output,
            manifest,
            expected_manifest_sha256=hashlib.sha256(changed).hexdigest(),
        )
    assert output.read_bytes() == previous
    assert _stage(output).read_bytes() == source.read_bytes()
    manifest.write_bytes(original)
    result = replicate_archive(
        source, output, manifest, expected_manifest_sha256=fingerprint
    )
    assert result.transferred_bytes == 0


@pytest.mark.parametrize("kind", ["symbolic", "hard", "shared", "locked"])
def test_unsafe_or_locked_progress_cannot_override_existing_files(
    tmp_path, kind
):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"keep")
    previous = output.read_bytes()
    stage = _stage(output)
    lock = nullcontext()
    if kind == "symbolic":
        stage.symlink_to(unrelated)
    elif kind == "hard":
        os.link(unrelated, stage)
    elif kind == "shared":
        _write_stage(stage, b"keep")
        stage.chmod(0o644)
    else:
        import fcntl

        _write_stage(stage, b"keep")
        lock = stage.open("r+b")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    with lock, pytest.raises((ArchiveError, OSError)):
        replicate_archive(
            source, output, manifest, expected_manifest_sha256=fingerprint
        )
    assert unrelated.read_bytes() == b"keep"
    assert stage.read_bytes() == b"keep"
    assert output.read_bytes() == previous


def test_replace_failure_retains_complete_replica_for_offline_retry(
    tmp_path, monkeypatch
):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    before, expected = output.read_bytes(), source.read_bytes()
    stage = _stage(output)

    def fail(*args, **kwargs):
        raise OSError("injected atomic publication failure")

    with monkeypatch.context() as context:
        context.setattr(replication.os, "replace", fail)
        with pytest.raises(OSError, match="publication failure"):
            replicate_archive(
                source, output, manifest, expected_manifest_sha256=fingerprint
            )
    assert output.read_bytes() == before and stage.read_bytes() == expected
    source.unlink()
    recovered = replicate_archive(
        source, output, manifest, expected_manifest_sha256=fingerprint
    )
    assert (
        recovered.reused_bytes == len(expected)
        and recovered.transferred_bytes == 0
    )
    assert not stage.exists() and output.read_bytes() == expected


def test_readback_detects_bad_staged_write_and_resumes_safely(
    tmp_path, monkeypatch
):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    previous = output.read_bytes()
    expected = source.read_bytes()
    write = replication._write

    def corrupt(file, data):
        if file.tell() == 2 * _CHUNK:
            data = bytes((data[0] ^ 1,)) + data[1:]
        write(file, data)

    with monkeypatch.context() as context:
        context.setattr(replication, "_write", corrupt)
        with pytest.raises(IntegrityError, match="complete SHA-256"):
            replicate_archive(
                source, output, manifest, expected_manifest_sha256=fingerprint
            )
    assert output.read_bytes() == previous
    assert _stage(output).read_bytes() != expected
    repaired = replicate_archive(
        source, output, manifest, expected_manifest_sha256=fingerprint
    )
    assert repaired.reused_bytes == len(expected) - _CHUNK
    assert repaired.transferred_bytes == _CHUNK
    assert output.read_bytes() == expected


def test_cancelled_catalog_build_preserves_previous_manifest(tmp_path):
    source, manifest, _, fingerprint, _ = _fixture(tmp_path)
    previous = manifest.read_bytes()

    class CancelDuringBuild:
        checks = 0

        def is_set(self):
            self.checks += 1
            return self.checks >= 4

    with pytest.raises(ArchiveReplicationCancelled):
        build_replica_manifest(
            source, manifest, chunk_bytes=2 * _CHUNK, cancel=CancelDuringBuild()
        )
    assert manifest.read_bytes() == previous
    assert hashlib.sha256(previous).hexdigest() == fingerprint


def test_replica_manifest_validation_and_public_cli(tmp_path, capsys):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="separate"):
        build_replica_manifest(source, source)
    with pytest.raises(ArchiveError, match="chunk size"):
        build_replica_manifest(source, manifest, chunk_bytes=1024)
    with pytest.raises(ValueError, match="lowercase hex"):
        replicate_archive(
            source, output, manifest, expected_manifest_sha256="invalid"
        )
    altered = manifest.read_bytes() + b"x"
    manifest.write_bytes(altered)
    with pytest.raises(ArchiveError, match="block count"):
        replicate_archive(
            source,
            output,
            manifest,
            expected_manifest_sha256=hashlib.sha256(altered).hexdigest(),
        )
    assert not _stage(output).exists()

    main(
        [
            "build-replica-manifest",
            str(source),
            str(manifest),
            "--chunk-bytes",
            str(_CHUNK),
        ]
    )
    assert capsys.readouterr().out.strip() == fingerprint
    main(
        [
            "replicate-archive",
            str(source),
            str(output),
            str(manifest),
            "--manifest-sha256",
            fingerprint,
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["transferred_bytes"] == source.stat().st_size
    assert output.read_bytes() == source.read_bytes()


def test_remote_repair_coalesces_only_adjacent_missing_digest_blocks(tmp_path):
    source, manifest, output = (
        tmp_path / name for name in ("source.tza", "manifest", "output.tza")
    )
    save_state_dict(
        {"weight": torch.arange(2 << 20, dtype=torch.uint8)}, source
    )
    fingerprint = build_replica_manifest(source, manifest, chunk_bytes=_CHUNK)
    original = source.read_bytes()
    partial = bytearray(original)
    gaps = ((5, 86), (100, 429))
    for start, stop in gaps:
        for block in range(start, stop):
            partial[block * _CHUNK] ^= 1
    _write_stage(_stage(output), partial)
    plan = plan_archive_replica(
        output, manifest, expected_manifest_sha256=fingerprint
    )
    assert plan.remote_payload_requests == 3
    assert _stage(output).read_bytes() == partial
    assert not output.exists()
    with _endpoint(source, ()) as (origin, paths, _, _, requests):
        result = replicate_archive(
            origin + paths[0],
            output,
            manifest,
            http=True,
            expected_manifest_sha256=fingerprint,
        )
        reads = [
            (span, count) for _, _, span, _, count, _ in requests if count > 1
        ]

    expected = [
        (f"bytes={start * _CHUNK}-{stop * _CHUNK - 1}", (stop - start) * _CHUNK)
        for start, stop in ((5, 86), (100, 356), (356, 429))
    ]
    assert reads == expected
    assert result.transferred_bytes == sum(count for _, count in expected)
    assert result.transferred_bytes + result.reused_bytes == len(original)
    assert result.transferred_bytes == plan.remaining_bytes
    assert result.reused_bytes == plan.staged_bytes
    assert output.read_bytes() == original


def test_corrupt_later_block_of_one_http_batch_keeps_verified_earlier_blocks(
    tmp_path,
):
    source, manifest, output, fingerprint, _ = _fixture(tmp_path)
    original = source.read_bytes()
    incumbent = output.read_bytes()
    partial = bytearray(original)
    for block in (1, 2, 3, 4):
        partial[block * _CHUNK] ^= 1
    stage = _stage(output)
    _write_stage(stage, partial)

    with _endpoint(source, ()) as (origin, paths, objects, _, requests):
        remote = origin + paths[0]
        fault = 3 * _CHUNK
        changed = bytearray(original)
        changed[fault] ^= 1
        objects[paths[0]] = bytes(changed)
        with pytest.raises(IntegrityError, match=f"block at byte {fault}"):
            replicate_archive(
                remote,
                output,
                manifest,
                http=True,
                expected_manifest_sha256=fingerprint,
            )
        assert output.read_bytes() == incumbent
        assert stage.read_bytes()[: 3 * _CHUNK] == original[: 3 * _CHUNK]
        assert stage.read_bytes()[3 * _CHUNK :] == partial[3 * _CHUNK :]
        assert [row[2] for row in requests if row[4] > 1] == [
            f"bytes={_CHUNK}-{5 * _CHUNK - 1}"
        ]

        requests.clear()
        objects[paths[0]] = original
        result = replicate_archive(
            remote,
            output,
            manifest,
            http=True,
            expected_manifest_sha256=fingerprint,
        )
        assert [row[2] for row in requests if row[4] > 1] == [
            f"bytes={3 * _CHUNK}-{5 * _CHUNK - 1}"
        ]
        assert result.transferred_bytes == 2 * _CHUNK
    assert output.read_bytes() == original and not stage.exists()


def test_remote_revision_reuses_exact_blocks_from_existing_destination(
    tmp_path, capsys
):
    source, destination, manifest = (
        tmp_path / name
        for name in ("revision.tza", "model.tza", "revision.replica")
    )
    weight = torch.arange(19 * _CHUNK, dtype=torch.uint8)
    save_state_dict({"weight": weight}, destination)
    older = destination.read_bytes()
    weight[5 * _CHUNK + 123] ^= 1
    save_state_dict({"weight": weight}, source)
    current = source.read_bytes()
    pin = build_replica_manifest(source, manifest, chunk_bytes=_CHUNK)
    missing = [
        (offset, min(len(current), offset + _CHUNK) - 1)
        for offset in range(0, len(current), _CHUNK)
        if current[offset : offset + _CHUNK] != older[offset : offset + _CHUNK]
    ]
    assert len(missing) == 2
    with _endpoint(source, ()) as (origin, paths, _, _, requests):
        main(
            [
                "replicate-archive",
                origin + paths[0],
                str(destination),
                str(manifest),
                "--http",
                "--manifest-sha256",
                pin,
                "--reuse-destination",
            ]
        )
        fetched = [row[2] for row in requests if row[4] > 1]
    assert fetched == [f"bytes={start}-{end}" for start, end in missing]
    report = json.loads(capsys.readouterr().out)
    assert report["transferred_bytes"] == sum(
        end - start + 1 for start, end in missing
    )
    assert report["reused_bytes"] + report["transferred_bytes"] == len(current)
    assert destination.read_bytes() == current
    assert not _stage(destination).exists()


def test_reuse_of_byte_identical_destination_does_not_open_remote(tmp_path):
    source, catalog, destination, pin, _ = _fixture(tmp_path)
    destination.write_bytes(source.read_bytes())
    with _endpoint(source, ()) as (origin, paths, _, _, requests):
        result = replicate_archive(
            origin + paths[0],
            destination,
            catalog,
            http=True,
            expected_manifest_sha256=pin,
            reuse_destination=True,
        )
        assert not requests
    assert result.transferred_bytes == 0
    assert result.reused_bytes == source.stat().st_size


def test_destination_reuse_detects_competing_publication(tmp_path, monkeypatch):
    source, catalog, destination, pin, _ = _fixture(tmp_path)
    save_state_dict({"third_party": torch.arange(4)}, tmp_path / "other.tza")
    replacement = tmp_path / "other.tza"
    incumbent = replacement.read_bytes()
    verify = replication._verify_stage

    def publish_another_revision(*args):
        initial = verify(*args)
        os.replace(replacement, destination)
        return initial

    with monkeypatch.context() as patch:
        patch.setattr(replication, "_verify_stage", publish_another_revision)
        with pytest.raises(
            IntegrityError, match="destination changed during reuse"
        ):
            replicate_archive(
                source,
                destination,
                catalog,
                expected_manifest_sha256=pin,
                reuse_destination=True,
            )
    assert destination.read_bytes() == incumbent
    assert _stage(destination).read_bytes() == source.read_bytes()
    result = replicate_archive(
        source,
        destination,
        catalog,
        expected_manifest_sha256=pin,
        reuse_destination=True,
    )
    assert result.transferred_bytes == 0
    assert destination.read_bytes() == source.read_bytes()


def test_replica_plan_reports_staged_and_destination_bytes_without_writes(
    tmp_path, capsys
):
    source, catalog, output, pin, _ = _fixture(tmp_path)
    expected = source.read_bytes()
    previous = bytearray(expected)
    previous[3 * _CHUNK + 17] ^= 1
    output.write_bytes(previous)
    stage = _stage(output)
    first = plan_archive_replica(output, catalog, expected_manifest_sha256=pin)
    assert (
        first.remaining_bytes == len(expected)
        and first.remote_payload_requests == 1
    )
    assert not stage.exists()

    _write_stage(stage, expected[: 2 * _CHUNK])
    main(
        [
            "plan-archive-replica",
            str(output),
            str(catalog),
            "--manifest-sha256",
            pin,
            "--reuse-destination",
        ]
    )
    planned = json.loads(capsys.readouterr().out)
    assert planned == {
        "sha256": hashlib.sha256(expected).hexdigest(),
        "size": len(expected),
        "staged_bytes": 2 * _CHUNK,
        "destination_bytes": len(expected) - 3 * _CHUNK,
        "remaining_bytes": _CHUNK,
        "remote_payload_requests": 1,
    }
    assert stage.read_bytes() == expected[: 2 * _CHUNK]
    assert output.read_bytes() == previous


def test_replica_plan_does_not_report_progress_from_a_changing_file(
    tmp_path, monkeypatch
):
    source, catalog, output, pin, _ = _fixture(tmp_path)
    stage = _stage(output)
    _write_stage(stage, source.read_bytes()[:_CHUNK])
    classify = replication._classify_blocks

    def disturb(*args, **kwargs):
        yield from classify(*args, **kwargs)
        with stage.open("ab") as file:
            file.write(b"more")

    monkeypatch.setattr(replication, "_classify_blocks", disturb)
    previous = output.read_bytes()
    with pytest.raises(
        IntegrityError, match="staging file changed during planning"
    ):
        plan_archive_replica(output, catalog, expected_manifest_sha256=pin)
    assert output.read_bytes() == previous


@pytest.mark.parametrize("damaged_prior", [False, True])
def test_replica_reuses_relocated_blocks_from_a_trusted_previous_manifest(
    tmp_path, damaged_prior
):
    from torcharchive.format import HEADER

    old, current, previous_manifest, manifest = (
        tmp_path / name
        for name in (
            "published",
            "current",
            "previous.replica",
            "current.replica",
        )
    )
    pad = torch.full((_CHUNK - HEADER.size,), 53, dtype=torch.uint8)
    values = {
        name: torch.cat(
            (
                torch.full((_CHUNK,), start, dtype=torch.uint8),
                torch.full((_CHUNK,), start + 1, dtype=torch.uint8),
            )
        )
        for name, start in (("one", 1), ("two", 17), ("three", 25))
    }
    save_state_dict({"pad": pad, **values}, old)
    save_state_dict(
        {
            "pad": pad,
            **{name: values[name] for name in ("three", "one", "two")},
        },
        current,
    )
    before = build_replica_manifest(old, previous_manifest, chunk_bytes=_CHUNK)
    fingerprint = build_replica_manifest(current, manifest, chunk_bytes=_CHUNK)
    if damaged_prior:
        with old.open("r+b") as file:
            file.seek(_CHUNK)
            file.write(b"\x00")
    incumbent = old.read_bytes()
    old_plan = plan_archive_replica(
        old,
        manifest,
        expected_manifest_sha256=fingerprint,
        reuse_destination=True,
    )
    options = {
        "expected_manifest_sha256": fingerprint,
        "destination_manifest": previous_manifest,
        "expected_destination_manifest_sha256": before,
    }
    plan = plan_archive_replica(old, manifest, **options)
    existing_bytes = (7 - int(damaged_prior)) * _CHUNK
    assert old_plan.destination_bytes == _CHUNK
    assert plan.destination_bytes == existing_bytes
    assert plan.remaining_bytes == current.stat().st_size - existing_bytes
    assert old.read_bytes() == incumbent and not _stage(old).exists()

    with _endpoint(current, ()) as (origin, paths, _, _, requests):
        result = replicate_archive(
            origin + paths[0], old, manifest, http=True, **options
        )
        bodies = [row[4] for row in requests if row[4] > 1]
        assert sum(bodies) == plan.remaining_bytes
        assert len(bodies) == plan.remote_payload_requests
    assert result.transferred_bytes == plan.remaining_bytes
    assert result.reused_bytes == plan.destination_bytes
    assert old.read_bytes() == current.read_bytes()
    assert result.sha256 == hashlib.sha256(current.read_bytes()).hexdigest()


def test_relocated_replica_rejects_untrusted_prior_catalog_before_staging(
    tmp_path,
):
    source, catalog, destination, fingerprint, _ = _fixture(tmp_path)
    previous = tmp_path / "previous.replica"
    build_replica_manifest(destination, previous, chunk_bytes=_CHUNK)
    original = destination.read_bytes()
    with pytest.raises(IntegrityError, match="Replica manifest SHA-256"):
        replicate_archive(
            source,
            destination,
            catalog,
            expected_manifest_sha256=fingerprint,
            destination_manifest=previous,
            expected_destination_manifest_sha256="0" * 64,
        )
    assert destination.read_bytes() == original
    assert not _stage(destination).exists()


def test_replica_cli_plan_matches_copy_with_a_previous_manifest(
    tmp_path, capsys
):
    from torcharchive.format import HEADER

    source, output, previous, current = (
        tmp_path / name
        for name in ("new.tza", "copy.tza", "previous.replica", "new.replica")
    )
    pad = torch.full((_CHUNK - HEADER.size,), 53, dtype=torch.uint8)
    first = torch.full((_CHUNK,), 9, dtype=torch.uint8)
    second = torch.full((_CHUNK,), 13, dtype=torch.uint8)
    save_state_dict({"pad": pad, "one": first, "two": second}, output)
    save_state_dict({"pad": pad, "two": second, "one": first}, source)
    before = build_replica_manifest(output, previous, chunk_bytes=_CHUNK)
    now = build_replica_manifest(source, current, chunk_bytes=_CHUNK)
    options = [
        str(output),
        str(current),
        "--manifest-sha256",
        now,
        "--destination-manifest",
        str(previous),
        "--destination-manifest-sha256",
        before,
    ]
    original = output.read_bytes()
    main(["plan-archive-replica", *options])
    plan = json.loads(capsys.readouterr().out)
    assert plan["destination_bytes"] == 3 * _CHUNK
    assert output.read_bytes() == original

    main(["replicate-archive", str(source), *options])
    result = json.loads(capsys.readouterr().out)
    assert plan["remaining_bytes"] == result["transferred_bytes"]
    assert output.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("revision_changes", [False, True])
def test_http_replica_retries_interrupted_range_on_same_snapshot(
    tmp_path, revision_changes
):
    from contextlib import contextmanager

    from torcharchive._ranges import MAX_RANGE_BYTES
    from test_http import endpoint

    source, catalog, destination = (
        tmp_path / name
        for name in ("archive.tza", "archive.replica", "copy.tza")
    )
    save_state_dict(
        {"weight": torch.arange(2 * MAX_RANGE_BYTES + 7, dtype=torch.uint8)},
        source,
    )
    anchor = build_replica_manifest(source, catalog, chunk_bytes=_CHUNK)
    destination.write_bytes(b"existing archive")
    original = source.read_bytes()
    with contextmanager(endpoint.__wrapped__)(tmp_path) as server:
        server.archive = original
        interrupted = []

        def reply(status, headers, payload):
            span = dict(headers)["Content-Range"]
            if span.startswith(f"bytes {MAX_RANGE_BYTES}-") and not interrupted:
                interrupted.append(_stage(destination).stat().st_size)
                if revision_changes:
                    server.etag = '"replacement"'
                return status, [*headers, ("Connection", "close")], payload[:-8]
            return status, headers, payload

        server.reply = reply
        kwargs = {
            "expected_manifest_sha256": anchor,
            "max_retries": 2,
            "http": True,
        }
        if revision_changes:
            with pytest.raises(IntegrityError, match="changed"):
                replicate_archive(server.url, destination, catalog, **kwargs)
            assert destination.read_bytes() == b"existing archive"
            assert _stage(destination).stat().st_size == MAX_RANGE_BYTES
        else:
            result = replicate_archive(
                server.url, destination, catalog, **kwargs
            )
            assert result.transferred_bytes == len(original)
            assert destination.read_bytes() == original
            assert not _stage(destination).exists()

        assert interrupted == [MAX_RANGE_BYTES]
        attempts = [
            (start, stop, match) for start, stop, match, *_ in server.requests
        ]
        assert attempts[2] == attempts[3]
        assert (
            len([item for item in attempts if item[0] == MAX_RANGE_BYTES]) == 2
        )


def test_replica_retries_short_s3_body_on_the_recorded_version(
    tmp_path, monkeypatch
):
    boto3 = pytest.importorskip("boto3")
    from botocore.config import Config

    from torcharchive._ranges import MAX_RANGE_BYTES

    source = tmp_path / "current.tza"
    catalog = tmp_path / "manifest"
    destination = tmp_path / "verified.tza"
    save_state_dict(
        {"weight": torch.zeros(MAX_RANGE_BYTES + 75, dtype=torch.uint8)}, source
    )
    fingerprint = build_replica_manifest(source, catalog, chunk_bytes=_CHUNK)
    with _endpoint(source, (), s3=True) as (origin, paths, _, faults, requests):
        client = boto3.client(
            "s3",
            endpoint_url=origin,
            region_name="us-east-1",
            aws_access_key_id="fixture",
            aws_secret_access_key="synthetic-test-only",
            config=Config(
                proxies={},
                s3={"addressing_style": "path"},
                retries={"total_max_attempts": 1},
            ),
        )
        request = client.get_object
        short = []

        def cut_once(**options):
            if (
                options["Range"].startswith(f"bytes={MAX_RANGE_BYTES}-")
                and not short
            ):
                short.append(options["VersionId"])
                faults[paths[0]] = "truncate"
                try:
                    return request(**options)
                finally:
                    del faults[paths[0]]
            return request(**options)

        monkeypatch.setattr(client, "get_object", cut_once)
        with closing(client):
            result = replicate_archive(
                "s3://" + paths[0].lstrip("/") + "?versionId=version-0",
                destination,
                catalog,
                s3=True,
                s3_client=client,
                expected_manifest_sha256=fingerprint,
                max_retries=1,
            )
    assert result.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert destination.read_bytes() == source.read_bytes()
    assert short == ["version-0"]
    tail = [
        entry
        for entry in requests
        if entry[2] and entry[2].startswith(f"bytes={MAX_RANGE_BYTES}-")
    ]
    assert len(tail) == 2 and tail[0][4] + 1 == tail[1][4]
    assert all(entry[-1] == "versionId=version-0" for entry in tail)


def test_replica_retry_budget_does_not_retry_a_complete_bad_payload(tmp_path):
    source, catalog, destination, fingerprint, _ = _fixture(tmp_path)
    previous = destination.read_bytes()
    with _endpoint(source, ()) as (origin, paths, data, _, requests):
        changed = bytearray(data[paths[0]])
        changed[_CHUNK + 17] ^= 1
        data[paths[0]] = bytes(changed)
        with pytest.raises(IntegrityError, match="block at byte"):
            replicate_archive(
                origin + paths[0],
                destination,
                catalog,
                expected_manifest_sha256=fingerprint,
                max_retries=2,
                http=True,
            )
        assert len([request for request in requests if request[4] > 1]) == 1
    assert destination.read_bytes() == previous


def test_replica_cli_retries_an_initial_gateway_error(tmp_path, capsys):
    from contextlib import contextmanager

    from test_http import endpoint

    source, catalog, destination, fingerprint, _ = _fixture(tmp_path)
    original = source.read_bytes()
    with contextmanager(endpoint.__wrapped__)(tmp_path) as server:
        server.archive = original

        def first_gateway_error(status, headers, body):
            if len(server.requests) == 1:
                return 503, [("Content-Length", "0")], b""
            return status, headers, body

        server.reply = first_gateway_error
        main(
            [
                "replicate-archive",
                server.url,
                str(destination),
                str(catalog),
                "--http",
                "--manifest-sha256",
                fingerprint,
                "--max-retries",
                "1",
            ]
        )
        assert [item[:2] for item in server.requests[:2]] == [(0, 0), (0, 0)]
    result = json.loads(capsys.readouterr().out)
    assert result["sha256"] == hashlib.sha256(original).hexdigest()
    assert destination.read_bytes() == original
