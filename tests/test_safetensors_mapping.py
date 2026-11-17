import hashlib

import pytest
import torch

from torcharchive import ArchiveError, IntegrityError, map_safetensors_state_dict
from torcharchive.safetensors_io import _read_header


def _checkpoint(path):
    official = pytest.importorskip("safetensors.torch")
    torch.manual_seed(19)
    original = torch.nn.Linear(12, 4, dtype=torch.bfloat16)
    state = original.state_dict()
    official.save_file(
        {**state, "unused": torch.zeros(1 << 16, dtype=torch.uint8)},
        path,
        metadata={"format": "pt"},
    )
    with path.open("rb") as file:
        records, _, base, header = _read_header(
            file, path.stat().st_size, include_sha256=True
        )
        digests = {}
        for name, record in records.items():
            file.seek(base + record.start)
            digests[name] = hashlib.sha256(
                file.read(record.end - record.start)
            ).hexdigest()
    return original, records, base, header, digests


def test_verified_safetensors_mapping_hydrates_meta_model_and_keeps_file_unchanged(
    tmp_path,
):
    source = tmp_path / "official.safetensors"
    original, _, _, header, digests = _checkpoint(source)
    before = source.read_bytes()
    values = map_safetensors_state_dict(
        source,
        names=("weight", "bias"),
        expected_header_sha256=header.upper(),
        tensor_sha256={name: digests[name] for name in ("weight", "bias")},
        max_mapping_bytes=1 << 16,
    )
    assert list(values) == ["weight", "bias"]
    model = torch.nn.Linear(12, 4, dtype=torch.bfloat16, device="meta")
    model.load_state_dict(values, assign=True)
    assert model.weight.data_ptr() == values["weight"].data_ptr()
    inputs = torch.arange(24, dtype=torch.bfloat16).reshape(2, 12)
    assert model(inputs).equal(original(inputs))
    with torch.no_grad():
        model.weight.add_(3)
    assert source.read_bytes() == before


def test_mapping_selected_safetensors_checks_header_and_required_digest_before_mapping(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "official.safetensors"
    _, _, _, header, digests = _checkpoint(source)

    def not_called(*args, **kwargs):
        pytest.fail("failed Safetensors preflight reached the mapper")

    monkeypatch.setattr("torcharchive.safetensors_io.map_raw_torch", not_called)
    with pytest.raises(IntegrityError, match="header SHA-256"):
        map_safetensors_state_dict(
            source,
            names="weight",
            expected_header_sha256="0" * 64,
            tensor_sha256=digests,
        )
    with pytest.raises(IntegrityError, match="missing for 'weight'"):
        map_safetensors_state_dict(
            source,
            names="weight",
            expected_header_sha256=header,
            tensor_sha256={"bias": digests["bias"]},
        )
    with pytest.raises(ValueError, match="trusted Safetensors header"):
        map_safetensors_state_dict(
            source, expected_header_sha256=None, tensor_sha256=digests
        )


def test_safetensors_mapping_checks_selected_bytes_and_skips_damaged_unused_payload(
    tmp_path,
):
    source = tmp_path / "official.safetensors"
    reference, records, base, header, digests = _checkpoint(source)
    state = reference.state_dict()
    with source.open("r+b") as file:
        file.seek(base + records["unused"].start)
        file.write(b"\x09")
    selected = map_safetensors_state_dict(
        source,
        names="weight",
        expected_header_sha256=header,
        tensor_sha256=digests,
    )
    assert selected["weight"].equal(state["weight"])
    del selected
    with pytest.raises(IntegrityError, match="unused.*SHA-256"):
        map_safetensors_state_dict(
            source, expected_header_sha256=header, tensor_sha256=digests
        )
    with pytest.raises(ArchiveError, match="exceeding the limit"):
        map_safetensors_state_dict(
            source,
            names="weight",
            expected_header_sha256=header,
            tensor_sha256=digests,
            max_mapping_bytes=1,
        )


@pytest.fixture
def indexed_checkpoint(tmp_path):
    import json

    official = pytest.importorskip("safetensors.torch")
    state = {
        "linear.weight": torch.arange(48, dtype=torch.float32).reshape(4, 12),
        "linear.bias": torch.arange(4, dtype=torch.float32),
        "auxiliary": torch.arange(64, dtype=torch.bfloat16),
        "omitted": torch.zeros(65536, dtype=torch.uint8),
    }
    members = (
        ("retained/one.safetensors", ("linear.weight", "auxiliary")),
        ("retained/two.safetensors", ("linear.bias",)),
        ("not-downloaded/extra.safetensors", ("omitted",)),
    )
    booking = tmp_path / "model.safetensors.index.json"
    headers, payloads, keys = {}, {}, {}
    for member, names in members:
        path = tmp_path / member
        path.parent.mkdir(exist_ok=True)
        official.save_file(
            {name: state[name] for name in names},
            path,
            metadata={"format": "pt"},
        )
        with path.open("rb") as file:
            items, _, base, headers[member] = _read_header(
                file, path.stat().st_size, include_sha256=True
            )
            for name in names:
                record = items[name]
                file.seek(base + record.start)
                payloads[name] = hashlib.sha256(
                    file.read(record.end - record.start)
                ).hexdigest()
                keys[name] = member
    booking.write_text(
        json.dumps(
            {
                "weight_map": keys,
                "metadata": {
                    "total_size": sum(value.nbytes for value in state.values())
                },
            }
        )
    )
    return booking, headers, payloads, keys, state


def test_mapped_local_hugging_face_selection_omits_missing_shards_and_preserves_order(
    tmp_path,
    indexed_checkpoint,
    monkeypatch,
):
    from torcharchive import map_safetensors_index_state_dict, safetensors_index

    index, headers, digests, members, state = indexed_checkpoint
    (tmp_path / members["omitted"]).unlink()
    anchor = hashlib.sha256(index.read_bytes()).hexdigest()
    names = ("auxiliary", "linear.bias", "linear.weight")
    original_mapper = safetensors_index.map_raw_torch
    mapped_calls = []

    def track(file, tensors, **kwargs):
        tensors = tuple(tensors)
        mapped_calls.append(tuple(info.name for info in tensors))
        return original_mapper(file, tensors, **kwargs)

    monkeypatch.setattr(safetensors_index, "map_raw_torch", track)
    values = map_safetensors_index_state_dict(
        index,
        names=names,
        expected_index_sha256=anchor,
        shard_header_sha256={
            members[name]: headers[members[name]] for name in names
        },
        tensor_sha256={name: digests[name] for name in names},
        max_shard_mapping_bytes=65536,
    )
    assert list(values) == list(names)
    assert mapped_calls == [("auxiliary", "linear.weight"), ("linear.bias",)]
    assert all(values[name].equal(state[name]) for name in names)
    retained = tmp_path / members["linear.weight"]
    file_before = retained.read_bytes()
    values["linear.weight"].add_(7)
    assert retained.read_bytes() == file_before


def test_hugging_face_mapping_rejects_missing_headers_and_later_invalid_payload(
    tmp_path,
    indexed_checkpoint,
):
    from torcharchive import map_safetensors_index_state_dict

    index, headers, digests, members, _ = indexed_checkpoint
    anchor = hashlib.sha256(index.read_bytes()).hexdigest()
    options = {"expected_index_sha256": anchor, "tensor_sha256": digests}
    names = ("linear.weight", "linear.bias")
    with pytest.raises(IntegrityError, match="header digest is missing"):
        map_safetensors_index_state_dict(
            index, names=names, shard_header_sha256={}, **options
        )
    with pytest.raises(IntegrityError, match="header SHA-256"):
        map_safetensors_index_state_dict(
            index,
            names=names,
            shard_header_sha256={**headers, members["linear.bias"]: "0" * 64},
            **options,
        )
    corrupted = tmp_path / members["linear.bias"]
    valid = corrupted.read_bytes()
    corrupted.write_bytes(valid[:-1] + bytes([valid[-1] ^ 1]))
    with pytest.raises(IntegrityError, match="linear.bias.*SHA-256"):
        map_safetensors_index_state_dict(
            index, names=names, shard_header_sha256=headers, **options
        )
    assert "linear.weight" in map_safetensors_index_state_dict(
        index, names="linear.weight", shard_header_sha256=headers, **options
    )


def test_safetensors_fingerprint_reads_only_selected_payload_and_round_trips(
    tmp_path, monkeypatch
):
    from torcharchive import fingerprint_safetensors, safetensors_io

    source = tmp_path / "known.safetensors"
    original, records, offset, header, expected = _checkpoint(source)
    traces = []
    original_chunks = safetensors_io._range_chunks

    def traced(file, start, width, chunk_bytes):
        traces.append((start, width, chunk_bytes))
        yield from original_chunks(file, start, width, chunk_bytes)

    monkeypatch.setattr(safetensors_io, "_range_chunks", traced)
    option = fingerprint_safetensors(source, names="weight", chunk_bytes=31)
    record = records["weight"]
    assert traces == [(offset + record.start, record.end - record.start, 31)]
    assert option == {
        "expected_header_sha256": header,
        "tensor_sha256": {"weight": expected["weight"]},
    }
    mapped = map_safetensors_state_dict(source, names="weight", **option)
    assert mapped["weight"].equal(original.weight)
    previous = len(traces)
    with pytest.raises(ArchiveError, match="headers exceed their size limit"):
        fingerprint_safetensors(source, max_header_bytes=offset - 1)
    assert len(traces) == previous


def test_safetensors_fingerprint_does_not_return_digests_after_a_revision_change(
    tmp_path, monkeypatch
):
    import os

    from torcharchive import fingerprint_safetensors, safetensors_io

    source = tmp_path / "weights.safetensors"
    _checkpoint(source)
    original = safetensors_io._fingerprint_payloads

    def edit(*args, **kwargs):
        known = original(*args, **kwargs)
        initial = source.stat()
        os.utime(
            source,
            ns=(initial.st_atime_ns, initial.st_mtime_ns + 2_000_000_000),
        )
        return known

    monkeypatch.setattr(safetensors_io, "_fingerprint_payloads", edit)
    with pytest.raises(IntegrityError, match="changed during conversion"):
        fingerprint_safetensors(source, names="weight")


def test_hugging_face_fingerprint_can_be_used_to_map_a_partial_local_cache(
    tmp_path,
    indexed_checkpoint,
):
    from torcharchive import (
        fingerprint_safetensors_index,
        map_safetensors_index_state_dict,
    )

    index, headers, digests, members, state = indexed_checkpoint
    (tmp_path / members["omitted"]).unlink()
    names = ("linear.bias", "auxiliary", "linear.weight")
    known = fingerprint_safetensors_index(index, names=names, chunk_bytes=13)
    assert (
        known["expected_index_sha256"]
        == hashlib.sha256(index.read_bytes()).hexdigest()
    )
    assert known["shard_header_sha256"] == {
        members[name]: headers[members[name]] for name in names
    }
    assert known["tensor_sha256"] == {name: digests[name] for name in names}
    assert tuple(known["tensor_sha256"]) == names
    mapped = map_safetensors_index_state_dict(index, names=names, **known)
    assert all(mapped[name].equal(state[name]) for name in names)


def test_hugging_face_fingerprint_checks_index_did_not_change_after_data_reads(
    indexed_checkpoint, monkeypatch
):
    from torcharchive import fingerprint_safetensors_index, safetensors_index

    index, _, _, _, _ = indexed_checkpoint
    original = safetensors_index._fingerprint_payloads

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        index.write_bytes(index.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(safetensors_index, "_fingerprint_payloads", change)
    with pytest.raises(IntegrityError, match="index.json.*changed"):
        fingerprint_safetensors_index(index, names="linear.weight")


def test_fingerprint_cli_outputs_direct_mapping_arguments_for_file_and_index(
    tmp_path, indexed_checkpoint, capsys
):
    import json

    from torcharchive import map_safetensors_index_state_dict
    from torcharchive.cli import main

    command = "fingerprint-safetensors"
    source = tmp_path / "trusted-file.safetensors"
    original, _, _, _, _ = _checkpoint(source)
    main([command, str(source), "weight", "--chunk-bytes", "37"])
    single = json.loads(capsys.readouterr().out)
    assert map_safetensors_state_dict(source, names="weight", **single)[
        "weight"
    ].equal(original.weight)

    index, _, _, members, state = indexed_checkpoint
    (tmp_path / members["omitted"]).unlink()
    main(
        [command, str(index), "linear.bias", "--sharded", "--chunk-bytes", "29"]
    )
    sharded = json.loads(capsys.readouterr().out)
    assert map_safetensors_index_state_dict(
        index, names="linear.bias", **sharded
    )["linear.bias"].equal(state["linear.bias"])
    assert list(sharded["shard_header_sha256"]) == [members["linear.bias"]]

    with pytest.raises(SystemExit) as failed:
        main([command, str(source), "--chunk-bytes", "0"])
    assert failed.value.code == 1
    diagnostics = capsys.readouterr()
    assert not diagnostics.out and "positive integer" in diagnostics.err


def test_local_index_import_accepts_verified_fingerprints_and_preserves_output_on_bad_header(
    tmp_path,
    indexed_checkpoint,
):
    from torcharchive import (
        ArchiveReader,
        fingerprint_safetensors_index,
        import_safetensors_index,
    )

    index, _, _, members, state = indexed_checkpoint
    (tmp_path / members["omitted"]).unlink()
    names = ("linear.bias", "linear.weight")
    pins = fingerprint_safetensors_index(index, names=names)
    destination = tmp_path / "selected.tza"
    import_safetensors_index(
        index, destination, names=names, selected_shards_only=True, **pins
    )
    prior = destination.read_bytes()
    with ArchiveReader(destination) as archive:
        assert all(archive[name].equal(state[name]) for name in names)

    last = tmp_path / members["linear.weight"]
    data = last.read_bytes()
    revised = data.replace(b'"pt"', b'"rx"', 1)
    assert len(revised) == len(data) and revised != data
    last.write_bytes(revised)
    with pytest.raises(IntegrityError, match="header SHA-256"):
        import_safetensors_index(
            index, destination, names=names, selected_shards_only=True, **pins
        )
    assert destination.read_bytes() == prior


def test_safetensors_import_cli_consumes_a_fingerprint_report_for_file_and_index(
    tmp_path,
    indexed_checkpoint,
    capsys,
):
    from torcharchive import ArchiveReader
    from torcharchive.cli import main

    file = tmp_path / "trusted.safetensors"
    sample, _, _, _, _ = _checkpoint(file)
    report = tmp_path / "fingerprint.json"
    main(["fingerprint-safetensors", str(file), "weight"])
    report.write_text(capsys.readouterr().out)

    target = tmp_path / "selected.tza"
    verified = [
        "import-safetensors",
        str(file),
        str(target),
        "weight",
        "--fingerprint-file",
        str(report),
    ]
    main(verified)
    with ArchiveReader(target) as archive:
        assert archive["weight"].equal(sample.weight)
    incumbent = target.read_bytes()
    with pytest.raises(SystemExit) as conflict:
        main([*verified, "--header-sha256", "0" * 64])
    assert conflict.value.code == 1 and target.read_bytes() == incumbent
    old = report.read_bytes()
    report.write_bytes(
        old.replace(
            b'"tensor_sha256":', b'"tensor_sha256":{},"tensor_sha256":', 1
        )
    )
    with pytest.raises(SystemExit) as malformed:
        main(verified)
    assert malformed.value.code == 1 and target.read_bytes() == incumbent
    assert "fingerprint report" in capsys.readouterr().err

    index, _, _, files, state = indexed_checkpoint
    (tmp_path / files["omitted"]).unlink()
    main(["fingerprint-safetensors", str(index), "linear.bias", "--sharded"])
    report.write_text(capsys.readouterr().out)
    main(
        [
            "import-safetensors-index",
            str(index),
            str(target),
            "linear.bias",
            "--fingerprint-file",
            str(report),
        ]
    )
    with ArchiveReader(target) as archive:
        assert archive["linear.bias"].equal(state["linear.bias"])


def test_safetensors_index_limits_sum_of_file_mapping_spans(
    tmp_path, indexed_checkpoint, monkeypatch
):
    import mmap

    from torcharchive import (
        fingerprint_safetensors_index,
        map_safetensors_index_state_dict,
    )

    index, _, _, members, state = indexed_checkpoint
    names = ("linear.bias", "linear.weight")
    (tmp_path / members["omitted"]).unlink()
    proof = fingerprint_safetensors_index(index, names=names)
    operations = []
    original = mmap.mmap

    def track(descriptor, length, *, access, offset):
        operations.append(length)
        return original(descriptor, length, access=access, offset=offset)

    monkeypatch.setattr(mmap, "mmap", track)
    mapped = map_safetensors_index_state_dict(index, names=names, **proof)
    assert list(mapped) == list(names) and len(operations) == 2
    combined = sum(operations)
    operations.clear()
    with pytest.raises(ArchiveError, match="total mapping limit"):
        map_safetensors_index_state_dict(
            index, names=names, max_total_mapping_bytes=combined - 1, **proof
        )
    assert len(operations) == 1
    operations.clear()
    mapped = map_safetensors_index_state_dict(
        index, names=names, max_total_mapping_bytes=combined, **proof
    )
    assert sum(operations) == combined
    assert all(mapped[name].equal(state[name]) for name in names)
