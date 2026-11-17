import hashlib
import json
import struct

import numpy as np
import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    RemoteSafetensorsIndexReader,
    SafetensorsRowReader,
    build_safetensors_row_catalog,
    load_s3_safetensors_receipt,
    publish_s3_safetensors,
    safetensors_remote,
    save_state_dict,
)
from torcharchive.cli import main
from test_s3_shards import _loopback
from test_safetensors_publish import INDEX, INDEX_PATH, OBJECT_ROOT
from test_safetensors_remote import INDEX_NAME, _Object
from test_safetensors_remote import storage_server as _storage_server

_BLOCK = 4096
_NAME = "embedding.weight"
storage_server = _storage_server


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def publication(tmp_path):
    official = pytest.importorskip("safetensors.torch")
    model = torch.nn.Embedding(32769, 4)
    with torch.no_grad():
        values = torch.arange(model.weight.numel()).reshape(model.weight.shape)
        model.weight.copy_(values / 16)
    native = tmp_path / "model.tza"
    save_state_dict(
        {
            _NAME: model.weight,
            "z.bfloat": torch.arange(24, dtype=torch.bfloat16).reshape(6, 4),
            "z.empty": torch.empty(0, 5, dtype=torch.bfloat16),
            "z.empty-width": torch.empty(4, 0),
            "z.unused": torch.arange(4096, dtype=torch.uint8),
        },
        native,
    )
    with _loopback() as (server, client):
        receipt = publish_s3_safetensors(
            native, INDEX, max_shard_bytes=model.weight.nbytes, s3_client=client
        )
        index = server.object(INDEX_PATH).data
        mapping = json.loads(index)["weight_map"]
        selected = mapping[_NAME]
        path = f"{OBJECT_ROOT}/{selected}"
        selected_object = server.object(path)
        wire = selected_object.data
        local = tmp_path / "original.safetensors"
        local.write_bytes(wire)
        reference = official.load_file(local)[_NAME]
        assert torch.equal(reference, model.weight)
        yield server, client, receipt, model, reference, path, wire


def _ranges(server, path=None):
    return [
        (event[0], event[2], event[3], event[4])
        for event in server.events
        if event[1] == "GET" and (path is None or event[0] == path)
    ]


def _build(tmp_path, receipt, client, *, names=(_NAME,)):
    path = tmp_path / "model.rows"
    with receipt.open_reader(s3_client=client) as reader:
        anchor = build_safetensors_row_catalog(
            reader, path, names=names, block_bytes=_BLOCK
        )
    assert anchor == _sha(path.read_bytes())
    return path, anchor


@pytest.mark.parametrize("block_bytes", [4096, 6000])
def test_catalog_creation_batches_digest_blocks_in_one_s3_range(
    publication, tmp_path, block_bytes
):
    server, client, receipt, _, reference, path, wire = publication
    catalog = tmp_path / "bounded.rows"
    with receipt.open_reader(s3_client=client) as reader:
        reader.info(_NAME)
        server.events.clear()
        anchor = build_safetensors_row_catalog(
            reader, catalog, names=[_NAME], block_bytes=block_bytes
        )
        payload = 8 + struct.unpack_from("<Q", wire)[0]
        received = [
            (start, stop)
            for _, _, start, stop in _ranges(server, path)
            if start is not None and start >= payload
        ]
        assert received == [(payload, len(wire) - 1)]
        rows = SafetensorsRowReader(reader, catalog, expected_sha256=anchor)
        assert rows.read_rows(_NAME, 359, 390).equal(reference[359:390])


def test_s3_read_rows_checks_only_intersecting_blocks(publication, tmp_path):
    server, client, receipt, model, reference, path, wire = publication
    catalog, anchor = _build(
        tmp_path, receipt, client, names=(_NAME, "z.empty", "z.empty-width")
    )
    selected = next(
        shard
        for shard in receipt.shards
        if shard.uri.endswith(path.split("/")[-1])
    )
    with server.lock:
        server.object(INDEX_PATH).store(b"new pointer")
        server.object(path).store(b"new payload")
    with receipt.open_reader(s3_client=client) as network:
        rows = SafetensorsRowReader(network, catalog, expected_sha256=anchor)
        network.info(_NAME)
        server.events.clear()
        result = rows.read_rows(_NAME, 253, 259)
        assert torch.equal(result, reference[253:259])
        assert torch.equal(result, model(torch.arange(253, 259)).detach())
        header = 8 + struct.unpack_from("<Q", wire)[0]
        version = selected.publication.version_id
        assert _ranges(server) == [
            (path, version, header, header + 2 * _BLOCK - 1),
        ]
        server.events.clear()
        assert torch.equal(rows.read_rows(_NAME, 32768, 32769), reference[-1:])
        assert _ranges(server) == [
            (path, version, header + 128 * _BLOCK, len(wire) - 1)
        ]
        output = tmp_path / "selected.tza"
        rows.write_archive(output, _NAME, 4095, 4100, compression="zlib")
        with ArchiveReader(output) as reader:
            assert torch.equal(reader.read(_NAME), reference[4095:4100])
        assert rows.read_rows("z.empty", 0, 0).shape == (0, 5)
        assert rows.read_rows("z.empty-width", 1, 3).shape == (2, 0)
        with pytest.raises(ValueError, match="row bounds"):
            rows.read_rows(_NAME, 4, 3)
        with pytest.raises(TypeError, match="integers"):
            rows.read_rows(_NAME, True, 2)
        with pytest.raises(KeyError):
            rows.read_rows("z.unused", 0, 1)

    with receipt.open_reader(
        s3_client=client, max_selection_bytes=32
    ) as network:
        rows = SafetensorsRowReader(network, catalog, expected_sha256=anchor)
        with pytest.raises(ArchiveError, match="materialization byte limit"):
            rows.read_rows(_NAME, 253, 259)
        rows.write_archive(output, _NAME, 253, 259)
        with ArchiveReader(output) as reader:
            assert torch.equal(reader.read(_NAME), reference[253:259])


def test_safetensors_rows_fill_the_exact_caller_owned_numpy_span(
    publication, tmp_path, monkeypatch
):
    server, client, receipt, _, reference, path, wire = publication
    catalog, anchor = _build(
        tmp_path,
        receipt,
        client,
        names=(_NAME, "z.bfloat", "z.empty", "z.empty-width"),
    )
    expected = reference[253:259].numpy()
    version = next(
        item.publication.version_id
        for item in receipt.shards
        if item.uri.endswith(path.split("/")[-1])
    )
    with receipt.open_reader(
        s3_client=client, max_selection_bytes=16
    ) as network:
        rows = SafetensorsRowReader(network, catalog, expected_sha256=anchor)
        network.info(_NAME)
        arena = np.full((12, 4), -123, dtype=">f4")
        destination = arena[4:10]

        def reject_allocation(*args, **kwargs):
            pytest.fail(
                "Loading rows into NumPy should not allocate a PyTorch tensor"
            )

        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", reject_allocation)
            server.events.clear()
            assert (
                rows.read_numpy_rows_into(_NAME, 253, 259, destination)
                is destination
            )
        np.testing.assert_array_equal(destination, expected)
        np.testing.assert_array_equal(arena[:4], -123)
        np.testing.assert_array_equal(arena[10:], -123)
        header = 8 + struct.unpack_from("<Q", wire)[0]
        assert _ranges(server) == [
            (path, version, header, header + 2 * _BLOCK - 1)
        ]

        server.events.clear()
        invalid = arena[:, ::2]
        with pytest.raises(ArchiveError, match="writable and C-contiguous"):
            rows.read_numpy_rows_into(_NAME, 253, 259, invalid)
        with pytest.raises(ArchiveError, match="shape or dtype"):
            rows.read_numpy_rows_into(_NAME, 254, 259, destination)
        with pytest.raises(ArchiveError, match="materialization byte limit"):
            rows.read_rows(_NAME, 253, 259)
        assert not _ranges(server)
        empty = np.empty((0, 5), dtype="V2")
        assert (
            rows.read_numpy_rows_into("z.empty", 0, 0, empty, allow_opaque=True)
            is empty
        )
        empty_width = np.empty((2, 0), dtype=np.float32)
        assert (
            rows.read_numpy_rows_into("z.empty-width", 1, 3, empty_width)
            is empty_width
        )

        output = tmp_path / "selected.npy"
        assert rows.export_numpy_array(output, _NAME, 253, 259) == output
        mapped = np.load(output, mmap_mode="r", allow_pickle=False)
        assert not mapped.flags.writeable
        np.testing.assert_array_equal(mapped, expected)
        opaque = tmp_path / "opaque.npy"
        with pytest.raises(ArchiveError, match="allow_opaque"):
            rows.export_numpy_array(opaque, "z.bfloat", 2, 5)
        assert not opaque.exists()
        rows.export_numpy_array(opaque, "z.bfloat", 2, 5, allow_opaque=True)
        decoded = np.load(opaque, allow_pickle=False)
        expected_bits = (
            torch.arange(24, dtype=torch.bfloat16)
            .reshape(6, 4)[2:5]
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        assert decoded.shape == (3, 4) and decoded.dtype == np.dtype("V2")
        assert decoded.tobytes() == expected_bits


def test_http_mirror_reads_with_same_catalog_and_checks_revision(
    publication, tmp_path, storage_server
):
    server, client, receipt, _, reference, _, wire = publication
    catalog, anchor = _build(tmp_path, receipt, client)
    index = server.object(INDEX_PATH).data
    member = json.loads(index)["weight_map"][_NAME]
    storage_server.objects[INDEX_NAME] = _Object(index, '"mirror-index"', "v1")
    storage_server.objects[member] = _Object(wire, '"mirror-shard"', "v1")
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True
    ) as reader:
        rows = SafetensorsRowReader(reader, catalog, expected_sha256=anchor)
        reader.info(_NAME)
        storage_server.requests.clear()
        assert torch.equal(rows.read_rows(_NAME, 256, 257), reference[256:257])
        payload = 8 + struct.unpack_from("<Q", wire)[0]
        assert [
            request[2]
            for request in storage_server.requests
            if request[0] == "GET"
        ] == [(0, 0), (payload + _BLOCK, payload + 2 * _BLOCK - 1)]
        cli_output = tmp_path / "mirror.tza"
        main(
            [
                "read-safetensors-rows",
                storage_server.index,
                str(catalog),
                str(cli_output),
                _NAME,
                "256",
                "257",
                "--http",
                "--catalog-sha256",
                anchor,
            ]
        )
        with ArchiveReader(cli_output) as archive:
            assert torch.equal(archive.read(_NAME), reference[256:257])
        destination = tmp_path / "previous.tza"
        destination.write_bytes(b"previous")
        storage_server.objects[member].etag = '"changed"'
        with pytest.raises(IntegrityError, match="changed"):
            rows.write_archive(destination, _NAME, 7, 10)
        assert destination.read_bytes() == b"previous"


def test_catalog_substitution_and_corrupt_late_block_preserve_prior_output(
    publication, tmp_path
):
    server, client, receipt, _, _, object_path, wire = publication
    catalog, anchor = _build(tmp_path, receipt, client)
    output = tmp_path / "prior.tza"
    output.write_bytes(b"prior")
    raw = catalog.read_bytes()
    magic, size = struct.unpack_from("<8sI", raw)
    manifest = json.loads(raw[12 : 12 + size])
    digests = raw[12 + size :]

    def replace_manifest(data):
        encoded = json.dumps(data, separators=(",", ":")).encode()
        body = struct.pack("<8sI", magic, len(encoded)) + encoded + digests
        catalog.write_bytes(body)
        return _sha(body)

    with receipt.open_reader(s3_client=client) as reader:
        manifest["index_sha256"] = "0" * 64
        replaced = replace_manifest(manifest)
        with pytest.raises(IntegrityError, match="trusted fingerprint"):
            SafetensorsRowReader(reader, catalog, expected_sha256=anchor)
        with pytest.raises(IntegrityError, match="different index"):
            SafetensorsRowReader(reader, catalog, expected_sha256=replaced)

        manifest["index_sha256"] = receipt.index.sha256
        manifest["tensors"][_NAME][2] += 1
        replaced = replace_manifest(manifest)
        rows = SafetensorsRowReader(reader, catalog, expected_sha256=replaced)
        reader.info(_NAME)
        server.events.clear()
        with pytest.raises(IntegrityError, match="header or extent mismatch"):
            rows.write_archive(output, _NAME, 253, 259)
        assert not _ranges(server)
        assert output.read_bytes() == b"prior"

        catalog.write_bytes(raw[:-1])
        with pytest.raises(ArchiveError, match="Truncated"):
            SafetensorsRowReader(
                reader, catalog, expected_sha256=_sha(raw[:-1])
            )

        catalog.write_bytes(raw)
        rows = SafetensorsRowReader(reader, catalog, expected_sha256=anchor)
        payload = 8 + struct.unpack_from("<Q", wire)[0]
        modified_at = payload + 2 * _BLOCK + 10
        with server.lock:
            item = server.object(object_path)
            version = item.current
            etag, data = item.versions[version]
            item.versions[version] = (
                etag,
                data[:modified_at]
                + bytes([data[modified_at] ^ 1])
                + data[modified_at + 1 :],
            )
        rows.read_rows(_NAME, 253, 259)
        with pytest.raises(IntegrityError, match="row block 2"):
            rows.write_archive(output, _NAME, 500, 520)
        assert output.read_bytes() == b"prior"
        numpy_output = tmp_path / "prior.npy"
        numpy_output.write_bytes(b"incumbent NumPy file")
        with pytest.raises(IntegrityError, match="row block 2"):
            rows.export_numpy_array(numpy_output, _NAME, 500, 520)
        assert numpy_output.read_bytes() == b"incumbent NumPy file"
        assert not list(tmp_path.glob(".torcharchive-*"))
        with pytest.raises(IntegrityError, match="SHA-256"):
            build_safetensors_row_catalog(
                reader, catalog, names=[_NAME], block_bytes=_BLOCK
            )
        assert catalog.read_bytes() == raw


def test_cli_catalog_and_native_rows(
    publication, tmp_path, monkeypatch, capsys
):
    _, client, published, _, reference, _, _ = publication
    original = safetensors_remote._open_s3_client
    monkeypatch.setattr(
        safetensors_remote,
        "_open_s3_client",
        lambda timeout, _: original(timeout, client),
    )
    receipt = tmp_path / "receipt.json"
    receipt_sha = published.write_receipt(receipt)
    catalog = tmp_path / "model.rows"
    main(
        [
            "build-safetensors-row-catalog",
            str(receipt),
            str(catalog),
            _NAME,
            "--receipt-sha256",
            receipt_sha,
            "--block-bytes",
            str(_BLOCK),
        ]
    )
    checksum = capsys.readouterr().out.strip()
    assert checksum == _sha(catalog.read_bytes())
    with load_s3_safetensors_receipt(receipt).open_reader(
        s3_client=client
    ) as reader:
        rows = SafetensorsRowReader(reader, catalog, expected_sha256=checksum)
        assert torch.equal(rows.read_rows(_NAME, 253, 259), reference[253:259])
    output = tmp_path / "rows.tza"
    main(
        [
            "read-safetensors-rows",
            str(receipt),
            str(catalog),
            str(output),
            _NAME,
            "253",
            "259",
            "--catalog-sha256",
            checksum,
            "--receipt-sha256",
            receipt_sha,
        ]
    )
    with ArchiveReader(output) as reader:
        assert torch.equal(reader.read(_NAME), reference[253:259])


def test_sparse_safetensors_reads_each_block_of_the_receipt_version_once(
    publication, tmp_path
):
    server, client, receipt, model, reference, path, wire = publication
    catalog, anchor = _build(tmp_path, receipt, client)
    selected = next(
        shard
        for shard in receipt.shards
        if shard.uri.endswith(path.split("/")[-1])
    )
    version = selected.publication.version_id
    with server.lock:
        server.object(INDEX_PATH).store(b"new pointer")
        server.object(path).store(b"new payload")

    requested = (20001, 256, 0, 20000, 256, 32768)
    with receipt.open_reader(s3_client=client) as network:
        rows = SafetensorsRowReader(network, catalog, expected_sha256=anchor)
        network.info(_NAME)
        server.events.clear()
        with pytest.raises(ValueError, match="row index"):
            rows.gather_rows(_NAME, [0, 32769])
        assert _ranges(server) == []
        actual = rows.gather_rows(_NAME, requested)
        assert actual.equal(reference[list(requested)])
        assert actual.equal(model(torch.tensor(requested)).detach())
        header = 8 + struct.unpack_from("<Q", wire)[0]
        assert _ranges(server) == [
            (path, version, header, header + 2 * _BLOCK - 1),
            (path, version, header + 78 * _BLOCK, header + 79 * _BLOCK - 1),
            (path, version, header + 128 * _BLOCK, len(wire) - 1),
        ]


def test_sparse_numpy_rows_refill_the_original_buffer_after_failed_block(
    publication, tmp_path
):
    server, client, receipt, _, values, path, wire = publication
    catalog, anchor = _build(tmp_path, receipt, client)
    indices = [521, 3, 520, 3]
    destination = np.full((len(indices), 4), -71, dtype=np.float32)
    expected = values[indices].numpy()
    payload = 8 + struct.unpack_from("<Q", wire)[0]
    offset = payload + 2 * _BLOCK + 15
    selected = server.object(path)
    version = selected.current
    etag, original = selected.versions[version]
    altered = (
        original[:offset]
        + bytes((original[offset] ^ 1,))
        + original[offset + 1 :]
    )
    with receipt.open_reader(
        s3_client=client, max_selection_bytes=16
    ) as network:
        rows = SafetensorsRowReader(network, catalog, expected_sha256=anchor)
        network.info(_NAME)
        with server.lock:
            selected.versions[version] = (etag, altered)
        try:
            server.events.clear()
            with pytest.raises(IntegrityError, match="row block 2"):
                rows.gather_numpy_rows_into(_NAME, indices, destination)
            assert _ranges(server) == [
                (path, version, payload, payload + _BLOCK - 1),
                (path, version, payload + 2 * _BLOCK, payload + 3 * _BLOCK - 1),
            ]
            np.testing.assert_array_equal(destination[[1, 3]], expected[[1, 3]])
            np.testing.assert_array_equal(destination[[0, 2]], -71)
        finally:
            with server.lock:
                selected.versions[version] = (etag, original)

        assert (
            rows.gather_numpy_rows_into(_NAME, indices, destination)
            is destination
        )
        np.testing.assert_array_equal(destination, expected)
        output = tmp_path / "gathered.npy"
        assert rows.export_numpy_rows(output, _NAME, indices) == output
        mapped = np.load(output, mmap_mode="r", allow_pickle=False)
        np.testing.assert_array_equal(mapped, expected)
        assert not mapped.flags.writeable
        del mapped
        prior = output.read_bytes()
        with server.lock:
            selected.versions[version] = (etag, altered)
        try:
            with pytest.raises(IntegrityError, match="row block 2"):
                rows.export_numpy_rows(output, _NAME, indices)
            assert output.read_bytes() == prior
            assert not list(tmp_path.glob(".torcharchive-*"))
        finally:
            with server.lock:
                selected.versions[version] = (etag, original)
        empty = np.empty((0, 4), dtype=np.float32)
        server.events.clear()
        assert rows.gather_numpy_rows_into(_NAME, [], empty) is empty
        with pytest.raises(ValueError, match="row index"):
            rows.gather_numpy_rows_into(
                _NAME, [len(values)] * len(indices), destination
            )
        assert not _ranges(server)


def test_http_row_catalog_accepts_verified_local_header_fingerprints(
    publication, tmp_path, storage_server, capsys
):
    from torcharchive import fingerprint_safetensors_index

    server, _, _, _, reference, _, wire = publication
    raw_index = server.object(INDEX_PATH).data
    member = json.loads(raw_index)["weight_map"][_NAME]
    local_index = tmp_path / INDEX_NAME
    local_index.write_bytes(raw_index)
    local_member = tmp_path / member
    local_member.parent.mkdir(parents=True, exist_ok=True)
    local_member.write_bytes(wire)
    fingerprints = fingerprint_safetensors_index(local_index, names=[_NAME])
    storage_server.objects[INDEX_NAME] = _Object(
        raw_index, '"index-v1"', "index-v1"
    )
    storage_server.objects[member] = _Object(wire, '"member-v1"', "member-v1")
    catalog = tmp_path / "direct-http.rows"
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, **fingerprints
    ) as remote:
        anchor = build_safetensors_row_catalog(
            remote, catalog, names=[_NAME], block_bytes=_BLOCK
        )
        assert anchor == _sha(catalog.read_bytes())
        rows = SafetensorsRowReader(remote, catalog, expected_sha256=anchor)
        assert rows.read_rows(_NAME, 350, 357).equal(reference[350:357])

    without_header = {
        key: value
        for key, value in fingerprints.items()
        if key != "shard_header_sha256"
    }
    before = catalog.read_bytes()
    with RemoteSafetensorsIndexReader(
        storage_server.index, http=True, **without_header
    ) as remote:
        storage_server.requests.clear()
        with pytest.raises(IntegrityError, match="trusted shard-header"):
            build_safetensors_row_catalog(
                remote, catalog, names=[_NAME], block_bytes=_BLOCK
            )
        header_bytes = 8 + struct.unpack_from("<Q", wire)[0]
        assert all(
            span is None or span[1] < header_bytes
            for _, _, span, *_ in storage_server.requests
        )
        assert catalog.read_bytes() == before

    report = tmp_path / "local-fingerprints.json"
    report.write_text(json.dumps(fingerprints))
    cli_catalog = tmp_path / "cli-http.rows"
    commands = [
        "build-safetensors-row-catalog",
        storage_server.index,
        str(cli_catalog),
        _NAME,
        "--http",
        "--block-bytes",
        str(_BLOCK),
    ]
    storage_server.requests.clear()
    with pytest.raises(SystemExit, match="1"):
        main(commands)
    assert "--fingerprint-file" in capsys.readouterr().err
    assert not cli_catalog.exists() and not storage_server.requests
    main([*commands, "--fingerprint-file", str(report)])
    assert capsys.readouterr().out.strip() == anchor
    assert cli_catalog.read_bytes() == before

    destination = tmp_path / "rows.npy"
    read = [
        "read-safetensors-rows",
        storage_server.index,
        str(cli_catalog),
        str(destination),
        _NAME,
        "350",
        "357",
        "--http",
        "--numpy",
        "--catalog-sha256",
        anchor,
    ]
    storage_server.requests.clear()
    with pytest.raises(SystemExit, match="1"):
        main([*read, "--compression", "zlib"])
    assert (
        "does not accept archive encryption or compression"
        in capsys.readouterr().err
    )
    assert not destination.exists() and not storage_server.requests
    main(read)
    mapped = np.load(destination, mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(mapped, reference[350:357].numpy())

    gathered = tmp_path / "sparse-http.npy"
    main(
        [
            "gather-safetensors-rows",
            storage_server.index,
            str(cli_catalog),
            str(gathered),
            _NAME,
            "355",
            "8",
            "355",
            "--http",
            "--catalog-sha256",
            anchor,
        ]
    )
    np.testing.assert_array_equal(
        np.load(gathered, allow_pickle=False), reference[[355, 8, 355]].numpy()
    )


def test_local_safetensors_catalog_matches_remote_and_rejects_payload_tampering(
    publication, tmp_path, monkeypatch, capsys
):
    from torcharchive import (
        build_local_safetensors_row_catalog,
        fingerprint_safetensors_index,
        safetensors_rows,
    )

    server, client, receipt, _, expected, _, wire = publication
    source_root = tmp_path / "local-checkpoint"
    source_root.mkdir()
    local_index = source_root / INDEX_NAME
    original_index = server.object(INDEX_PATH).data
    local_index.write_bytes(original_index)
    local_member = source_root / json.loads(original_index)["weight_map"][_NAME]
    local_member.parent.mkdir(parents=True, exist_ok=True)
    local_member.write_bytes(wire)
    pins = fingerprint_safetensors_index(local_index, names=[_NAME])

    remote_catalog, anchor = _build(tmp_path, receipt, client)
    local_catalog = tmp_path / "offline.rows"
    for trust in ({}, pins):
        assert (
            build_local_safetensors_row_catalog(
                local_index,
                local_catalog,
                names=[_NAME],
                block_bytes=_BLOCK,
                **trust,
            )
            == anchor
        )
        assert local_catalog.read_bytes() == remote_catalog.read_bytes()
    with receipt.open_reader(s3_client=client) as reader:
        rows = SafetensorsRowReader(
            reader, local_catalog, expected_sha256=anchor
        )
        assert rows.read_rows(_NAME, 8, 31).equal(expected[8:31])

    cli_catalog, report = tmp_path / "local-cli.rows", tmp_path / "pins.json"
    report.write_text(json.dumps(pins))
    server.events.clear()
    main(
        [
            "build-safetensors-row-catalog",
            str(local_index),
            str(cli_catalog),
            _NAME,
            "--local",
            "--fingerprint-file",
            str(report),
            "--block-bytes",
            str(_BLOCK),
        ]
    )
    assert capsys.readouterr().out.strip() == anchor
    assert cli_catalog.read_bytes() == local_catalog.read_bytes()
    assert not server.events
    gathered = tmp_path / "sparse-local.npy"
    main(
        [
            "gather-safetensors-rows",
            str(local_index),
            str(cli_catalog),
            str(gathered),
            _NAME,
            "21",
            "9",
            "21",
            "--local",
            "--catalog-sha256",
            anchor,
        ]
    )
    np.testing.assert_array_equal(
        np.load(gathered, mmap_mode="r", allow_pickle=False),
        expected[[21, 9, 21]].numpy(),
    )
    assert not server.events

    with pytest.raises(ValueError, match="separate files"):
        build_local_safetensors_row_catalog(
            local_index, local_member, names=[_NAME], **pins
        )
    assert local_member.read_bytes() == wire
    removed = wire[:-1] + bytes((wire[-1] ^ 1,))
    local_member.write_bytes(removed)
    with pytest.raises(IntegrityError, match="SHA-256 verification"):
        build_local_safetensors_row_catalog(
            local_index,
            local_catalog,
            names=[_NAME],
            block_bytes=_BLOCK,
            **pins,
        )
    assert local_catalog.read_bytes() == remote_catalog.read_bytes()
    assert not list(tmp_path.glob(".torcharchive-*"))

    local_member.write_bytes(wire)
    replacement = tmp_path / "new-inode.safetensors"
    replacement.write_bytes(wire)
    check_snapshots = safetensors_rows._check_selected_snapshots

    def replace_before_publish(*args, **kwargs):
        replacement.replace(local_member)
        return check_snapshots(*args, **kwargs)

    monkeypatch.setattr(
        safetensors_rows, "_check_selected_snapshots", replace_before_publish
    )
    with pytest.raises(IntegrityError, match="changed"):
        build_local_safetensors_row_catalog(
            local_index,
            local_catalog,
            names=[_NAME],
            block_bytes=_BLOCK,
            **pins,
        )
    assert local_catalog.read_bytes() == remote_catalog.read_bytes()
    assert not list(tmp_path.glob(".torcharchive-*"))
