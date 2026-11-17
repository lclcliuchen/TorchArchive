import os

import pytest
import torch

from torcharchive import ArchiveError, ArchiveReader, IntegrityError
from torcharchive._ranges import MAX_RANGE_BYTES
from torcharchive.cli import main
from torcharchive.legacy import LegacyArchiveReader, migrate_legacy_archive
from test_http import endpoint as _http_endpoint
from test_legacy import Tensor, binary_checkpoint
from test_s3_shards import _loopback

endpoint = _http_endpoint


def _legacy_fixture(tmp_path):
    path = tmp_path / "legacy.tensors"
    large = bytes(range(16)) * ((MAX_RANGE_BYTES + 16) // 16)
    values = {"small": b"small", "large": large, "tail": b"tail"}
    path.write_bytes(
        binary_checkpoint(
            [
                Tensor(name.encode(), b"|u1", (len(value),), value)
                for name, value in values.items()
            ]
        )
    )
    return path, values


def test_legacy_http_cli_streams_selected_payloads(tmp_path, endpoint):
    source, values = _legacy_fixture(tmp_path)
    endpoint.archive = source.read_bytes()
    destination = tmp_path / "native.tza"
    with LegacyArchiveReader(source) as reader:
        payloads = {name: reader.info(name) for name in reader}
    assert main(
        [
            "import-legacy",
            endpoint.url,
            str(destination),
            "tail",
            "small",
            "--http",
        ]
    ) in (None, 0)
    large = payloads["large"]
    assert all(
        end < large.offset or start >= large.offset + large.nbytes
        for start, end, *_ in endpoint.requests
    )
    assert all(
        match == endpoint.etag for _, _, match, *_ in endpoint.requests[1:]
    )
    with ArchiveReader(destination) as reader:
        assert list(reader) == ["tail", "small"]
        assert all(
            b"".join(reader.iter_bytes(name)) == values[name] for name in reader
        )


def test_http_migration_aborts_after_a_late_revision_change(tmp_path, endpoint):
    source, values = _legacy_fixture(tmp_path)
    endpoint.archive = source.read_bytes()
    destination = tmp_path / "native.tza"
    destination.write_bytes(b"incumbent")
    initial = set(tmp_path.iterdir())
    with LegacyArchiveReader(source) as reader:
        offset = reader.info("large").offset

    def replace_after_read(status, headers, payload):
        if (
            len(payload) == MAX_RANGE_BYTES
            and payload == values["large"][:MAX_RANGE_BYTES]
        ):
            endpoint.etag = '"changed-version"'
        return status, headers, payload

    endpoint.reply = replace_after_read
    with pytest.raises(IntegrityError, match="changed since it was opened"):
        migrate_legacy_archive(
            endpoint.url, destination, http=True, names="large"
        )
    assert destination.read_bytes() == b"incumbent"
    assert set(tmp_path.iterdir()) == initial
    assert [
        end - start + 1
        for start, end, *_ in endpoint.requests
        if start >= offset and start < offset + len(values["large"])
    ] == [MAX_RANGE_BYTES, 16]


def test_legacy_s3_migration_pins_version_before_reading_directory(tmp_path):
    source, values = _legacy_fixture(tmp_path)
    destination = tmp_path / "native.tza"
    object_path = "/synthetic-models/legacy.tensors"
    with _loopback() as (server, client):
        item = server.object(object_path)
        version, _ = item.store(source.read_bytes())

        def advance_current(path, operation, obj):
            if path == object_path and operation == "HEAD":
                obj.store(b"new current object")

        server.after = advance_current
        migrate_legacy_archive(
            "s3://" + object_path[1:],
            destination,
            names="tail",
            s3=True,
            s3_client=client,
        )
        assert server.events[0][1] == "HEAD"
        assert all(
            event[1:3] == ("GET", version) for event in server.events[1:]
        )
    with ArchiveReader(destination) as reader:
        assert list(reader) == ["tail"]
        assert reader["tail"].equal(
            torch.tensor(list(values["tail"]), dtype=torch.uint8)
        )


def test_legacy_close_failure_preserves_incumbent(tmp_path, monkeypatch):
    source, _ = _legacy_fixture(tmp_path)
    destination = tmp_path / "native.tza"
    destination.write_bytes(b"previous")
    close = LegacyArchiveReader.close

    def broken_close(reader):
        close(reader)
        raise OSError("source close error")

    monkeypatch.setattr(LegacyArchiveReader, "close", broken_close)
    with pytest.raises(OSError, match="source close error"):
        migrate_legacy_archive(source, destination, names="small")
    assert destination.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {source, destination}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO")
def test_legacy_refuses_fifo_without_waiting_for_a_writer(tmp_path):
    path = tmp_path / "block.tensors"
    os.mkfifo(path)
    with pytest.raises(ArchiveError, match="regular local files"):
        LegacyArchiveReader(path)


def test_lazy_headers_skip_unselected_remote_record_headers(tmp_path, endpoint):
    source, values = _legacy_fixture(tmp_path)
    endpoint.archive = source.read_bytes()
    first, second = tmp_path / "eager.tza", tmp_path / "lazy.tza"
    migrate_legacy_archive(endpoint.url, first, names="tail", http=True)
    eager = list(endpoint.requests)
    endpoint.requests.clear()
    assert main(
        [
            "import-legacy",
            endpoint.url,
            str(second),
            "tail",
            "--http",
            "--lazy-headers",
        ]
    ) in (None, 0)
    assert first.read_bytes() == second.read_bytes()
    assert len(eager) - len(endpoint.requests) == len(values) - 1
    with ArchiveReader(second) as reader:
        assert b"".join(reader.iter_bytes("tail")) == values["tail"]


def test_lazy_header_corruption_only_fails_when_selected(tmp_path, endpoint):
    from torcharchive.legacy import _FILE_PREFIX

    source, values = _legacy_fixture(tmp_path)
    contents = bytearray(source.read_bytes())
    index_bytes = _FILE_PREFIX.unpack_from(contents)[-1]
    contents[_FILE_PREFIX.size + index_bytes] = 0
    endpoint.archive = bytes(contents)
    destination = tmp_path / "native.tza"
    with pytest.raises(ArchiveError, match="header disagrees"):
        migrate_legacy_archive(
            endpoint.url, destination, http=True, names="tail"
        )
    migrate_legacy_archive(
        endpoint.url, destination, http=True, names="tail", lazy_headers=True
    )
    previous = destination.read_bytes()
    with pytest.raises(ArchiveError, match="header disagrees"):
        migrate_legacy_archive(
            endpoint.url,
            destination,
            http=True,
            names=["tail", "small"],
            lazy_headers=True,
        )
    assert destination.read_bytes() == previous
    with ArchiveReader(destination) as reader:
        assert b"".join(reader.iter_bytes("tail")) == values["tail"]


def test_lazy_header_cache_reuses_recent_records_and_bounds_memory(
    tmp_path, endpoint
):
    from torcharchive.legacy import _MAX_CACHED_HEADERS

    names = [f"p{i}" for i in range(_MAX_CACHED_HEADERS + 3)]
    endpoint.archive = binary_checkpoint(
        [Tensor(name.encode(), b"|u1", (1,), b"x") for name in names]
    )
    with LegacyArchiveReader(
        endpoint.url, http=True, lazy_headers=True
    ) as reader:
        assert list(reader) == names
        assert not reader._records
        for name in names:
            reader.info(name)
        assert len(reader._records) == _MAX_CACHED_HEADERS
        endpoint.requests.clear()
        assert reader.info(names[-1]).nbytes == 1
        assert not endpoint.requests
        assert reader.info(names[0]).nbytes == 1
        assert len(endpoint.requests) == 1
        assert len(reader._records) == _MAX_CACHED_HEADERS


def test_lazy_headers_require_plaintext(tmp_path):
    with pytest.raises(ValueError, match="plaintext"):
        LegacyArchiveReader(
            tmp_path / "encrypted.tensors",
            encryption_key=b"x" * 32,
            lazy_headers=True,
        )
