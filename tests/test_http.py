import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    load_state_dict,
    save_state_dict,
)
from torcharchive._http import MAX_RANGE_BYTES
from torcharchive.cli import main
from torcharchive.format import FOOTER, HEADER


class RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        bounds = re.fullmatch(
            r"bytes=([0-9]+)-([0-9]+)", self.headers.get("Range", "")
        )
        if bounds is None:
            self.send_error(400)
            return
        start, end = map(int, bounds.groups())
        match = self.headers.get("If-Match")
        self.server.requests.append(
            (start, end, match, self.path, self.headers.get("Accept-Encoding"))
        )

        if self.server.check_match and match not in (None, self.server.etag):
            self.send_response(412)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        payload = self.server.archive[start : end + 1]
        headers = [
            (
                "Content-Range",
                f"bytes {start}-{end}/{len(self.server.archive)}",
            ),
            ("Content-Length", str(len(payload))),
            ("ETag", self.server.etag),
        ]
        status, headers, payload = self.server.reply(206, headers, payload)
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
            if name == "Connection" and value == "close":
                self.close_connection = True
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def endpoint(tmp_path):
    source = tmp_path / "source.tza"
    save_state_dict({"weight": torch.arange(4)}, source)
    with ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler) as server:
        server.archive = source.read_bytes()
        server.etag = '"archive-v1"'
        server.requests = []
        server.reply = lambda status, headers, payload: (
            status,
            headers,
            payload,
        )
        server.check_match = True
        server.url = (
            f"http://127.0.0.1:{server.server_port}/archive.tza?channel=cpu"
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("workers", [1, 2])
def test_archive_retries_pinned_http_payload_and_leaves_integrity_errors_terminal(
    tmp_path, endpoint, workers
):
    source = tmp_path / "values.tza"
    values = {"first": torch.arange(32), "second": torch.arange(16)}
    save_state_dict(values, source)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(
        endpoint.url, http=True, prefetch_workers=workers, max_range_retries=1
    ) as reader:
        first, second = reader.info("first"), reader.info("second")
        stop = second.offset + second.nbytes - 1
        endpoint.requests.clear()
        shortened = []

        def interrupt_once(status, headers, payload):
            extent = dict(headers)["Content-Range"]
            if (
                extent.startswith(f"bytes {first.offset}-{stop}/")
                and not shortened
            ):
                shortened.append(len(payload) - 3)
                return status, [*headers, ("Connection", "close")], payload[:-3]
            return status, headers, payload

        endpoint.reply = interrupt_once
        actual = reader.load_state_dict()
        assert all(actual[name].equal(value) for name, value in values.items())
        length = first.nbytes + second.nbytes
        assert shortened == [length - 3]
        assert [request[:3] for request in endpoint.requests] == [
            (first.offset, stop, endpoint.etag)
        ] * 2

        damaged = bytearray(endpoint.archive)
        damaged[stop] ^= 1
        endpoint.archive = damaged
        endpoint.requests.clear()
        with pytest.raises(IntegrityError, match="second.*SHA-256"):
            reader.load_state_dict()
        assert len(endpoint.requests) == 1
        pinned = endpoint.etag
        endpoint.etag = '"later version"'
        endpoint.requests.clear()
        with pytest.raises(IntegrityError, match="changed"):
            reader.load_state_dict()
        assert [request[2] for request in endpoint.requests] == [pinned]


def test_archive_retries_a_temporary_http_bootstrap_failure(endpoint):
    unavailable = []

    def first_probe_unavailable(status, headers, payload):
        if not unavailable:
            unavailable.append(True)
            return 503, [("Content-Length", "0"), ("Connection", "close")], b""
        return status, headers, payload

    endpoint.reply = first_probe_unavailable
    restored = load_state_dict(endpoint.url, http=True, max_range_retries=1)
    assert restored["weight"].equal(torch.arange(4))
    assert [item[:3] for item in endpoint.requests[:2]] == [(0, 0, None)] * 2
    assert all(item[2] == endpoint.etag for item in endpoint.requests[2:])


def test_archive_validates_range_retry_option_before_opening_any_file(tmp_path):
    missing = tmp_path / "absent.tza"
    for invalid in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            ArchiveReader(missing, max_range_retries=invalid)
    with pytest.raises(ValueError, match="require an HTTP or S3 archive"):
        ArchiveReader(missing, max_range_retries=1)


@pytest.mark.parametrize("operation", ["export-numpy", "repack"])
def test_transfer_cli_retries_only_the_interrupted_payload_range(
    tmp_path, endpoint, capsys, operation
):
    import numpy as np

    source = tmp_path / "model.tza"
    target = tmp_path / (
        "weight.npy" if operation == "export-numpy" else "weight.tza"
    )
    expected = torch.arange(MAX_RANGE_BYTES + 29, dtype=torch.uint8)
    save_state_dict({"weight": expected}, source)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(source) as reader:
        start = reader.info("weight").offset + MAX_RANGE_BYTES
    command = [operation, endpoint.url, str(target), "weight", "--http"]
    target.write_bytes(b"existing output")

    for budget in (0, 1):
        interrupted = []

        def interrupt(status, headers, payload):
            if (
                dict(headers)["Content-Range"].startswith(f"bytes {start}-")
                and not interrupted
            ):
                interrupted.append(len(payload))
                return status, [*headers, ("Connection", "close")], payload[:-1]
            return status, headers, payload

        endpoint.reply = interrupt
        endpoint.requests.clear()
        if not budget:
            with pytest.raises(SystemExit, match="1"):
                main(command)
            assert "range body" in capsys.readouterr().err
            assert target.read_bytes() == b"existing output"
        else:
            main([*command, "--max-range-retries", str(budget)])
            if operation == "export-numpy":
                actual = np.load(target, mmap_mode="r", allow_pickle=False)
                np.testing.assert_array_equal(actual, expected.numpy())
            else:
                with ArchiveReader(target) as reader:
                    assert reader["weight"].equal(expected)
        assert interrupted == [29]
        selected = [item[:3] for item in endpoint.requests if item[0] == start]
        assert selected == [(start, start + 28, endpoint.etag)] * (budget + 1)


def test_http_open_reads_metadata_and_named_payloads_with_bounded_ranges(
    tmp_path, endpoint
):
    source = tmp_path / "large.tza"
    weight = torch.arange(4)
    save_state_dict(
        {
            "weight": weight,
            "large": torch.zeros(2 * MAX_RANGE_BYTES + 7, dtype=torch.uint8),
        },
        source,
    )
    endpoint.archive = source.read_bytes()
    footer_start = len(endpoint.archive) - FOOTER.size
    _, index_start, index_length, _ = FOOTER.unpack_from(
        endpoint.archive, footer_start
    )

    with ArchiveReader(endpoint.url, http=True) as remote:
        assert list(remote) == ["weight", "large"]
        assert remote.index_summary()["largest"][0]["name"] == "large"
        assert [(start, end) for start, end, *_ in endpoint.requests] == [
            (0, 0),
            (0, HEADER.size - 1),
            (footer_start, len(endpoint.archive) - 1),
            (index_start, index_start + index_length - 1),
        ]
        torch.testing.assert_close(remote["weight"], weight)
        assert endpoint.requests[-1][:2] == (HEADER.size, HEADER.size + 31)
        assert len(endpoint.requests) == 5
        remote.verify("large")

    assert endpoint.requests[0][2] is None
    assert all(
        match == endpoint.etag for _, _, match, _, _ in endpoint.requests[1:]
    )
    assert all(
        end - start + 1 <= MAX_RANGE_BYTES
        and path == "/archive.tza?channel=cpu"
        and encoding == "identity"
        for start, end, _, path, encoding in endpoint.requests
    )
    assert [end - start + 1 for start, end, *_ in endpoint.requests[5:]] == [
        MAX_RANGE_BYTES,
        MAX_RANGE_BYTES,
        7,
    ]


def test_large_index_is_read_in_bounded_ranges(tmp_path, endpoint):
    source = tmp_path / "large-index.tza"
    metadata = {"": {"document": "a" * (MAX_RANGE_BYTES + 7)}}
    state = torch.nn.Linear(1, 1, bias=False).state_dict()
    state._metadata = metadata
    save_state_dict(state, source)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as remote:
        assert remote.state_metadata == metadata
    assert len(endpoint.requests) == 5
    assert (
        endpoint.requests[3][1] - endpoint.requests[3][0] + 1 == MAX_RANGE_BYTES
    )
    assert endpoint.requests[4][0] == endpoint.requests[3][1] + 1


def test_http_hydrates_a_meta_module_with_one_small_payload_range(
    tmp_path, endpoint
):
    path = tmp_path / "model.tza"
    source = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    save_state_dict(source.state_dict(), path)
    endpoint.archive = path.read_bytes()
    with torch.device("meta"):
        destination = torch.nn.Sequential(
            torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)
        )

    with ArchiveReader(endpoint.url, http=True) as remote:
        before = len(endpoint.requests)
        remote.hydrate_module(destination)
    assert len(endpoint.requests) == before + 1
    inputs = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    torch.testing.assert_close(
        destination(inputs), source(inputs), rtol=0, atol=0
    )


def test_parallel_module_decoders_pin_independent_http_cursors(
    tmp_path, endpoint
):
    path = tmp_path / "model.tza"
    source = torch.nn.Linear(97, 23)
    save_state_dict(source.state_dict(), path)
    endpoint.archive = path.read_bytes()
    barrier = threading.Barrier(2, timeout=3)

    def overlap(status, headers, payload):
        barrier.wait()
        return status, headers, payload

    with ArchiveReader(endpoint.url, http=True, timeout=5) as remote:
        payload_start = len(endpoint.requests)
        endpoint.reply = overlap
        target = torch.nn.Linear(97, 23, device="meta")
        remote.hydrate_module(target, decode_workers=2)
        requests = endpoint.requests[payload_start:]
        assert len(requests) == 2
        assert all(match == endpoint.etag for _, _, match, _, _ in requests)
        for name, value in source.state_dict().items():
            assert torch.equal(target.state_dict()[name], value)

        endpoint.etag = '"different-revision"'
        failed = torch.nn.Linear(97, 23, device="meta")
        original = failed.weight, failed.bias
        with pytest.raises(IntegrityError, match="changed"):
            remote.hydrate_module(failed, decode_workers=2)
        assert failed.weight is original[0] and failed.bias is original[1]


def test_delayed_http_prefetch_overlaps_pinned_ranges_without_extra_requests(
    tmp_path, endpoint
):
    path = tmp_path / "large-archive.tza"
    value = torch.zeros(5 * MAX_RANGE_BYTES + 7, dtype=torch.uint8)
    save_state_dict({"large": value}, path)
    endpoint.archive = path.read_bytes()
    lock = threading.Lock()
    active = peak = 0

    def delayed(status, headers, payload):
        nonlocal active, peak
        content_range = dict(headers)["Content-Range"]
        start = int(content_range.removeprefix("bytes ").split("-", 1)[0])
        if HEADER.size <= start < HEADER.size + value.numel():
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.025)
            with lock:
                active -= 1
        return status, headers, payload

    endpoint.reply = delayed
    results = {}
    for workers in (1, 3):
        with ArchiveReader(
            endpoint.url, http=True, prefetch_workers=workers
        ) as reader:
            peak = 0
            endpoint.requests.clear()
            loaded = reader.load_state_dict(["large"])
            requests = list(endpoint.requests)
        torch.testing.assert_close(loaded["large"], value)
        assert all(match == endpoint.etag for _, _, match, _, _ in requests)
        results[workers] = peak, sorted(
            (start, end) for start, end, *_ in requests
        )
    assert results[1][0] == 1
    assert 2 <= results[3][0] <= 3
    assert results[1][1] == results[3][1]
    assert len(results[3][1]) == 6


def test_prefetch_preserves_http_snapshot_after_failed_requests(
    tmp_path, endpoint
):
    path = tmp_path / "large-archive.tza"
    value = torch.zeros(2 * MAX_RANGE_BYTES + 7, dtype=torch.uint8)
    save_state_dict({"large": value}, path)
    endpoint.archive = path.read_bytes()
    with ArchiveReader(endpoint.url, http=True, prefetch_workers=2) as reader:
        original_etag = endpoint.etag
        endpoint.requests.clear()
        endpoint.etag = '"replacement"'
        with pytest.raises(IntegrityError, match="changed since"):
            reader.load_state_dict()
        assert endpoint.requests and all(
            tag == original_etag for _, _, tag, _, _ in endpoint.requests
        )
        endpoint.etag = original_etag
        torch.testing.assert_close(reader.load_state_dict()["large"], value)


def test_encrypted_http_prefetch_uses_original_framing_and_object_tag(
    tmp_path, endpoint
):
    pytest.importorskip("torcharchive._aead")
    key = bytes(range(32))
    path = tmp_path / "encrypted-prefetch.tze"
    value = torch.zeros(2 * MAX_RANGE_BYTES + 31, dtype=torch.uint8)
    save_state_dict({"large": value}, path, encryption_key=key)
    endpoint.archive = path.read_bytes()
    with ArchiveReader(
        endpoint.url, http=True, encryption_key=key, prefetch_workers=3
    ) as reader:
        endpoint.requests.clear()
        torch.testing.assert_close(reader.load_state_dict()["large"], value)
        assert all(
            match == endpoint.etag for _, _, match, _, _ in endpoint.requests
        )
        endpoint.etag = '"other-object"'
        with pytest.raises(IntegrityError, match="changed since"):
            reader.verify()


def test_encrypted_http_keeps_middle_blocks_out_of_a_selective_read(
    tmp_path, endpoint
):
    frame = pytest.importorskip("torcharchive._aead")
    path = tmp_path / "encrypted.tze"
    key = bytes(range(32))
    state = {
        "first": torch.arange(4),
        "middle": torch.zeros(frame.BLOCK_BYTES * 4, dtype=torch.uint8),
        "last": torch.arange(7),
    }
    save_state_dict(state, path, encryption_key=key)
    endpoint.archive = path.read_bytes()
    with ArchiveReader(endpoint.url, http=True, encryption_key=key) as reader:
        torch.testing.assert_close(reader["last"], state["last"])
        requests = endpoint.requests
        middle_offset = frame.HEADER.size + 2 * (
            frame.BLOCK_BYTES + frame.TAG_BYTES
        )
        assert not any(
            start <= middle_offset <= end for start, end, *_ in requests
        )
        reader.verify("middle")
        assert any(start <= middle_offset <= end for start, end, *_ in requests)
    assert all(
        end - start + 1 <= MAX_RANGE_BYTES for start, end, *_ in requests
    )
    assert all(match == endpoint.etag for _, _, match, _, _ in requests[1:])


def test_http_requires_opt_in_and_supports_cli_read_operations(
    tmp_path, endpoint, capsys
):
    with pytest.raises(FileNotFoundError):
        ArchiveReader(endpoint.url)
    assert not endpoint.requests

    main(["list", endpoint.url, "--http", "--json"])
    assert json.loads(capsys.readouterr().out)[0]["name"] == "weight"
    main(["verify", endpoint.url, "weight", "--http", "--timeout", "2"])
    assert "Verified 1 tensor" in capsys.readouterr().out

    checkpoint = tmp_path / "http.pt"
    main(["unpack", endpoint.url, str(checkpoint), "--http"])
    torch.testing.assert_close(
        torch.load(checkpoint, weights_only=True)["weight"], torch.arange(4)
    )

    repacked = tmp_path / "http.tza"
    main(
        [
            "repack",
            endpoint.url,
            str(repacked),
            "weight",
            "--http",
            "--compression",
            "zlib",
        ]
    )
    with ArchiveReader(repacked) as reader:
        assert reader.info("weight").codec == "zlib"
    torch.testing.assert_close(
        load_state_dict(endpoint.url, http=True)["weight"], torch.arange(4)
    )


@pytest.mark.parametrize("check_match", [True, False])
def test_http_pins_snapshot_and_recovers_only_if_it_is_available(
    endpoint, check_match
):
    endpoint.check_match = check_match
    original_etag = endpoint.etag
    with ArchiveReader(endpoint.url, http=True) as remote:
        endpoint.etag = '"archive-v2"'
        with pytest.raises(IntegrityError, match="changed since"):
            remote.read("weight")
        assert endpoint.requests[-1][2] == original_etag
        endpoint.etag = original_etag
        torch.testing.assert_close(remote.read("weight"), torch.arange(4))


def test_http_checks_snapshot_length_even_with_same_etag(endpoint):
    with ArchiveReader(endpoint.url, http=True) as remote:
        endpoint.archive += b"x"
        with pytest.raises(IntegrityError, match="changed since"):
            remote.read("weight")


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("ignored", "status 200"),
        ("redirect", "status 302"),
        ("weak", "strong ETag"),
        ("missing_etag", "strong ETag"),
        ("duplicate_etag", "duplicate ETag"),
        ("bounds", "Content-Range does not match"),
        ("unknown_total", "complete Content-Range"),
        ("invalid_length", "Content-Length does not match"),
        ("encoding", "identity content encoding"),
        ("short_body", "body length"),
        ("ambiguous_framing", "unsupported transfer framing"),
    ],
)
def test_http_rejects_invalid_responses_without_falling_back(
    endpoint, mode, message
):
    def reply(status, headers, payload):
        edited = dict(headers)
        edited["Connection"] = "close"
        if mode == "ignored":
            status = 200
            edited["Content-Length"] = str(1 << 40)
        elif mode == "redirect":
            status = 302
            edited["Location"] = endpoint.url
        elif mode == "weak":
            edited["ETag"] = 'W/"archive-v1"'
        elif mode == "missing_etag":
            del edited["ETag"]
        elif mode == "duplicate_etag":
            return status, [*edited.items(), ("ETag", '"other"')], payload
        elif mode == "bounds":
            edited["Content-Range"] = "bytes 1-1/100"
        elif mode == "unknown_total":
            edited["Content-Range"] = "bytes 0-0/*"
        elif mode == "invalid_length":
            edited["Content-Length"] = "2"
        elif mode == "encoding":
            edited["Content-Encoding"] = "gzip"
        elif mode == "short_body":
            payload = b""
        elif mode == "ambiguous_framing":
            edited["Transfer-Encoding"] = "chunked"
        return status, edited.items(), payload

    endpoint.reply = reply
    with pytest.raises(ArchiveError, match=message):
        ArchiveReader(endpoint.url, http=True)
    assert len(endpoint.requests) == 1


def test_http_reads_valid_chunked_ranges_and_rejects_an_excess_body(endpoint):
    def reply(status, headers, payload):
        edited = dict(headers)
        del edited["Content-Length"]
        edited["Transfer-Encoding"] = "chunked"
        if excess:
            payload += b"x"
        size = f"{len(payload):x}\r\n".encode("ascii")
        return status, edited.items(), size + payload + b"\r\n0\r\n\r\n"

    endpoint.reply = reply
    excess = False
    with ArchiveReader(endpoint.url, http=True) as remote:
        torch.testing.assert_close(remote["weight"], torch.arange(4))
        excess = True
        with pytest.raises(ArchiveError, match="body length"):
            remote.read("weight")


def test_http_uses_the_same_index_and_payload_integrity_checks(endpoint):
    footer_start = len(endpoint.archive) - FOOTER.size
    _, index_start, _, _ = FOOTER.unpack_from(endpoint.archive, footer_start)
    original = bytearray(endpoint.archive)
    changed = original.copy()
    changed[index_start] ^= 1
    endpoint.archive = bytes(changed)
    with pytest.raises(IntegrityError, match="index SHA-256"):
        ArchiveReader(endpoint.url, http=True)

    original[HEADER.size] ^= 1
    endpoint.archive = bytes(original)
    with ArchiveReader(endpoint.url, http=True) as remote:
        with pytest.raises(IntegrityError, match="Tensor 'weight' SHA-256"):
            remote.verify()


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/test.tza",
        "http:///archive.tza",
        "https://user:pass@example.org/archive.tza",
        "http://example.org/archive.tza#fragment",
        "http://example.org/archive name.tza",
    ],
)
def test_http_rejects_incompatible_urls_without_connecting(url):
    with pytest.raises(ValueError, match=r"HTTP\(S\) archive URL"):
        ArchiveReader(url, http=True)


@pytest.mark.parametrize(
    "timeout", [True, 0, -1, float("inf"), float("nan"), 10**400]
)
def test_http_rejects_invalid_timeouts_without_connecting(endpoint, timeout):
    with pytest.raises(ValueError, match="positive finite number"):
        ArchiveReader(endpoint.url, http=True, timeout=timeout)
    assert not endpoint.requests


def test_verified_http_rows_transfer_only_covering_pages_and_pin_revision(
    tmp_path, endpoint
):
    from torcharchive.rows import TensorRowReader, build_row_index

    source, index = tmp_path / "rows.tza", tmp_path / "rows.tzr"
    tensor = torch.arange(1024 * 1024, dtype=torch.int32).reshape(1024, 1024)
    save_state_dict({"rows": tensor}, source)
    page_bytes = 64 << 10
    anchor = build_row_index(source, index, page_bytes=page_bytes)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        begin = len(endpoint.requests)
        torch.testing.assert_close(
            rows.read_rows("rows", 15, 18), tensor[15:18]
        )
        (request,) = endpoint.requests[begin:]
        offset = archive.info("rows").offset
        assert request[:3] == (
            offset,
            offset + 2 * page_bytes - 1,
            endpoint.etag,
        )

        begin = len(endpoint.requests)
        assert rows.read_rows("rows", 4, 4).shape == (0, 1024)
        assert len(endpoint.requests) == begin
        torch.testing.assert_close(archive.read("rows"), tensor)
        assert (
            sum(end - start + 1 for start, end, *_ in endpoint.requests[begin:])
            == tensor.nbytes
        )

        pinned = endpoint.etag
        endpoint.etag = '"new-version"'
        with pytest.raises(IntegrityError, match="changed since"):
            rows.read_rows("rows", 16, 17)
        endpoint.etag = pinned
        altered = bytearray(endpoint.archive)
        altered[offset + page_bytes + 15] ^= 1
        endpoint.archive = bytes(altered)
        with pytest.raises(IntegrityError, match="page 1 SHA-256"):
            rows.read_rows("rows", 16, 17)


def test_structured_checkpoint_skips_http_gap_and_pins_version(
    tmp_path, endpoint
):
    from torcharchive import TorchCheckpointReader, save_torch_checkpoint

    source = tmp_path / "training.tza"
    base = torch.arange(100, dtype=torch.float32)
    tail = torch.arange(20, dtype=torch.int64)
    save_torch_checkpoint(
        {
            "model": base,
            "optimizer": torch.zeros(2 << 20, dtype=torch.uint8),
            "tail": tail,
        },
        source,
    )
    endpoint.archive = source.read_bytes()
    with ArchiveReader(source) as archive:
        two = [archive.info(name) for name in ("storage/0", "storage/2")]
    with TorchCheckpointReader(
        endpoint.url, http=True, prefetch_workers=2
    ) as checkpoint:
        del endpoint.requests[:]
        result_tail, model = checkpoint.read_many([("tail",), ("model",)])
        torch.testing.assert_close(model, base, rtol=0, atol=0)
        torch.testing.assert_close(result_tail, tail, rtol=0, atol=0)
        assert sorted(
            (start, end) for start, end, *_ in endpoint.requests
        ) == sorted(
            (info.offset, info.offset + info.stored_nbytes - 1) for info in two
        )
        assert all(
            match == endpoint.etag for _, _, match, *_ in endpoint.requests
        )
        endpoint.etag = '"new-structured-checkpoint"'
        with pytest.raises(IntegrityError, match="changed since"):
            checkpoint.read(["model"])


def test_structured_checkpoint_http_metadata_budget_and_truncated_storage(
    tmp_path, endpoint
):
    from torcharchive import (
        TorchCheckpointReader,
        export_torch_checkpoint,
        save_torch_checkpoint,
    )

    source, output = tmp_path / "training.tza", tmp_path / "previous.pt"
    save_torch_checkpoint(
        {"model": torch.zeros(1024), "optimizer": torch.ones(200)}, source
    )
    endpoint.archive = source.read_bytes()
    _, index_start, length, _ = FOOTER.unpack(endpoint.archive[-FOOTER.size :])
    with pytest.raises(
        ArchiveError, match="Archive index exceeds the configured"
    ):
        TorchCheckpointReader(
            endpoint.url, http=True, max_index_bytes=length - 1
        )
    assert all(
        not index_start <= start < index_start + length
        for start, *_ in endpoint.requests
    )

    def truncate(status, headers, payload):
        if len(payload) == 4096:
            headers.append(("Connection", "close"))
            payload = payload[:-1]
        return status, headers, payload

    endpoint.reply = truncate
    output.write_bytes(b"unchanged prior export")
    with pytest.raises(ArchiveError, match="body length|IncompleteRead"):
        export_torch_checkpoint(
            endpoint.url, output, http=True, paths=[("model",)]
        )
    assert output.read_bytes() == b"unchanged prior export"


def test_batch_preallocated_http_read_coalesces_ranges_and_verifies_all_outputs(
    tmp_path, endpoint
):
    path = tmp_path / "batch.tza"
    first = torch.arange(0, 1500, dtype=torch.int16)
    middle = torch.arange(0, 1700, dtype=torch.int16)
    last = torch.arange(0, 2000, dtype=torch.int16)
    skipped = torch.full((MAX_RANGE_BYTES + 1,), 7, dtype=torch.uint8)
    values = {"first": first, "middle": middle, "last": last}
    save_state_dict({**values, "skipped": skipped}, path)
    endpoint.archive = path.read_bytes()
    output = {name: torch.zeros_like(values[name]) for name in reversed(values)}
    with ArchiveReader(endpoint.url, http=True, max_tensor_bytes=1) as reader:
        before = len(endpoint.requests)
        for name, target in output.items():
            reader.read_into(name, target)
        sequential = endpoint.requests[before:]
        for target in output.values():
            target.fill_(-1)
        before = len(endpoint.requests)
        reader.read_into_many(output)
        batched = endpoint.requests[before:]
        assert len(sequential) == 3 and len(batched) == 1
        assert {match for _, _, match, *_ in batched} == {endpoint.etag}
        assert batched[0][:2] == (
            reader.info("first").offset,
            reader.info("skipped").offset - 1,
        )
        assert sum(stop - start + 1 for start, stop, *_ in sequential) == (
            batched[0][1] - batched[0][0] + 1
        )
        assert all(
            torch.equal(output[name], value) for name, value in values.items()
        )

        endpoint.etag = '"batch-v2"'
        with pytest.raises(IntegrityError, match="changed"):
            reader.read_into_many(output)
        assert all(
            torch.equal(output[name], value) for name, value in values.items()
        )


def test_replayed_http_batch_rolls_back_after_late_second_pass_corruption(
    tmp_path, endpoint, monkeypatch
):
    from torcharchive import _tensor_out

    path = tmp_path / "replay.tza"
    values = {
        "first": torch.arange(203, dtype=torch.int16),
        "second": torch.arange(405, dtype=torch.int16),
    }
    save_state_dict(values, path)
    endpoint.archive = path.read_bytes()
    outputs = {
        name: torch.full_like(value, -1) for name, value in values.items()
    }
    copy = _tensor_out._copy_cpu_blocks
    with ArchiveReader(endpoint.url, http=True) as reader:
        endpoint.requests.clear()
        body_start = reader.info("first").offset

        def damage_replay(status, headers, payload):
            if len(endpoint.requests) == 2:
                return status, headers, payload[:-1] + bytes((payload[-1] ^ 1,))
            return status, headers, payload

        def observe(target, chunks):
            if target is outputs["second"]:
                assert torch.equal(outputs["first"], values["first"])
            copy(target, chunks)

        endpoint.reply = damage_replay
        monkeypatch.setattr(_tensor_out, "_copy_cpu_blocks", observe)
        with pytest.raises(IntegrityError, match="second.*SHA-256"):
            reader.read_into_many(outputs, stage_payloads=False)
        assert len(endpoint.requests) == 2
        assert endpoint.requests[0] == endpoint.requests[1]
        assert endpoint.requests[0][0] == body_start
    assert all(torch.all(target == -1) for target in outputs.values())


def test_direct_http_batch_merges_ranges_and_checks_each_tensor_digest(
    tmp_path, endpoint
):
    path = tmp_path / "direct-batch.tza"
    values = {
        "first": torch.arange(530, dtype=torch.float32),
        "second": torch.arange(405, dtype=torch.float32),
    }
    save_state_dict(values, path)
    data = bytearray(path.read_bytes())
    with ArchiveReader(path) as archive:
        final = archive.info("second")
    data[final.offset + final.stored_nbytes - 1] ^= 1
    endpoint.archive = bytes(data)
    outputs = {
        name: torch.full_like(value, -1, dtype=torch.float16)
        for name, value in values.items()
    }
    with ArchiveReader(endpoint.url, http=True, max_tensor_bytes=1) as reader:
        endpoint.requests.clear()
        with pytest.raises(IntegrityError, match="second.*SHA-256"):
            reader.read_into_many(
                outputs,
                transactional=False,
                dtype_policy="floating",
                max_journal_bytes=0,
            )
        assert len(endpoint.requests) == 1
        assert endpoint.requests[0][2] == endpoint.etag
    assert outputs["first"].equal(values["first"].half())


def test_http_state_dict_byte_preflight_needs_no_payload_requests(
    tmp_path, endpoint
):
    path = tmp_path / "selection.tza"
    values = {
        "left": torch.arange(195, dtype=torch.float32),
        "right": torch.arange(210, dtype=torch.float32),
    }
    save_state_dict(values, path, compression="zlib")
    endpoint.archive = path.read_bytes()
    total = sum(value.nbytes for value in values.values())
    with ArchiveReader(endpoint.url, http=True) as reader:
        endpoint.requests.clear()
        with pytest.raises(ArchiveError, match=f"requires {total} bytes"):
            reader.load_state_dict(max_selection_bytes=total - 1)
        with pytest.raises(KeyError, match="unknown"):
            reader.load_state_dict(
                ("left", "unknown"), max_selection_bytes=total
            )
        assert endpoint.requests == []
        state = reader.load_state_dict(max_selection_bytes=total)
        assert len(endpoint.requests) == 1
    assert all(state[name].equal(value) for name, value in values.items())


def test_sparse_http_rows_verify_each_page_once_and_reject_late_corruption(
    tmp_path, endpoint
):
    from torcharchive.rows import TensorRowReader, build_row_index

    source, sidecar = tmp_path / "sparse.tza", tmp_path / "sparse.tzr"
    value = torch.arange(256 * 972, dtype=torch.int16).reshape(256, 972)
    chosen = (54, 1, 2, 54, 28, 1)
    row_bytes = value[0].nbytes
    page_bytes = 4096
    save_state_dict({"value": value}, source)
    fingerprint = build_row_index(source, sidecar, page_bytes=page_bytes)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(
        endpoint.url, http=True, max_tensor_bytes=len(chosen) * row_bytes
    ) as archive:
        reader = TensorRowReader(archive, sidecar, expected_sha256=fingerprint)
        endpoint.requests.clear()
        with pytest.raises(ValueError, match="row index"):
            reader.gather_rows("value", [1, 256])
        assert not endpoint.requests
        assert reader.gather_rows("value", chosen).equal(value[list(chosen)])
        pages = sorted(
            {
                page
                for index in chosen
                for page in range(
                    index * row_bytes // page_bytes,
                    ((index + 1) * row_bytes - 1) // page_bytes + 1,
                )
            }
        )
        offset = archive.info("value").offset
        assert [(start, stop + 1) for start, stop, *_ in endpoint.requests] == [
            (offset, offset + 2 * page_bytes),
            (offset + 13 * page_bytes, offset + 14 * page_bytes),
            (offset + 25 * page_bytes, offset + 27 * page_bytes),
        ]
        assert sum(
            stop - start + 1 for start, stop, *_ in endpoint.requests
        ) == (len(pages) * page_bytes)
        assert all(
            match == endpoint.etag for _, _, match, *_ in endpoint.requests
        )

        altered = bytearray(endpoint.archive)
        altered[offset + pages[-1] * page_bytes] ^= 1
        original = endpoint.archive
        endpoint.archive = bytes(altered)
        with pytest.raises(IntegrityError, match=f"page {pages[-1]} SHA-256"):
            reader.gather_rows("value", chosen)
        endpoint.archive = original
        assert reader.gather_rows("value", chosen).equal(value[list(chosen)])


def test_native_sparse_http_page_windows_remain_under_the_range_limit(
    tmp_path, endpoint
):
    from torcharchive.rows import TensorRowReader, build_row_index

    source, index = tmp_path / "model.tza", tmp_path / "model.tzr"
    value = (
        torch.arange(800 * 2048, dtype=torch.int32)
        .to(torch.uint8)
        .reshape(800, 2048)
    )
    save_state_dict({"value": value}, source)
    digest = build_row_index(source, index, page_bytes=4096)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as reader:
        rows = TensorRowReader(reader, index, expected_sha256=digest)
        endpoint.requests.clear()
        assert rows.gather_rows("value", range(600)).equal(value[:600])
        sizes = [end - start + 1 for start, end, *_ in endpoint.requests]
        assert sizes == [MAX_RANGE_BYTES, value[:600].nbytes - MAX_RANGE_BYTES]


@pytest.mark.parametrize("stream", [True, False])
def test_encrypted_parallel_prefetch_reads_each_ciphertext_window_once(
    tmp_path, endpoint, stream
):
    framing = pytest.importorskip("torcharchive._aead")
    key = b"q" * 32
    source = tmp_path / "encrypted.tze"
    expected = torch.arange(5 * framing.BLOCK_BYTES + 13, dtype=torch.uint8)
    save_state_dict({"weight": expected}, source, encryption_key=key)
    endpoint.archive = source.read_bytes()

    def load(workers):
        with ArchiveReader(
            endpoint.url,
            http=True,
            encryption_key=key,
            prefetch_workers=workers,
        ) as reader:
            endpoint.requests.clear()
            if stream:
                result = dict(reader.iter_tensors(prefetch_workers=workers))
            else:
                result = reader.load_state_dict()
            assert result["weight"].equal(expected)
            assert (
                not reader._tensor_streams
                and reader._active_payload_read is None
            )
            return sorted(endpoint.requests)

    sequential = load(1)
    assert len(sequential) == 2
    barrier = threading.Barrier(2, timeout=3)

    def simultaneous(status, headers, payload):
        # Readers also fetch framing during open. Only the two payload windows
        # should wait for another worker.
        if len(payload) > framing.BLOCK_BYTES + framing.TAG_BYTES:
            barrier.wait()
        return status, headers, payload

    endpoint.reply = simultaneous
    parallel = load(2)
    assert parallel == sequential
    assert all(match == endpoint.etag for _, _, match, *_ in parallel)
    size = framing.BLOCK_BYTES + framing.TAG_BYTES
    assert parallel[0][:2] == (
        framing.HEADER.size,
        framing.HEADER.size + 3 * size - 1,
    )
    assert parallel[1][0] == parallel[0][1] + 1


def test_unexpected_native_index_digest_rejects_before_http_index_body_read(
    tmp_path, endpoint
):
    current, older = tmp_path / "new.tza", tmp_path / "prior.tza"
    save_state_dict({"weights": torch.arange(16)}, current)
    save_state_dict({"weights": torch.arange(16) + 1}, older)
    with ArchiveReader(current) as local:
        anchor = local.index_sha256
    endpoint.archive = older.read_bytes()
    with pytest.raises(ValueError, match="64-digit hexadecimal"):
        ArchiveReader(endpoint.url, http=True, expected_index_sha256="invalid")
    assert endpoint.requests == []
    with pytest.raises(IntegrityError, match="trusted SHA-256"):
        ArchiveReader(endpoint.url, http=True, expected_index_sha256=anchor)
    assert [request[:2] for request in endpoint.requests] == [
        (0, 0),
        (0, HEADER.size - 1),
        (len(endpoint.archive) - FOOTER.size, len(endpoint.archive) - 1),
    ]

    endpoint.archive = current.read_bytes()
    with ArchiveReader(
        endpoint.url, http=True, expected_index_sha256=anchor
    ) as remote:
        assert remote.index_sha256 == anchor
        assert remote.read("weights").equal(torch.arange(16))


@pytest.mark.parametrize("compression", ["zlib", "preserve"])
def test_pinned_remote_repack_groups_selected_ranges_and_preserves_prior_output(
    tmp_path, endpoint, capsys, compression
):
    source, output = tmp_path / "source.tza", tmp_path / "selected.tza"
    values = {
        "weight": torch.arange(370, dtype=torch.float32),
        "bias": torch.arange(55, dtype=torch.float32),
        "unused": torch.zeros(MAX_RANGE_BYTES, dtype=torch.uint8),
    }
    save_state_dict(values, source)
    with ArchiveReader(source) as archive:
        anchor = archive.index_sha256
        payload_start = archive.info("weight").offset
        payload_end = archive.info("unused").offset
    endpoint.archive = source.read_bytes()
    output.write_bytes(b"existing")
    args = [
        "repack",
        endpoint.url,
        str(output),
        "weight",
        "bias",
        "--http",
        "--compression",
        compression,
        "--expected-index-sha256",
    ]
    with pytest.raises(SystemExit, match="1"):
        main([*args, "0" * 64])
    assert "trusted SHA-256" in capsys.readouterr().err
    assert output.read_bytes() == b"existing"
    assert len(endpoint.requests) == 3

    endpoint.requests.clear()
    main([*args, anchor])
    payload_reads = [
        (start, stop + 1)
        for start, stop, *_ in endpoint.requests
        if payload_start <= start < payload_end
    ]
    assert payload_reads == [(payload_start, payload_end)]
    with ArchiveReader(output) as archive:
        assert list(archive) == ["weight", "bias"]
        assert archive.info("weight").codec == (
            "raw" if compression == "preserve" else "zlib"
        )
        assert all(archive.read(name).equal(values[name]) for name in archive)


def test_encrypted_index_snapshot_preserves_remote_pinned_framing(
    tmp_path, endpoint
):
    import io

    aead = pytest.importorskip("torcharchive._aead")

    from torcharchive import export_archive_index, verify_archive_stream

    source, output = tmp_path / "source.tze", tmp_path / "encrypted.index"
    key = bytes(range(32))
    save_state_dict(
        {"unused": torch.zeros(4 * aead.BLOCK_BYTES), "weight": torch.ones(17)},
        source,
        encryption_key=key,
    )
    endpoint.archive = source.read_bytes()
    with ArchiveReader(endpoint.url, http=True, encryption_key=key) as remote:
        anchor = export_archive_index(
            remote,
            output,
            expected_index_sha256=remote.index_sha256,
            source_encryption_key=key,
        )
    assert anchor == hashlib.sha256(output.read_bytes()).hexdigest()
    assert (
        sum(stop - start + 1 for start, stop, *_ in endpoint.requests)
        < len(endpoint.archive) // 4
    )
    assert (
        verify_archive_stream(
            io.BytesIO(endpoint.archive),
            output,
            names="weight",
            expected_index_sha256=anchor,
            source_encryption_key=key,
        )
        == 1
    )


def test_remote_split_uses_native_index_pin_and_batches_each_output_shard(
    tmp_path, endpoint, capsys
):
    from torcharchive import ShardedArchiveReader

    source, manifest = tmp_path / "source.tza", tmp_path / "output.tzm"
    values = {
        "a": torch.zeros(19, dtype=torch.float32),
        "b": torch.ones(19, dtype=torch.float32),
        "ignored": torch.zeros(MAX_RANGE_BYTES, dtype=torch.uint8),
        "c": torch.full((19,), 2.0),
        "d": torch.full((19,), 3.0),
    }
    save_state_dict(values, source)
    with ArchiveReader(source) as archive:
        expected = archive.index_sha256
        requested = [
            (
                archive.info(left).offset,
                archive.info(right).offset + values[right].nbytes,
            )
            for left, right in (("a", "b"), ("c", "d"))
        ]
        payload_end = archive.info("d").offset + values["d"].nbytes
    endpoint.archive = source.read_bytes()
    args = [
        "split-archive",
        endpoint.url,
        str(manifest),
        "a",
        "b",
        "c",
        "d",
        "--http",
        "--max-shard-bytes",
        str(2 * values["a"].nbytes),
        "--expected-index-sha256",
    ]
    with pytest.raises(SystemExit, match="1"):
        main([*args, "0" * 64])
    assert "trusted SHA-256" in capsys.readouterr().err
    assert not manifest.exists() and len(endpoint.requests) == 3

    endpoint.requests.clear()
    main([*args, expected])
    assert [
        (start, end + 1)
        for start, end, *_ in endpoint.requests
        if HEADER.size <= start < payload_end
    ] == requested
    with ShardedArchiveReader(manifest) as archive:
        assert len(archive.shard_files) == 2
        assert list(archive) == ["a", "b", "c", "d"]
        assert all(archive.read(name).equal(values[name]) for name in archive)


def test_safetensors_export_from_open_http_reader_only_fetches_selected_payloads(
    tmp_path, endpoint
):
    import io

    from torcharchive import export_safetensors, export_safetensors_stream

    safe_torch = pytest.importorskip("safetensors.torch")
    source, output = (
        tmp_path / name for name in ("native.tza", "weights.safetensors")
    )
    value = torch.arange(1 << 18, dtype=torch.int32)
    save_state_dict(
        {"unused": torch.ones(1 << 20, dtype=torch.uint8), "weight": value},
        source,
    )
    endpoint.archive = source.read_bytes()
    with ArchiveReader(
        endpoint.url, http=True, max_tensor_bytes=1, prefetch_workers=2
    ) as reader:
        info = reader.info("weight")
        expected_range = (
            info.offset,
            info.offset + info.nbytes - 1,
            endpoint.etag,
        )
        endpoint.requests.clear()
        export_safetensors(reader, output, names=("weight",))
        assert [request[:3] for request in endpoint.requests] == [
            expected_range
        ]
        endpoint.requests.clear()
        sink = io.BytesIO()
        export_safetensors_stream(reader, sink, names=("weight",))
        assert [request[:3] for request in endpoint.requests] == [
            expected_range
        ] * 2
        assert sink.getvalue() == output.read_bytes()
        assert safe_torch.load_file(output)["weight"].equal(value)

        baseline = output.read_bytes()
        damaged = bytearray(endpoint.archive)
        damaged[info.offset + info.nbytes - 1] ^= 1
        endpoint.archive = damaged
        with pytest.raises(IntegrityError, match="weight.*SHA-256"):
            export_safetensors(reader, output, names=("weight",))
        assert output.read_bytes() == baseline
        with pytest.raises(IntegrityError, match="weight.*SHA-256"):
            export_safetensors_stream(
                reader, output := io.BytesIO(), names=("weight",)
            )
        assert not output.getvalue()


def test_safetensors_export_cli_checks_http_index_before_publication(
    tmp_path, endpoint
):
    safe_torch = pytest.importorskip("safetensors.torch")
    output = tmp_path / "selected.safetensors"
    output.write_bytes(b"prior output")
    with ArchiveReader(endpoint.url, http=True) as reader:
        anchor = reader.index_sha256
        info = reader.info("weight")
    endpoint.requests.clear()
    argv = [
        "export-safetensors",
        endpoint.url,
        str(output),
        "weight",
        "--http",
        "--expected-index-sha256",
    ]
    with pytest.raises(SystemExit) as failed:
        main([*argv, "0" * 64])
    assert failed.value.code == 1 and output.read_bytes() == b"prior output"
    assert all(start != info.offset for start, *_ in endpoint.requests)
    main([*argv, anchor])
    assert safe_torch.load_file(output)["weight"].equal(torch.arange(4))


@pytest.mark.parametrize("workers", [1, 2])
def test_safetensors_export_coalesces_adjacent_remote_tensors_in_wire_order(
    tmp_path, endpoint, workers
):
    import io

    from torcharchive import export_safetensors, export_safetensors_stream

    official = pytest.importorskip("safetensors.torch")
    names = ("linear.weight", "linear.bias", "head.weight")
    state = {
        names[0]: torch.arange(128, dtype=torch.bfloat16).reshape(16, 8),
        names[1]: torch.arange(16, dtype=torch.bfloat16),
        "unused": torch.ones(65536, dtype=torch.uint8),
        names[2]: torch.arange(64, dtype=torch.bfloat16).reshape(4, 16),
    }
    native, target = (
        tmp_path / name for name in ("model.tza", "model.safetensors")
    )
    save_state_dict(state, native)
    endpoint.archive = native.read_bytes()
    with ArchiveReader(
        endpoint.url, http=True, prefetch_workers=workers, max_tensor_bytes=1
    ) as reader:
        first, second, third = (reader.info(name) for name in names)
        extents = [
            (first.offset, second.offset + second.nbytes - 1, endpoint.etag),
            (third.offset, third.offset + third.nbytes - 1, endpoint.etag),
        ]
        endpoint.requests.clear()
        export_safetensors(reader, target, names=names)
        assert sorted(request[:3] for request in endpoint.requests) == sorted(
            extents
        )
        endpoint.requests.clear()
        output = io.BytesIO()
        export_safetensors_stream(reader, output, names=names)
        assert sorted(request[:3] for request in endpoint.requests) == sorted(
            extents * 2
        )
        assert output.getvalue() == target.read_bytes()
    actual = official.load_file(target)
    assert set(actual) == set(names)
    assert all(actual[name].equal(state[name]) for name in names)


def test_native_http_archive_exports_verified_hf_shards_without_reading_skipped_tensor(
    tmp_path, endpoint
):
    from torcharchive import export_safetensors_index

    official = pytest.importorskip("safetensors.torch")
    native, index = (
        tmp_path / name
        for name in ("source.tza", "model.safetensors.index.json")
    )
    state = {
        "a": torch.arange(31, dtype=torch.float32),
        "unused": torch.ones(1 << 20, dtype=torch.uint8),
        "b": torch.arange(23, dtype=torch.float32),
    }
    save_state_dict(state, native)
    endpoint.archive = native.read_bytes()
    with ArchiveReader(endpoint.url, http=True, max_tensor_bytes=1) as reader:
        endpoint.requests.clear()
        with pytest.raises(IntegrityError, match="trusted SHA-256"):
            export_safetensors_index(
                reader,
                index,
                names=("a", "b"),
                max_shard_bytes=124,
                expected_index_sha256="0" * 64,
            )
        assert not endpoint.requests and not index.exists()
        export_safetensors_index(
            reader,
            index,
            names=("a", "b"),
            max_shard_bytes=124,
            expected_index_sha256=reader.index_sha256,
        )
        verified = index.read_bytes()
        entries = json.loads(verified)["weight_map"]
        assert set(entries) == {"a", "b"} and len(set(entries.values())) == 2
        assert all(
            official.load_file(index.parent / member)[name].equal(state[name])
            for name, member in entries.items()
        )
        a, b = reader.info("a"), reader.info("b")
        assert [request[:3] for request in endpoint.requests] == [
            (a.offset, a.offset + a.nbytes - 1, endpoint.etag),
            (b.offset, b.offset + b.nbytes - 1, endpoint.etag),
        ]
        generations = set(tmp_path.iterdir())
        damaged = bytearray(endpoint.archive)
        damaged[b.offset + b.nbytes - 1] ^= 1
        endpoint.archive = damaged
        with pytest.raises(IntegrityError, match="b.*SHA-256"):
            export_safetensors_index(
                reader, index, names=("a", "b"), max_shard_bytes=124
            )
        assert index.read_bytes() == verified
        assert set(tmp_path.iterdir()) == generations


def test_export_safetensors_index_cli_reads_single_remote_native_archive(
    tmp_path, endpoint
):
    official = pytest.importorskip("safetensors.torch")
    output = tmp_path / "model.safetensors.index.json"
    with ArchiveReader(endpoint.url, http=True) as reader:
        anchor = reader.index_sha256
        info = reader.info("weight")
    endpoint.requests.clear()
    main(
        [
            "export-safetensors-index",
            endpoint.url,
            str(output),
            "weight",
            "--http",
            "--expected-index-sha256",
            anchor,
            "--max-shard-bytes",
            "32",
        ]
    )
    member = json.loads(output.read_bytes())["weight_map"]["weight"]
    assert official.load_file(output.parent / member)["weight"].equal(
        torch.arange(4)
    )
    assert [
        request[:3]
        for request in endpoint.requests
        if request[0] == info.offset
    ] == [(info.offset, info.offset + info.nbytes - 1, endpoint.etag)]


def test_remote_numpy_row_buffer_preflights_and_can_be_refilled_after_bad_page(
    tmp_path, endpoint
):
    import numpy as np

    from torcharchive import TensorRowReader, build_row_index

    source, index = tmp_path / "weights.tza", tmp_path / "model.tzr"
    weight = torch.arange(2400 * 18, dtype=torch.int16).reshape(2400, 18)
    save_state_dict({"weights": weight}, source)
    anchor = build_row_index(source, index, page_bytes=4096)
    original = source.read_bytes()
    endpoint.archive = original
    with ArchiveReader(endpoint.url, http=True, max_tensor_bytes=1) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        selected = np.full((21, 18), -17, dtype=np.int16)
        endpoint.requests.clear()
        with pytest.raises(ArchiveError, match="shape or dtype"):
            rows.read_numpy_rows_into(
                "weights", 101, 122, selected.astype(np.uint16)
            )
        assert not endpoint.requests
        offset = archive.info("weights").offset
        corrupted = bytearray(original)
        corrupted[offset + 4096 + 1] ^= 1
        endpoint.archive = corrupted
        with pytest.raises(IntegrityError, match="row page 1 SHA-256"):
            rows.read_numpy_rows_into("weights", 101, 122, selected)
        assert selected[0].tolist() == weight[101].tolist()
        assert (selected[-1] == -17).all()
        endpoint.archive = original
        assert (
            rows.read_numpy_rows_into("weights", 101, 122, selected) is selected
        )
        np.testing.assert_array_equal(selected, weight[101:122].numpy())
        assert [
            (start - offset, end - offset, tag)
            for start, end, tag, *_ in endpoint.requests
        ] == [(0, 8191, endpoint.etag)] * 2


def test_sparse_numpy_row_buffer_keeps_duplicate_order_and_bounds_http_ranges(
    tmp_path, endpoint
):
    import numpy as np

    from torcharchive import TensorRowReader, build_row_index

    source, index = tmp_path / "sparse.tza", tmp_path / "rows.tzr"
    values = torch.arange(1800 * 64, dtype=torch.int16).reshape(1800, 64)
    indices = [70, 1, 32, 70, 1025, 4]
    save_state_dict({"values": values}, source)
    anchor = build_row_index(source, index, page_bytes=4096)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(endpoint.url, http=True, max_tensor_bytes=1) as archive:
        rows = TensorRowReader(archive, index, expected_sha256=anchor)
        destination = np.full((len(indices), 64), -1, dtype=">i2")
        endpoint.requests.clear()
        with pytest.raises(ValueError, match="row index"):
            rows.gather_numpy_rows_into(
                "values", [*indices[:-1], -1], destination
            )
        assert not endpoint.requests and (destination == -1).all()

        assert (
            rows.gather_numpy_rows_into("values", indices, destination)
            is destination
        )
        offset = archive.info("values").offset
        assert [request[:3] for request in endpoint.requests] == [
            (offset, offset + 3 * 4096 - 1, endpoint.etag),
            (offset + 32 * 4096, offset + 33 * 4096 - 1, endpoint.etag),
        ]
    np.testing.assert_array_equal(destination, values[indices].numpy())


def test_one_pass_safetensors_stream_verifies_remote_payload_in_a_single_range(
    tmp_path, endpoint
):
    import io

    from torcharchive import export_safetensors_stream

    official = pytest.importorskip("safetensors.torch")
    source = tmp_path / "archive.tza"
    state = {
        "a": torch.arange(321, dtype=torch.float16),
        "b": torch.arange(13, dtype=torch.int32),
        "empty": torch.empty(0, dtype=torch.float32),
        "spare": torch.ones(1 << 20, dtype=torch.uint8),
    }
    save_state_dict(state, source)
    endpoint.archive = source.read_bytes()
    with ArchiveReader(endpoint.url, http=True) as archive:
        endpoint.requests.clear()
        target = io.BytesIO()
        export_safetensors_stream(
            archive, target, names=("a", "empty", "b"), preverify=False
        )
        first, second = archive.info("a"), archive.info("b")
        assert [request[:3] for request in endpoint.requests] == [
            (first.offset, second.offset + second.nbytes - 1, endpoint.etag)
        ]
    values = official.load(target.getvalue())
    assert set(values) == {"a", "b", "empty"}
    assert all(values[name].equal(state[name]) for name in values)


def test_export_archive_index_uses_pinned_remote_metadata_ranges_without_payload_reads(
    tmp_path, endpoint
):
    from torcharchive import export_archive_index

    source, destination = (
        tmp_path / "source-index.tza",
        tmp_path / "remote.index",
    )
    save_state_dict(
        {"large": torch.arange(1 << 18, dtype=torch.float32)}, source
    )
    wire = source.read_bytes()
    endpoint.archive = wire
    _, index_start, length, _ = FOOTER.unpack_from(
        wire, len(wire) - FOOTER.size
    )
    with ArchiveReader(endpoint.url, http=True) as reader:
        at_open = reader._file.tell()
        trusted = reader.index_sha256
        endpoint.requests.clear()
        assert (
            export_archive_index(
                reader, destination, expected_index_sha256=trusted
            )
            == trusted
        )
        assert reader._file.tell() == at_open
        assert destination.read_bytes() == wire[index_start:]
        assert [request[:3] for request in endpoint.requests] == [
            (0, HEADER.size - 1, endpoint.etag),
            (len(wire) - FOOTER.size, len(wire) - 1, endpoint.etag),
            (index_start, index_start + length - 1, endpoint.etag),
        ]
        endpoint.etag = '"replaced-endpoint"'
        with pytest.raises(IntegrityError, match="changed"):
            export_archive_index(reader, destination)
        assert destination.read_bytes() == wire[index_start:]


def test_export_archive_index_cli_uses_a_trusted_remote_revision(
    tmp_path, endpoint, capsys
):
    destination = tmp_path / "cached.index"
    with ArchiveReader(endpoint.url, http=True) as archive:
        pin = archive.index_sha256
        payload = archive.info("weight")
    endpoint.requests.clear()
    command = [
        "export-archive-index",
        endpoint.url,
        str(destination),
        "--http",
        "--max-range-retries",
        "1",
        "--expected-index-sha256",
    ]
    main([*command, pin])
    expected = destination.read_bytes()
    assert capsys.readouterr().out.strip() == pin
    assert all(
        end < payload.offset or start >= payload.offset + payload.stored_nbytes
        for start, end, *_ in endpoint.requests
    )
    with pytest.raises(SystemExit, match="1"):
        main([*command, "0" * 64])
    assert destination.read_bytes() == expected
