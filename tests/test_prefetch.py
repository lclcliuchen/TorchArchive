import os
import threading

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive._prefetch import RangePrefetch
from torcharchive._ranges import MAX_RANGE_BYTES
from torcharchive.cli import main

require_pread = pytest.mark.skipif(
    not hasattr(os, "pread"), reason="requires POSIX positional reads"
)


@require_pread
@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_local_prefetch_matches_sequential_selection_and_metadata(
    tmp_path, compression
):
    path = tmp_path / "weights.tza"
    source = torch.nn.Linear(3, 3).state_dict()
    source["unselected"] = torch.arange(23)
    source["large"] = torch.arange(2 * MAX_RANGE_BYTES + 5, dtype=torch.uint8)
    source["empty"] = torch.empty((0, 2))
    save_state_dict(source, path, compression=compression)
    names = ["empty", "large", "bias", "bias", "weight"]

    with ArchiveReader(path) as reader:
        expected = reader.load_state_dict(names)
    with ArchiveReader(path, prefetch_workers=3) as reader:
        actual = reader.load_state_dict(iter(names))
        reader.verify(names)

    assert (
        list(actual) == list(expected) == ["empty", "large", "bias", "weight"]
    )
    assert actual._metadata == expected._metadata
    for name, tensor in actual.items():
        torch.testing.assert_close(tensor, expected[name])


@require_pread
def test_prefetch_keeps_the_same_open_inode_after_atomic_replacement(tmp_path):
    path = tmp_path / "weights.tza"
    original = {"first": torch.ones(31), "second": torch.arange(47)}
    replacement = {
        "first": torch.zeros(31),
        "second": torch.ones(47, dtype=torch.int64),
    }
    save_state_dict(original, path)
    with ArchiveReader(path, prefetch_workers=2) as reader:
        save_state_dict(replacement, path)
        loaded = reader.load_state_dict()
    with ArchiveReader(path) as fresh:
        torch.testing.assert_close(fresh["first"], replacement["first"])
    for name in original:
        torch.testing.assert_close(loaded[name], original[name])


@require_pread
def test_prefetch_refuses_local_in_place_changes_after_open(tmp_path):
    path = tmp_path / "weights.tza"
    save_state_dict({"data": torch.arange(10)}, path)
    with ArchiveReader(path, prefetch_workers=2) as reader:
        old = path.stat()
        with path.open("r+b") as file:
            file.seek(reader.info("data").offset)
            file.write(b"x")
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000_000))
        with pytest.raises(IntegrityError, match="Local archive changed"):
            reader.load_state_dict()


@require_pread
def test_encrypted_prefetch_authenticates_blocks(tmp_path):
    framing = pytest.importorskip("torcharchive._aead")
    key = bytes(range(32))
    path = tmp_path / "weights.tze"
    source = torch.arange(3 * MAX_RANGE_BYTES + 9, dtype=torch.uint8)
    save_state_dict({"large": source}, path, encryption_key=key)
    with ArchiveReader(path, encryption_key=key, prefetch_workers=3) as reader:
        torch.testing.assert_close(reader.load_state_dict()["large"], source)

    position = framing.HEADER.size + 2 * (
        framing.BLOCK_BYTES + framing.TAG_BYTES
    )
    with path.open("r+b") as file:
        file.seek(position)
        value = file.read(1)
        file.seek(position)
        file.write(bytes([value[0] ^ 1]))
    with ArchiveReader(path, encryption_key=key, prefetch_workers=3) as reader:
        with pytest.raises(IntegrityError, match="block authentication failed"):
            reader.verify()


@require_pread
def test_cli_exposes_prefetch_for_unpack_and_verify(tmp_path, capsys):
    source, destination = tmp_path / "weights.tza", tmp_path / "weights.pt"
    state = {"a": torch.arange(27), "b": torch.arange(7)}
    save_state_dict(state, source)
    main(["verify", str(source), "b", "a", "--prefetch-workers", "2"])
    assert "Verified 2 tensor(s)" in capsys.readouterr().out
    main(
        [
            "unpack",
            str(source),
            str(destination),
            "b",
            "a",
            "--prefetch-workers",
            "3",
        ]
    )
    output = torch.load(destination, map_location="cpu", weights_only=True)
    assert list(output) == ["b", "a"]
    for name in state:
        torch.testing.assert_close(output[name], state[name])


@pytest.mark.parametrize("workers", [True, 0, 9])
def test_prefetch_validates_worker_bound_without_opening_source(workers):
    with pytest.raises(ValueError, match="[Pp]refetch"):
        ArchiveReader("absent.tza", prefetch_workers=workers)


def test_failed_prefetch_limits_started_ranges_and_closes_worker_sources():
    starts = []
    resources = []
    lock = threading.Lock()

    class Reader:
        closed = False

        def seek(self, offset):
            self.offset = offset

        def read(self, length):
            with lock:
                starts.append(self.offset)
            if self.offset == 0:
                raise ArchiveError("injected range failure")
            return bytes(length)

        def close(self):
            self.closed = True

    def fork():
        resource = Reader()
        with lock:
            resources.append(resource)
        return resource

    ranges = (
        (n * MAX_RANGE_BYTES, (n + 1) * MAX_RANGE_BYTES) for n in range(12)
    )
    with pytest.raises(ArchiveError, match="injected range failure"):
        with RangePrefetch(ranges, fork, 3) as prefetch:
            prefetch.read(0, MAX_RANGE_BYTES)
    assert 0 in starts
    assert set(starts) <= {0, MAX_RANGE_BYTES, 2 * MAX_RANGE_BYTES}
    assert all(source.closed for source in resources)


def test_prefetch_allows_one_logical_window_per_worker_including_open_window():
    class Reader:
        def seek(self, offset):
            self.offset = offset

        def read(self, length):
            return bytes([self.offset // MAX_RANGE_BYTES]) * length

        def close(self):
            pass

    ranges = (
        (n * MAX_RANGE_BYTES, (n + 1) * MAX_RANGE_BYTES) for n in range(5)
    )
    with RangePrefetch(ranges, Reader, 3) as prefetch:
        for n in range(5):
            offset = n * MAX_RANGE_BYTES
            first = prefetch.read(offset, 1)
            assert first == bytes([n])
            queued_bytes = sum(
                stop - start for start, stop, _ in prefetch._pending
            )
            assert (
                queued_bytes + len(prefetch._current[2]) <= 3 * MAX_RANGE_BYTES
            )
            assert prefetch.read(offset + 1, MAX_RANGE_BYTES - 1)[-1] == n
