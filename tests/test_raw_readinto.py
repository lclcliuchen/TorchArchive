import io
import os
from contextlib import closing

import pytest
import torch

from tensorizer import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from tensorizer.archive import CHUNK_BYTES


class _TrackedFile(io.BufferedReader):
    def __init__(self, source):
        super().__init__(io.FileIO(source, mode="rb"))
        self.readinto_sizes = []
        self.end_early = False

    def readinto(self, buffer):
        self.readinto_sizes.append(len(buffer))
        if self.end_early and len(self.readinto_sizes) > 1:
            return 0
        # A valid partial read forces the caller to fill the remainder.
        return super().readinto(buffer[: 1 + len(buffer) // 2])


def test_local_raw_read_fills_its_final_cpu_storage_in_bounded_buffer_reads(
    tmp_path, monkeypatch
):
    path = tmp_path / "source.tza"
    expected = torch.arange(CHUNK_BYTES + 129, dtype=torch.uint8)
    save_state_dict({"raw": expected, "empty": torch.empty(0, 2)}, path)
    with ArchiveReader._from_stream(_TrackedFile(path), None) as reader:
        stream = reader._file

        def no_bytes_copy(*args, **kwargs):
            pytest.fail("A local raw tensor should use readinto")

        monkeypatch.setattr(reader, "iter_bytes", no_bytes_copy)
        assert reader["raw"].equal(expected)
        assert reader["empty"].shape == (0, 2)
        assert max(stream.readinto_sizes) == CHUNK_BYTES
        assert len(stream.readinto_sizes) > 2


def test_local_raw_partial_failure_leaves_reader_reusable(tmp_path):
    path = tmp_path / "source.tza"
    expected = torch.arange(30)
    save_state_dict({"raw": expected}, path)
    with ArchiveReader._from_stream(_TrackedFile(path), None) as reader:
        stream = reader._file
        stream.end_early = True
        with pytest.raises(ArchiveError, match="Unexpected end"):
            reader.read("raw")
        stream.end_early = False
        assert reader.read("raw").equal(expected)


def test_local_raw_direct_read_checks_digest_and_honors_unverified_option(
    tmp_path,
):
    path = tmp_path / "source.tza"
    save_state_dict({"raw": torch.ones(17, dtype=torch.uint8)}, path)
    with ArchiveReader(path) as reader:
        offset = reader.info("raw").offset
    with path.open("r+b") as file:
        file.seek(offset + 16)
        file.write(b"\x02")
    with ArchiveReader(path) as reader:
        with pytest.raises(IntegrityError, match="raw.*SHA-256"):
            reader.read("raw")
        assert reader.read("raw", verify=False).tolist() == [1] * 16 + [2]


@pytest.mark.skipif(
    not hasattr(os, "pread"), reason="local positional reads unavailable"
)
def test_raw_read_during_prefetch_consumes_the_active_range_plan(
    tmp_path, monkeypatch
):
    from tensorizer import archive

    path = tmp_path / "source.tza"
    state = {"first": torch.arange(31), "last": torch.ones(32)}
    save_state_dict(state, path)

    def fail_direct(*args, **kwargs):
        pytest.fail("A prefetched batch must consume its active range plan")

    monkeypatch.setattr(archive, "_read_raw_output", fail_direct)
    with closing(ArchiveReader(path, prefetch_workers=2)) as reader:
        result = reader.load_state_dict()
    assert all(result[name].equal(tensor) for name, tensor in state.items())
