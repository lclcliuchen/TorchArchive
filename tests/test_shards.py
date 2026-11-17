import hashlib
import json
import os
import threading
from collections import OrderedDict

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive.shards import (
    ShardedArchiveReader,
    ShardPublicationCancelled,
    split_archive,
)


@pytest.fixture
def small_archive(tmp_path):
    path = tmp_path / "source.tza"
    state = OrderedDict(
        left=torch.arange(3, dtype=torch.float32),
        scalar=torch.tensor(7),
        empty=torch.empty((0, 2), dtype=torch.int16),
        right=torch.tensor(2, dtype=torch.float32),
        wide=torch.arange(4, dtype=torch.float32),
    )
    state._metadata = {"": {"version": 1}}
    save_state_dict(state, path)
    return path, state


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_split_uses_deterministic_budget_and_native_independent_shards(
    tmp_path, small_archive, compression
):
    path, original = small_archive
    first, second = tmp_path / "first.tzm", tmp_path / "second.tzm"
    for manifest in first, second:
        assert (
            split_archive(
                path, manifest, max_shard_bytes=20, compression=compression
            )
            == manifest
        )
    left, right = (json.loads(path.read_text()) for path in (first, second))
    assert left.pop("directory") != right.pop("directory")
    assert left == right
    assert [
        [tensor["name"] for tensor in shard["tensors"]]
        for shard in left["shards"]
    ] == [["left", "scalar", "empty"], ["right", "wide"]]

    with ShardedArchiveReader(first) as reader:
        assert list(reader) == list(original)
        assert reader.state_metadata == original._metadata
        state = reader.load_state_dict(["wide", "left", "scalar", "wide"])
        assert list(state) == ["wide", "left", "scalar"]
        assert state._metadata == original._metadata
        reader.verify()
        for name, tensor in state.items():
            torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)
        for path, entry in zip(reader.shard_files, left["shards"]):
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
            )
            with ArchiveReader(path) as native:
                assert list(native) == [
                    tensor["name"] for tensor in entry["tensors"]
                ]
                assert native.state_metadata is None
                for name in native:
                    torch.testing.assert_close(
                        native[name], original[name], rtol=0, atol=0
                    )


def test_streaming_split_does_not_allocate_tensor_and_reader_limit_is_separate(
    tmp_path, monkeypatch
):
    source = tmp_path / "large.tza"
    manifest = tmp_path / "large.tzm"
    count = (2 << 20) + 19
    save_state_dict({"large": torch.zeros(count, dtype=torch.uint8)}, source)

    def cannot_allocate(*args, **kwargs):
        pytest.fail(
            "Streaming sharding and verification cannot allocate a tensor"
        )

    monkeypatch.setattr(torch, "empty", cannot_allocate)
    split_archive(source, manifest, max_shard_bytes=count)
    with ShardedArchiveReader(manifest, max_tensor_bytes=100) as reader:
        digest = hashlib.sha256()
        for chunk in reader.iter_bytes("large", chunk_bytes=65537):
            assert 0 < len(chunk) <= 65537
            digest.update(chunk)
        assert digest.hexdigest() == reader.info("large").sha256
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.read("large")


def test_manifest_publication_preserves_racing_destination_and_unrelated_files(
    tmp_path, small_archive, monkeypatch
):
    source, _ = small_archive
    manifest = tmp_path / "model.tzm"
    link = os.link

    def race(staged, destination):
        manifest.write_bytes(b"winner from a separate publisher")
        return link(staged, destination)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(FileExistsError):
        split_archive(source, manifest, max_shard_bytes=20)
    assert manifest.read_bytes() == b"winner from a separate publisher"
    assert sorted(tmp_path.iterdir()) == [manifest, source]


def test_interruption_at_publication_keeps_acknowledged_shards(
    tmp_path, small_archive, monkeypatch
):
    source, original = small_archive
    manifest = tmp_path / "interrupted.tzm"
    link = os.link

    def interrupted(staged, destination):
        link(staged, destination)
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "link", interrupted)
    with pytest.raises(KeyboardInterrupt):
        split_archive(source, manifest, max_shard_bytes=20)
    with ShardedArchiveReader(manifest) as reader:
        reader.verify()
        torch.testing.assert_close(reader["left"], original["left"])


def test_stage_failure_or_cancellation_keeps_destination_absent(
    tmp_path, small_archive, monkeypatch
):
    source, _ = small_archive
    manifest = tmp_path / "model.tzm"
    with pytest.raises(ArchiveError, match="exceeds the shard byte budget"):
        split_archive(source, manifest, max_shard_bytes=11)
    with pytest.raises(ArchiveError, match="selected more than once"):
        split_archive(
            source, manifest, names=["left", "left"], max_shard_bytes=20
        )

    cancel = threading.Event()
    link = os.link

    def must_not_publish(*args):
        pytest.fail("A cancelled shard set must never reach publication")

    def cancelled(*args, **kwargs):
        for data in iter_bytes(*args, **kwargs):
            cancel.set()
            yield data

    iter_bytes = ArchiveReader.iter_bytes
    with monkeypatch.context() as patch:
        patch.setattr(ArchiveReader, "iter_bytes", cancelled)
        patch.setattr(os, "link", must_not_publish)
        with pytest.raises(ShardPublicationCancelled):
            split_archive(source, manifest, max_shard_bytes=20, cancel=cancel)

    assert os.link is link
    assert list(tmp_path.iterdir()) == [source]
    with ArchiveReader(source) as reader:
        offset = reader.info("wide").offset
    with source.open("r+b") as file:
        file.seek(offset)
        file.write(b"\x01")
    with pytest.raises(IntegrityError, match="SHA-256"):
        split_archive(source, manifest, max_shard_bytes=20)
    assert list(tmp_path.iterdir()) == [source]


def test_empty_selection_and_manifest_size_bound(
    tmp_path, small_archive, monkeypatch
):
    source, original = small_archive
    manifest = tmp_path / "empty.tzm"
    split_archive(source, manifest, names=[], max_shard_bytes=20)
    with ShardedArchiveReader(manifest) as reader:
        assert reader.shard_files == ()
        assert list(reader) == []
        assert reader.load_state_dict()._metadata == original._metadata
    monkeypatch.setattr("torcharchive.shards.MAX_INDEX_BYTES", 16)
    with pytest.raises(ArchiveError, match="manifest exceeds its size limit"):
        ShardedArchiveReader(manifest)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("directory", "Unsafe shard directory"),
        ("filename", "file names must match"),
        ("duplicate", "Duplicate tensor name"),
        ("budget", "placement disagrees"),
        ("version", "format or version"),
        ("tensor_length", "length disagrees"),
        ("hash", "Invalid SHA-256"),
    ],
)
def test_manifest_rejects_invalid_schema_before_loading_shards(
    tmp_path, small_archive, field, message
):
    path, _ = small_archive
    manifest = tmp_path / "model.tzm"
    split_archive(path, manifest, max_shard_bytes=20)
    data = json.loads(manifest.read_text())
    if field == "directory":
        data["directory"] = "../elsewhere"
    elif field == "filename":
        data["shards"][0]["file"] = "/elsewhere/file"
    elif field == "duplicate":
        data["shards"][1]["tensors"][0]["name"] = "left"
    elif field == "budget":
        data["max_shard_bytes"] = 100
    elif field == "version":
        data["version"] = True
    elif field == "tensor_length":
        data["shards"][0]["tensors"][0]["nbytes"] = True
    elif field == "hash":
        data["shards"][0]["sha256"] = "abc"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ArchiveError, match=message):
        ShardedArchiveReader(manifest)


def test_reader_catches_shard_corruption_and_wrong_tensor_placement(
    tmp_path, small_archive
):
    path, original = small_archive
    manifest = tmp_path / "model.tzm"
    split_archive(path, manifest, max_shard_bytes=20)
    with ShardedArchiveReader(manifest) as reader:
        shard = reader.shard_files[1]
        with shard.open("r+b") as file:
            file.seek(15)
            value = file.read(1)
            file.seek(15)
            file.write(bytes([value[0] ^ 1]))
        torch.testing.assert_close(reader["left"], original["left"])
        with pytest.raises(IntegrityError, match="SHA-256 verification"):
            reader.verify("wide")

    data = json.loads(manifest.read_text())
    data["shards"][0]["tensors"][0]["name"] = "other"
    manifest.write_text(json.dumps(data))
    with ShardedArchiveReader(manifest) as reader:
        with pytest.raises(IntegrityError, match="different tensor order"):
            reader.read("other")


def test_open_reader_keeps_old_generation_after_manifest_replacement(
    tmp_path, small_archive
):
    path, original = small_archive
    manifest = tmp_path / "model.tzm"
    newer, replacement = tmp_path / "new.tza", tmp_path / "new.tzm"
    changed = {"left": torch.zeros_like(original["left"])}
    save_state_dict(changed, newer)
    split_archive(path, manifest, max_shard_bytes=20)
    split_archive(newer, replacement, max_shard_bytes=20)

    with ShardedArchiveReader(manifest) as old_reader:
        replacement.replace(manifest)
        with ShardedArchiveReader(manifest) as new_reader:
            torch.testing.assert_close(new_reader["left"], changed["left"])
        torch.testing.assert_close(old_reader["left"], original["left"])


@pytest.mark.skipif(
    os.open not in os.supports_dir_fd or not hasattr(os, "symlink"),
    reason="requires directory-relative opens and symbolic links",
)
def test_open_directory_is_pinned_and_new_readers_refuse_symlink_shards(
    tmp_path, small_archive
):
    path, original = small_archive
    manifest = tmp_path / "model.tzm"
    split_archive(path, manifest, max_shard_bytes=20)
    with ShardedArchiveReader(manifest) as reader:
        directory = reader.shard_files[0].parent
        elsewhere = tmp_path / "elsewhere"
        directory.rename(elsewhere)
        directory.symlink_to(elsewhere, target_is_directory=True)
        torch.testing.assert_close(reader["left"], original["left"])
        with pytest.raises(ArchiveError, match="real shard directory"):
            ShardedArchiveReader(manifest)


@pytest.mark.parametrize("rotate_key", [False, True])
def test_split_encrypted_manifest_and_native_shard_support_key_rotation(
    tmp_path, rotate_key
):
    pytest.importorskip("torcharchive._aead")
    path, manifest = tmp_path / "encrypted.tze", tmp_path / "encrypted.tzm"
    old_key, alternate_key = bytes(range(32)), bytes(reversed(range(32)))
    expected_key = alternate_key if rotate_key else old_key
    wrong_key = old_key if rotate_key else alternate_key
    original = {"sensitive-tensor-name": torch.tensor([17, 19])}
    save_state_dict(original, path, encryption_key=old_key)
    split_archive(
        path,
        manifest,
        max_shard_bytes=16,
        source_encryption_key=old_key,
        destination_encryption_key=alternate_key if rotate_key else None,
    )
    assert b"sensitive-tensor-name" not in manifest.read_bytes()
    with pytest.raises(ArchiveError, match="matching key option"):
        ShardedArchiveReader(manifest)
    with pytest.raises(IntegrityError, match="authentication failed"):
        ShardedArchiveReader(manifest, encryption_key=wrong_key)
    with ShardedArchiveReader(manifest, encryption_key=expected_key) as reader:
        expected = reader.load_state_dict()
        (shard,) = reader.shard_files
    with ArchiveReader(shard, encryption_key=expected_key) as native:
        torch.testing.assert_close(
            native["sensitive-tensor-name"], expected["sensitive-tensor-name"]
        )


def test_split_checks_logical_payload_after_the_shard_write(
    tmp_path, small_archive, monkeypatch
):
    from torcharchive import ArchiveWriter
    from torcharchive.format import HEADER

    source, _ = small_archive
    manifest = tmp_path / "prior.tzm"
    finish = ArchiveWriter.commit

    def damaged_commit(writer):
        finish(writer)
        path = writer._output.path
        if path.name == "shard-00002.tza":
            with path.open("r+b") as output:
                output.seek(HEADER.size)
                current = output.read(1)
                output.seek(HEADER.size)
                output.write(bytes([current[0] ^ 1]))

    monkeypatch.setattr(ArchiveWriter, "commit", damaged_commit)
    with pytest.raises(IntegrityError, match="SHA-256"):
        split_archive(source, manifest, max_shard_bytes=20)
    assert list(tmp_path.iterdir()) == [source]


def test_split_rechecks_verified_shards_before_link(
    tmp_path, small_archive, monkeypatch
):
    from torcharchive import shards

    source, _ = small_archive
    manifest = tmp_path / "output.tzm"
    write_manifest = shards._write_manifest

    def change_first_shard(output, data, key):
        digest = write_manifest(output, data, key)
        shard = tmp_path / data["directory"] / data["shards"][0]["file"]
        with shard.open("ab") as file:
            file.write(b"unexpected extra bytes")
        return digest

    monkeypatch.setattr(shards, "_write_manifest", change_first_shard)
    with pytest.raises(IntegrityError, match="changed before publication"):
        split_archive(source, manifest, max_shard_bytes=20)
    assert list(tmp_path.iterdir()) == [source]


def test_split_preserves_an_unrelated_directory_swapped_in_during_staging(
    tmp_path,
    small_archive,
    monkeypatch,
):
    from torcharchive import shards

    source, _ = small_archive
    manifest = tmp_path / "output.tzm"
    write_manifest = shards._write_manifest
    moved = tmp_path / "moved-generation"
    sentinel = b"separate data"

    def exchange_directory(output, data, key):
        digest = write_manifest(output, data, key)
        directory = tmp_path / data["directory"]
        directory.rename(moved)
        directory.mkdir()
        (directory / "extra").write_bytes(sentinel)
        return digest

    monkeypatch.setattr(shards, "_write_manifest", exchange_directory)
    with pytest.raises(
        IntegrityError, match="directory changed before publication"
    ):
        split_archive(source, manifest, max_shard_bytes=20)
    assert not manifest.exists()
    assert (moved / "shard-00001.tza").is_file()
    assert [
        path.read_bytes()
        for path in tmp_path.glob(".torcharchive-shards-*/extra")
    ] == [sentinel]


def test_split_borrows_native_reader_with_explicit_encryption_policy(
    tmp_path, small_archive
):
    pytest.importorskip("cryptography")
    _, state = small_archive
    source = tmp_path / "source.tze"
    old_key, new_key = b"s" * 32, b"t" * 32
    save_state_dict(state, source, encryption_key=old_key)
    destination = tmp_path / "split.tzm"
    with ArchiveReader(source, encryption_key=old_key) as reader:
        with pytest.raises(ValueError, match="destination key"):
            split_archive(reader, destination, max_shard_bytes=20)
        assert not destination.exists()
        split_archive(
            reader,
            destination,
            max_shard_bytes=20,
            names=("wide", "empty"),
            destination_encryption_key=new_key,
        )
        assert torch.equal(reader["left"], state["left"])
        decoded = tmp_path / "plaintext.tzm"
        split_archive(
            reader,
            decoded,
            max_shard_bytes=20,
            names="scalar",
            plaintext_output=True,
        )
    with ShardedArchiveReader(destination, encryption_key=new_key) as reader:
        assert list(reader) == ["wide", "empty"]
        assert reader.state_metadata == state._metadata
        assert torch.equal(reader["wide"], state["wide"])
    with ShardedArchiveReader(decoded) as reader:
        assert torch.equal(reader["scalar"], state["scalar"])


def test_reshard_opens_only_one_verified_source_for_adjacent_records(
    tmp_path, small_archive, monkeypatch
):
    from torcharchive import shards as implementation

    source, state = small_archive
    original, destination = (
        tmp_path / "original.tzm",
        tmp_path / "resharded.tzm",
    )
    split_archive(source, original, max_shard_bytes=32)
    with ShardedArchiveReader(original) as reader:
        first, unused = reader.shard_files
        unused.write_bytes(b"invalid")
        selected = ("scalar", "left", "right")
        assert all(reader.info(name).shard == first.name for name in selected)
        opened = []
        open_shard = implementation._verified_shard

        def record(directory, shard, *args):
            opened.append(shard.file)
            return open_shard(directory, shard, *args)

        monkeypatch.setattr(implementation, "_verified_shard", record)
        with pytest.raises(ArchiveError, match="outside the source"):
            split_archive(
                reader, first.parent / "nested.tzm", max_shard_bytes=20
            )
        split_archive(reader, destination, names=selected, max_shard_bytes=12)
        assert opened == [first.name]
        assert not reader._closed
    with ShardedArchiveReader(destination) as reader:
        assert list(reader) == list(selected)
        assert len(reader.shard_files) == 3
        assert all(torch.equal(reader[name], state[name]) for name in selected)


def test_reshard_rejects_late_source_change_before_manifest_link(
    tmp_path, small_archive, monkeypatch
):
    from torcharchive import shards as implementation

    source, _ = small_archive
    original, destination = (
        tmp_path / "original.tzm",
        tmp_path / "resharded.tzm",
    )
    split_archive(source, original, max_shard_bytes=32)
    with ShardedArchiveReader(original) as reader:
        shard = reader.shard_files[0]
        initial = set(tmp_path.iterdir())
        write_manifest = implementation._write_manifest

        def change_input(*args):
            digest = write_manifest(*args)
            with shard.open("ab") as file:
                file.write(b"changed")
            return digest

        monkeypatch.setattr(implementation, "_write_manifest", change_input)
        with pytest.raises(IntegrityError, match="changed"):
            split_archive(
                reader, destination, names="scalar", max_shard_bytes=12
            )
        assert not destination.exists()
        assert set(tmp_path.iterdir()) == initial


@pytest.mark.parametrize("encrypted", [False, True])
def test_split_reads_manifest_back_against_its_expected_bytes(
    tmp_path, small_archive, monkeypatch, encrypted
):
    from torcharchive import shards

    source, _ = small_archive
    manifest = tmp_path / "output.tzm"
    key = b"o" * 32 if encrypted else None
    if encrypted:
        pytest.importorskip("cryptography")
    real_write = shards._write_manifest

    def substitute_manifest(output, data, output_key):
        digest = real_write(output, data, output_key)
        assert data["state_metadata"] == {"": {"version": 1}}
        # Substitute a valid manifest of the same length with different
        # module metadata. The encrypted variant also has valid AEAD tags.
        output.seek(0)
        output.truncate()
        real_write(
            output, {**data, "state_metadata": {"": {"version": 2}}}, output_key
        )
        return digest

    monkeypatch.setattr(shards, "_write_manifest", substitute_manifest)
    with pytest.raises(IntegrityError, match="manifest SHA-256"):
        split_archive(
            source, manifest, max_shard_bytes=20, destination_encryption_key=key
        )
    assert list(tmp_path.iterdir()) == [source]


def test_opt_in_shard_revision_cache_reuses_verified_file_and_rechecks_changes(
    tmp_path, monkeypatch
):
    from torcharchive import shards

    source, manifest = tmp_path / "source.tza", tmp_path / "model.tzm"
    value = torch.arange(17)
    save_state_dict(
        {"selected": value, "unused": torch.zeros(1 << 20, dtype=torch.uint8)},
        source,
    )
    split_archive(source, manifest, max_shard_bytes=2 << 20)
    digest = shards._file_digest
    scans = []

    def measured(file, metadata, cancel=None):
        scans.append(metadata.st_size)
        return digest(file, metadata, cancel)

    monkeypatch.setattr(shards, "_file_digest", measured)
    with ShardedArchiveReader(manifest, cache_verified_shards=True) as reader:
        path = reader.shard_files[0]
        original_bytes = path.read_bytes()
        original = path.stat()
        for _ in range(3):
            assert reader["selected"].equal(value)
        assert scans == [original.st_size]
        with ArchiveReader(path) as archive:
            offset = archive.info("unused").offset
        with path.open("r+b") as file:
            file.seek(offset)
            file.write(b"\x01")
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        with pytest.raises(IntegrityError, match="SHA-256"):
            reader.read("selected")
        assert scans == [original.st_size] * 2
        replacement = path.with_name("replacement")
        replacement.write_bytes(original_bytes)
        os.replace(replacement, path)
        assert reader["selected"].equal(value)
        assert scans == [original.st_size] * 3


def test_shard_revision_cache_evicts_old_entries():
    from torcharchive.shards import _VerifiedShardRevisions

    cache = _VerifiedShardRevisions(limit=2)
    cache.remember("first", (1, 2, 3))
    cache.remember("second", (4, 5, 6))
    assert cache.contains("first", (1, 2, 3))
    cache.remember("third", (7, 8, 9))
    assert not cache.contains("second", (4, 5, 6))
    assert cache.contains("first", (1, 2, 3))
    assert not cache.contains("third", (7, 8, 0))
    assert cache.contains("third", (7, 8, 9))


def test_split_native_index_pin_checks_local_path_and_borrowed_reader(
    tmp_path, small_archive
):
    source, expected = small_archive
    with ArchiveReader(source) as opened:
        digest = opened.index_sha256
        for number, selection in enumerate((source, opened)):
            output = tmp_path / f"model-{number}.tzm"
            before = set(tmp_path.iterdir())
            with pytest.raises(IntegrityError, match="trusted SHA-256"):
                split_archive(
                    selection,
                    output,
                    max_shard_bytes=20,
                    expected_index_sha256="0" * 64,
                )
            assert set(tmp_path.iterdir()) == before
            split_archive(
                selection,
                output,
                max_shard_bytes=20,
                expected_index_sha256=digest,
            )
            with ShardedArchiveReader(output) as shards:
                assert shards.load_state_dict()["left"].equal(expected["left"])
        assert not opened._file.closed


def test_shard_digest_reuses_one_readinto_buffer_and_checks_block_cancellation(
    tmp_path,
):
    import hashlib
    import os
    from threading import Event

    from torcharchive import ShardPublicationCancelled
    from torcharchive.archive import CHUNK_BYTES
    from torcharchive.shards import _file_digest

    path = tmp_path / "local-shard.tza"
    body = b"abcdef" * (2 * CHUNK_BYTES // 6) + b"final"
    path.write_bytes(body)

    class CapturedFile:
        def __init__(self, opened, cancel=None):
            self.source = opened
            self.cancel = cancel
            self.blocks = []

        def fileno(self):
            return self.source.fileno()

        def readinto(self, buffer):
            self.blocks.append((id(buffer.obj), len(buffer)))
            if self.cancel is not None:
                self.cancel.set()
            return self.source.readinto(buffer)

    with path.open("rb") as file:
        captured = CapturedFile(file)
        metadata = os.fstat(captured.fileno())
        assert (
            _file_digest(captured, metadata) == hashlib.sha256(body).hexdigest()
        )
        assert len({buffer_id for buffer_id, _ in captured.blocks}) == 1
        assert [width for _, width in captured.blocks] == [
            CHUNK_BYTES,
            CHUNK_BYTES,
            len(body) - 2 * CHUNK_BYTES,
        ]

        file.seek(0)
        cancel = Event()
        stopped = CapturedFile(file, cancel)
        with pytest.raises(ShardPublicationCancelled):
            _file_digest(stopped, metadata, cancel)
        assert len(stopped.blocks) == 1
