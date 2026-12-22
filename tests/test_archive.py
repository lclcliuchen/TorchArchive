import hashlib
import json
import os
import struct
import weakref
import zlib
from collections import OrderedDict

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ArchiveWriter,
    IntegrityError,
    load_state_dict,
    repack_archive,
    save_state_dict,
)
from torcharchive.format import FOOTER, HEADER, INDEX_MAGIC


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_module_state_dict_round_trip_keeps_module_metadata(
    tmp_path, compression
):
    module = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2))
    state = module.state_dict()
    path = tmp_path / "model.tza"

    save_state_dict(state, path, compression=compression)
    restored = load_state_dict(path)

    assert list(restored) == list(state)
    assert restored._metadata == state._metadata
    destination = torch.nn.Sequential(
        torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2)
    )
    destination.load_state_dict(restored)
    for name, original in state.items():
        torch.testing.assert_close(destination.state_dict()[name], original)


def test_direct_restore_keeps_parameters_tied_weights_and_one_tensor_in_memory(
    tmp_path, monkeypatch
):
    def make_module():
        model = torch.nn.Sequential(
            torch.nn.BatchNorm2d(3), torch.nn.Conv2d(3, 4, 2)
        ).to(memory_format=torch.channels_last)
        model.register_parameter("shared_weight", model[1].weight)
        model.register_buffer("temporary", torch.zeros(1), persistent=False)
        return model

    source = make_module()
    destination = make_module()
    with torch.no_grad():
        source[0].running_mean.fill_(3)
        source[1].weight.fill_(4)
        destination.temporary.fill_(5)
    path = tmp_path / "direct.tza"
    save_state_dict(source.state_dict(), path, compression="zlib")
    original = destination.state_dict(keep_vars=True)
    real_read = ArchiveReader.read
    previous = None

    def track_materialization(reader, name, **options):
        nonlocal previous
        assert previous is None or previous() is None
        value = real_read(reader, name, **options)
        previous = weakref.ref(value)
        return value

    monkeypatch.setattr(ArchiveReader, "read", track_materialization)
    with ArchiveReader(path) as archive:
        archive.restore_module(destination)

    assert destination.shared_weight is destination[1].weight
    assert destination[1].weight.is_contiguous(
        memory_format=torch.channels_last
    )
    assert destination.temporary.item() == 5
    for name, actual in destination.state_dict(keep_vars=True).items():
        assert actual is original[name]
        torch.testing.assert_close(actual, source.state_dict()[name])


@pytest.mark.parametrize(
    ("mismatch", "message"),
    [
        ("missing", "missing.*second"),
        ("unexpected", "unexpected.*other"),
        ("shape", "expected shape"),
        ("dtype", "expected shape"),
        ("metadata", "state metadata"),
        ("limit", "materialization limit"),
        ("meta", "dense CPU tensor"),
        ("strided", "contiguous memory format"),
    ],
)
def test_direct_restore_preflight_leaves_earlier_targets_unchanged(
    tmp_path, mismatch, message
):
    module = torch.nn.Module()
    module.register_buffer("first", torch.zeros(1, dtype=torch.uint8))
    module.register_buffer("second", torch.zeros((2, 3)))
    state = OrderedDict(
        first=torch.ones(1, dtype=torch.uint8), second=torch.ones((2, 3))
    )
    if mismatch == "missing":
        del state["second"]
    elif mismatch == "unexpected":
        state["other"] = state["second"]
    elif mismatch == "shape":
        state["second"] = torch.ones((3, 2))
    elif mismatch == "dtype":
        state["second"] = state["second"].to(torch.int64)
    elif mismatch == "metadata":
        state._metadata = {"": {"version": 999}}
    elif mismatch == "meta":
        module.second = torch.empty((2, 3), device="meta")
    elif mismatch == "strided":
        module.second = torch.zeros((3, 2)).T
    path = tmp_path / "preflight.tza"
    save_state_dict(state, path)
    options = {"max_tensor_bytes": 4} if mismatch == "limit" else {}

    with ArchiveReader(path, **options) as archive:
        with pytest.raises(ArchiveError, match=message):
            archive.restore_module(module)
    assert module.first.item() == 0
    if mismatch != "meta":
        assert torch.count_nonzero(module.second).item() == 0


@pytest.mark.parametrize("offset", [0, 1])
def test_direct_restore_rejects_conflicting_shared_storage(tmp_path, offset):
    storage = torch.zeros(4)
    module = torch.nn.Module()
    module.register_buffer("first", storage[:3])
    module.register_buffer("second", storage[offset : offset + 3])
    path = tmp_path / "aliases.tza"
    save_state_dict(
        {"first": torch.ones(3), "second": torch.full((3,), 2.0)}, path
    )

    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="conflicting shared storage"):
            archive.restore_module(module)
    assert torch.count_nonzero(storage).item() == 0


def test_direct_restore_verifies_later_corruption_before_copying(tmp_path):
    module = torch.nn.Module()
    module.register_buffer("first", torch.zeros(1))
    module.register_buffer("second", torch.zeros(1))
    path = tmp_path / "corrupt.tza"
    save_state_dict({"first": torch.ones(1), "second": torch.ones(1)}, path)
    with ArchiveReader(path) as archive:
        offset = archive.info("second").offset
    with path.open("r+b") as file:
        file.seek(offset)
        file.write(b"\x01")

    with ArchiveReader(path) as archive:
        with pytest.raises(IntegrityError, match="Tensor 'second' SHA-256"):
            archive.restore_module(module)
    assert module.first.item() == 0
    assert module.second.item() == 0


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float64,
        torch.complex64,
        torch.int32,
        torch.bool,
    ],
)
def test_values_and_dtypes_round_trip_for_scalar_empty_and_strided_views(
    tmp_path, dtype
):
    matrix = torch.arange(20).reshape(4, 5).T.to(dtype=dtype)
    if matrix.is_complex():
        matrix = (matrix + 1j * matrix).conj()
    state = OrderedDict(matrix=matrix, scalar=matrix[1, 0], empty=matrix[:0])
    path = tmp_path / "layout.tza"

    save_state_dict(state, path)
    restored = load_state_dict(path)
    for key in state:
        torch.testing.assert_close(restored[key], state[key])
        assert restored[key].is_contiguous()


def test_streaming_raw_bytes_interleaves_with_a_random_read(tmp_path):
    path = tmp_path / "interleaved.tza"
    with ArchiveWriter(path) as writer:
        writer.add("a", torch.tensor([1025, 258], dtype=torch.int16))
        writer.add("b", torch.arange(6, dtype=torch.int32))
    with ArchiveReader(path) as archive:
        assert "b" in archive and "missing" not in archive
        stream = archive.iter_bytes("a", chunk_bytes=1)
        assert next(stream) == b"\x01"
        torch.testing.assert_close(
            archive["b"], torch.arange(6, dtype=torch.int32)
        )
        assert b"".join(stream) == b"\x04\x02\x01"
        assert list(archive.load_state_dict("a")) == ["a"]


def test_streaming_compression_handles_long_payloads_with_limited_chunks(
    tmp_path,
):
    source = torch.zeros(3 << 20, dtype=torch.uint8)
    path = tmp_path / "compressed.tza"
    save_state_dict({"a": source}, path, compression="zlib")
    with ArchiveReader(path, max_tensor_bytes=512) as archive:
        info = archive.info("a")
        assert info.codec == "zlib" and info.stored_nbytes < info.nbytes
        digest = hashlib.sha256()
        for chunk in archive.iter_bytes("a", chunk_bytes=65537):
            assert 0 < len(chunk) <= 65537
            digest.update(chunk)
        assert digest.hexdigest() == info.sha256
        archive.verify()
        with pytest.raises(ArchiveError, match="materialization limit"):
            archive["a"]
    with ArchiveReader(path) as archive:
        torch.testing.assert_close(archive["a"], source)


@pytest.mark.parametrize(
    ("input_codec", "output_codec"), [("raw", "zlib"), ("zlib", "raw")]
)
def test_repack_selected_tensors_without_materializing(
    tmp_path, monkeypatch, input_codec, output_codec
):
    source = tmp_path / "source.tza"
    destination = tmp_path / "destination.tza"
    payload = torch.zeros((2 << 20) + 1, dtype=torch.uint8)
    empty = torch.empty((2, 0), dtype=torch.bfloat16)
    state = OrderedDict(large=payload, empty=empty, omitted=torch.tensor(42))
    state._metadata = {"": {"version": 2}}
    save_state_dict(state, source, compression=input_codec)

    def materialize(*args, **kwargs):
        pytest.fail("Repacking must not materialize tensors")

    with monkeypatch.context() as patch:
        patch.setattr(ArchiveReader, "read", materialize)
        repack_archive(
            source,
            destination,
            names=(name for name in ("empty", "large")),
            compression=output_codec,
        )

    with ArchiveReader(destination) as result:
        assert list(result) == ["empty", "large"]
        assert result.info("large").codec == output_codec
        assert result.state_metadata == state._metadata
        result.verify()
        torch.testing.assert_close(result["large"], payload)
        torch.testing.assert_close(result["empty"], empty)


def test_repack_checks_selected_payloads_and_preserves_existing_output(
    tmp_path,
):
    source = tmp_path / "source.tza"
    destination = tmp_path / "destination.tza"
    save_state_dict({"good": torch.arange(3), "bad": torch.tensor([0])}, source)
    with ArchiveReader(source) as archive:
        offset = archive.info("bad").offset
    with source.open("r+b") as file:
        file.seek(offset)
        file.write(b"\x01")

    repack_archive(source, destination, names="good")
    previous = destination.read_bytes()
    assert list(load_state_dict(destination)) == ["good"]

    with pytest.raises(IntegrityError, match="Tensor 'bad' SHA-256"):
        repack_archive(source, destination)
    assert destination.read_bytes() == previous
    assert sorted(tmp_path.iterdir()) == [destination, source]


def test_repack_rejects_aliased_paths_and_aborts_invalid_selections(tmp_path):
    source = tmp_path / "source.tza"
    alias = tmp_path / "same-file.tza"
    destination = tmp_path / "destination.tza"
    save_state_dict({"keep": torch.arange(3)}, source)
    alias.hardlink_to(source)
    before = source.read_bytes()

    with pytest.raises(ValueError, match="separate files"):
        repack_archive(source, alias)
    with pytest.raises(KeyError, match="missing"):
        repack_archive(source, destination, names=["keep", "missing"])
    with pytest.raises(ArchiveError, match="Duplicate tensor name"):
        repack_archive(source, destination, names=["keep", "keep"])

    assert source.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [alias, source]


def _rewrite_index(path, mutate):
    content = path.read_bytes()
    magic, offset, size, _ = FOOTER.unpack_from(
        content, len(content) - FOOTER.size
    )
    data = json.loads(content[offset : offset + size])
    mutate(data)
    index = json.dumps(data).encode()
    path.write_bytes(
        content[:offset]
        + index
        + FOOTER.pack(magic, offset, len(index), hashlib.sha256(index).digest())
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda index: index["entries"].append(index["entries"][0].copy()),
            "Duplicate tensor name",
        ),
        (lambda index: index["entries"][0].update(shape=[True]), "nonnegative"),
        (
            lambda index: index["entries"][0].update(stored_nbytes=100),
            "codec or stored length",
        ),
        (
            lambda index: index["entries"][0].update(offset=0),
            "expected byte range",
        ),
        (
            lambda index: index["entries"][0].update(dtype="object"),
            "Unsupported tensor dtype",
        ),
        (
            lambda index: index["entries"][0].update(nbytes=9),
            "disagrees with shape",
        ),
    ],
)
def test_index_structure_is_checked_before_reading_any_payload(
    tmp_path, mutate, message
):
    path = tmp_path / "malformed.tza"
    save_state_dict({"a": torch.arange(2)}, path)
    _rewrite_index(path, mutate)

    with pytest.raises(ArchiveError, match=message):
        ArchiveReader(path)


def test_payload_and_index_corruption_are_distinguished(tmp_path):
    path = tmp_path / "tampered.tza"
    save_state_dict({"good": torch.arange(3), "bad": torch.arange(1)}, path)
    with ArchiveReader(path) as archive:
        bad_payload_offset = archive.info("bad").offset
    with path.open("r+b") as output:
        output.seek(bad_payload_offset)
        output.write(b"\x01")
    with ArchiveReader(path) as archive:
        torch.testing.assert_close(archive.read("good"), torch.arange(3))
        with pytest.raises(IntegrityError, match="Tensor 'bad' SHA-256"):
            archive.verify()

    contents = bytearray(path.read_bytes())
    _, index, _, _ = FOOTER.unpack_from(contents, len(contents) - FOOTER.size)
    contents[index] ^= 1
    path.write_bytes(contents)
    with pytest.raises(IntegrityError, match="index SHA-256"):
        ArchiveReader(path)


def test_truncated_compressed_stream_and_excess_output_are_rejected(tmp_path):
    path = tmp_path / "compressed-size.tza"
    # Build valid framing around an intentionally inconsistent compressed payload.
    save_state_dict({"entry": torch.tensor([1], dtype=torch.int8)}, path)
    original = path.read_bytes()
    _, offset, length, _ = FOOTER.unpack_from(
        original, len(original) - FOOTER.size
    )
    index = json.loads(original[offset : offset + length])
    for payload, message in (
        (zlib.compress(b"\x01")[:-1], "Truncated compressed data"),
        (zlib.compress(b"\x01\x02"), "exceeds its declared length"),
        (zlib.compress(b"\x01") + b"extra", "Trailing compressed data"),
    ):
        index["entries"][0].update(codec="zlib", stored_nbytes=len(payload))
        encoded = json.dumps(index).encode()
        start = HEADER.size + len(payload)
        footer = FOOTER.pack(
            INDEX_MAGIC, start, len(encoded), hashlib.sha256(encoded).digest()
        )
        path.write_bytes(original[: HEADER.size] + payload + encoded + footer)
        with ArchiveReader(path) as archive:
            with pytest.raises(ArchiveError, match=message):
                archive.verify()


def test_atomic_writer_preserves_previous_file_after_invalid_input(tmp_path):
    path = tmp_path / "model.tza"
    save_state_dict({"existing": torch.tensor([7])}, path)
    previous = path.read_bytes()

    with pytest.raises(ArchiveError, match="materialized dense"):
        save_state_dict(
            {"valid": torch.zeros(2), "invalid": torch.ones(1, device="meta")},
            path,
        )
    with ArchiveWriter(path) as writer:
        writer.add("discarded", torch.ones(1))
        writer.abort()
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
    assert list(load_state_dict(path)) == ["existing"]


def test_open_reader_keeps_a_consistent_file_snapshot_when_writer_replaces_it(
    tmp_path,
):
    path = tmp_path / "snapshot.tza"
    save_state_dict({"value": torch.tensor(1)}, path)
    with ArchiveReader(path) as previous:
        save_state_dict({"value": torch.tensor(2)}, path)
        assert previous["value"].item() == 1
    assert load_state_dict(path)["value"].item() == 2


def test_invalid_flags_and_empty_archives(tmp_path):
    path = tmp_path / "empty.tza"
    save_state_dict({}, path)
    assert not load_state_dict(path)
    with path.open("r+b") as output:
        output.seek(8, os.SEEK_SET)
        output.write(struct.pack("<I", 1))
    with pytest.raises(ArchiveError, match="supported flags"):
        ArchiveReader(path)


@pytest.mark.parametrize("compression", ["raw", "zlib"])
def test_streaming_restore_reuses_channels_last_storage_in_bounded_blocks(
    tmp_path, monkeypatch, compression
):
    from torcharchive.archive import CHUNK_BYTES

    path = tmp_path / "large-cpu.tza"
    shape = (3, 64, 64, 32)
    large = torch.arange(3 * 64 * 64 * 32, dtype=torch.float32).reshape(shape)
    expected = {"scalar": torch.tensor(44), "large": large, "tied": large}
    save_state_dict(expected, path, compression=compression)
    module = torch.nn.Module()
    module.register_buffer("scalar", torch.zeros((), dtype=torch.int64))
    target = torch.empty(shape, memory_format=torch.channels_last)
    module.register_buffer("large", target)
    module.register_buffer("tied", target)
    pointer, stride = target.data_ptr(), target.stride()
    sizes = []
    empty = torch.empty

    def capture(*args, **kwargs):
        tensor = empty(*args, **kwargs)
        sizes.append(tensor.numel() * tensor.element_size())
        return tensor

    def no_full_read(*args, **kwargs):
        pytest.fail("Streaming restore tried to read a whole tensor")

    monkeypatch.setattr(torch, "empty", capture)
    monkeypatch.setattr(ArchiveReader, "read", no_full_read)
    # Allow the scalar but reject the large tensor in materializing mode.
    with ArchiveReader(path, max_tensor_bytes=8) as reader:
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.restore_module(module)
        assert module.scalar.item() == 0
        reader.restore_module(module, streaming=True)
    assert sizes and max(sizes) <= CHUNK_BYTES < large.nbytes
    assert module.scalar.item() == 44
    assert module.large is module.tied is target
    assert target.data_ptr() == pointer and target.stride() == stride
    torch.testing.assert_close(target, large, rtol=0, atol=0)


def test_streaming_restore_verifies_every_tensor_before_first_write(tmp_path):
    path = tmp_path / "damaged.tza"
    expected = {"first": torch.ones(31), "later": torch.ones(64)}
    save_state_dict(expected, path)
    with ArchiveReader(path) as reader:
        offset = reader.info("later").offset
    with path.open("r+b") as file:
        file.seek(offset)
        file.write(b"\x01")
    module = torch.nn.Module()
    module.register_buffer("first", torch.zeros(31))
    module.register_buffer("later", torch.zeros(64))
    with ArchiveReader(path, max_tensor_bytes=1) as reader:
        with pytest.raises(IntegrityError, match="later.*SHA-256"):
            reader.restore_module(module, streaming=True)
    assert (
        torch.count_nonzero(module.first)
        == torch.count_nonzero(module.later)
        == 0
    )


def test_state_dict_selection_limit_supports_exact_bytes_and_empty_tensors(
    tmp_path, monkeypatch
):
    path = tmp_path / "selection.tza"
    first = torch.arange(11, dtype=torch.int16)
    second = torch.zeros(9, dtype=torch.float64)
    empty = torch.empty(0, 4)
    save_state_dict({"first": first, "second": second, "empty": empty}, path)

    with ArchiveReader(path) as archive:
        read = archive.read
        observed = []

        def track(name):
            observed.append(name)
            return read(name)

        monkeypatch.setattr(archive, "read", track)
        for limit in (-1, True):
            with pytest.raises(ValueError, match="nonnegative integer"):
                archive.load_state_dict(max_selection_bytes=limit)
        with pytest.raises(ArchiveError, match="requires 94 bytes"):
            archive.load_state_dict(max_selection_bytes=93)
        assert observed == []
        chosen = archive.load_state_dict(
            (name for name in ("empty", "first", "first")),
            max_selection_bytes=first.nbytes,
        )
        assert list(chosen) == observed == ["empty", "first"]
        assert chosen["first"].equal(first) and chosen["empty"].shape == (0, 4)
        zero_budget = archive.load_state_dict("empty", max_selection_bytes=0)
        assert list(zero_budget) == ["empty"]
    restored = load_state_dict(path, max_selection_bytes=94)
    assert restored["second"].equal(second)
    assert list(restored) == ["first", "second", "empty"]


@pytest.mark.parametrize("encrypted", [False, True])
def test_native_index_fingerprint_binds_the_exact_archive_revision(
    tmp_path, encrypted
):
    if encrypted:
        pytest.importorskip("cryptography")
    key = b"d" * 32 if encrypted else None
    current, older = tmp_path / "new-model", tmp_path / "older-model"
    values = {"weights": torch.arange(14, dtype=torch.float32)}
    save_state_dict(values, current, encryption_key=key)
    save_state_dict(
        {"weights": values["weights"] + 1}, older, encryption_key=key
    )

    with ArchiveReader(current, encryption_key=key) as opened:
        index_sha256 = opened.index_sha256
    if not encrypted:
        _, offset, nbytes, footer_digest = FOOTER.unpack_from(
            current.read_bytes(), current.stat().st_size - FOOTER.size
        )
        assert (
            hashlib.sha256(
                current.read_bytes()[offset : offset + nbytes]
            ).digest()
            == footer_digest
        )
        assert index_sha256 == footer_digest.hex()

    result = load_state_dict(
        current, encryption_key=key, expected_index_sha256=index_sha256.upper()
    )
    assert result["weights"].equal(values["weights"])
    with pytest.raises(ValueError, match="64-digit hexadecimal"):
        ArchiveReader(
            current,
            encryption_key=key,
            expected_index_sha256=index_sha256[:62] + "  ",
        )
    with pytest.raises(IntegrityError, match="trusted SHA-256"):
        ArchiveReader(
            older, encryption_key=key, expected_index_sha256=index_sha256
        )
