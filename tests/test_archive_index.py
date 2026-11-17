import hashlib

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    export_archive_index,
    save_state_dict,
)
from torcharchive.format import FOOTER, HEADER


@pytest.mark.parametrize("codec", ["raw", "zlib"])
def test_index_export_copies_exact_checked_native_trailer_without_reading_payload(
    tmp_path, monkeypatch, codec
):
    from torcharchive import archive_index

    checkpoint, exported = tmp_path / "source.tza", tmp_path / "known.index"
    save_state_dict(
        {"large": torch.arange(1 << 20), "small": torch.ones(7)},
        checkpoint,
        compression=codec,
    )
    original = checkpoint.read_bytes()
    _, start, size, digest = FOOTER.unpack_from(
        original, len(original) - FOOTER.size
    )
    calls = []
    ordinary = archive_index._regular_file

    class TracedFile:
        def __init__(self, file):
            self.file = file

        def read(self, count):
            calls.append((self.file.tell(), count))
            return self.file.read(count)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.file.close()

        def __getattr__(self, attr):
            return getattr(self.file, attr)

    def open_archive(*args, **kwargs):
        file, stat_result = ordinary(*args, **kwargs)
        return TracedFile(file), stat_result

    monkeypatch.setattr(archive_index, "_regular_file", open_archive)
    assert export_archive_index(checkpoint, exported) == digest.hex()
    assert exported.read_bytes() == original[start:]
    assert calls == [
        (0, HEADER.size),
        (len(original) - FOOTER.size, FOOTER.size),
        (start, size),
    ]
    with ArchiveReader(checkpoint) as reader:
        assert reader.index_sha256 == digest.hex()
    assert (
        hashlib.sha256(exported.read_bytes()[: -FOOTER.size]).digest() == digest
    )


def test_index_export_preserves_previous_output_on_bad_fingerprint_or_mutation(
    tmp_path,
):
    checkpoint, exported = tmp_path / "source.tza", tmp_path / "known.index"
    save_state_dict({"small": torch.arange(14)}, checkpoint)
    expected = export_archive_index(checkpoint, exported)
    previous = exported.read_bytes()
    with pytest.raises(IntegrityError, match="trusted SHA-256"):
        export_archive_index(
            checkpoint, exported, expected_index_sha256="0" * 64
        )
    with pytest.raises(ArchiveError, match="configured"):
        export_archive_index(checkpoint, exported, max_index_bytes=3)
    assert exported.read_bytes() == previous
    data = bytearray(checkpoint.read_bytes())
    data[-FOOTER.size - 1] ^= 1
    checkpoint.write_bytes(data)
    with pytest.raises(IntegrityError, match="index SHA-256"):
        export_archive_index(
            checkpoint, exported, expected_index_sha256=expected
        )
    assert exported.read_bytes() == previous


@pytest.mark.parametrize("codec", ["raw", "zlib", "mixed"])
@pytest.mark.parametrize("output_codec", ["zlib", "preserve"])
def test_pinned_index_repacks_a_forward_frame_without_input_spool(
    tmp_path, monkeypatch, codec, output_codec
):
    import os
    from threading import Thread

    from torcharchive import ArchiveWriter, repack_archive, repack_archive_stream

    source, snapshot, destination, control = (
        tmp_path / name
        for name in ("data.tza", "data.index", "streamed.tza", "direct.tza")
    )
    state = {
        "first": torch.arange(101, dtype=torch.int32),
        "skip": torch.arange((1 << 20) + 121, dtype=torch.uint8),
        "last": torch.arange(128, dtype=torch.float64).reshape(8, 16),
    }
    with ArchiveWriter(
        source,
        compression="raw" if codec == "mixed" else codec,
        state_metadata={"layer": {"version": 4}},
    ) as writer:
        for name, value in state.items():
            compression = (
                "zlib" if codec == "mixed" and name == "last" else None
            )
            writer.add(name, value, compression=compression)
    anchor = export_archive_index(source, snapshot)
    repack_archive(
        source, control, names=["first", "last"], compression=output_codec
    )
    wire = source.read_bytes()
    following = b"next record"
    in_descriptor, out_descriptor = os.pipe()
    errors = []

    def send():
        try:
            with os.fdopen(out_descriptor, "wb") as output:
                output.write(wire)
                output.write(following)
        except OSError as error:
            errors.append(error)

    def unexpected_spool(*args, **kwargs):
        pytest.fail("the selective forward reader staged the complete input")

    emitter = Thread(target=send)
    emitter.start()
    try:
        with os.fdopen(in_descriptor, "rb") as pipe:
            assert not pipe.seekable()
            with monkeypatch.context() as patch:
                patch.setattr(
                    "torcharchive.archive.tempfile.TemporaryFile",
                    unexpected_spool,
                )
                result = repack_archive_stream(
                    pipe,
                    snapshot,
                    destination,
                    names=("last", "first"),
                    expected_index_sha256=anchor,
                    expected_archive_sha256=hashlib.sha256(wire).hexdigest(),
                    max_archive_bytes=len(wire),
                    compression=output_codec,
                )
            assert result == destination and not pipe.closed
            assert pipe.read(len(following)) == following
    finally:
        emitter.join(timeout=5)
    assert not emitter.is_alive() and not errors
    assert result.read_bytes() == control.read_bytes()
    with ArchiveReader(result) as archive:
        assert list(archive) == ["first", "last"]
        assert archive.state_metadata == {"layer": {"version": 4}}
        assert all(archive[name].equal(state[name]) for name in archive)


@pytest.mark.parametrize("compression", ["raw", "preserve"])
def test_forward_repack_preflights_the_snapshot_and_preserves_output_on_bad_wire(
    tmp_path,
    compression,
):
    import io

    from torcharchive import repack_archive_stream

    source, snapshot, target = (
        tmp_path / name
        for name in ("source.tza", "source.index", "selected.tza")
    )
    save_state_dict(
        {"pick": torch.arange(101), "skip": torch.arange(403)}, source
    )
    trusted = export_archive_index(source, snapshot)
    actual = source.read_bytes()
    with ArchiveReader(source) as archive:
        chosen, skipped = archive.info("pick"), archive.info("skip")
    expected_wire = hashlib.sha256(actual).hexdigest()
    options = {
        "expected_index_sha256": trusted,
        "names": "pick",
        "compression": compression,
    }
    target.write_bytes(b"keep prior output")
    prior = target.read_bytes()
    for switches, reason in (
        ({"expected_index_sha256": "0" * 64}, "trusted SHA-256"),
        ({"names": ["unknown"]}, "unknown"),
        ({"max_archive_bytes": len(actual) - 1}, "byte limit"),
        ({"compression": "typo"}, "Compression must be"),
    ):
        stream = io.BytesIO(actual)
        with pytest.raises((ValueError, KeyError), match=reason):
            repack_archive_stream(
                stream, snapshot, target, **{**options, **switches}
            )
        assert stream.tell() == 0 and target.read_bytes() == prior

    for position, error in (
        (chosen.offset + chosen.nbytes - 1, "pick.*SHA-256"),
        (len(actual) - 1, "footer differs"),
        (len(actual) - FOOTER.size - 1, "index differs"),
    ):
        changed = bytearray(actual)
        changed[position] ^= 1
        with pytest.raises(IntegrityError, match=error):
            repack_archive_stream(
                io.BytesIO(changed), snapshot, target, **options
            )
        assert target.read_bytes() == prior

    truncated = io.BytesIO(actual[:-11])
    with pytest.raises(
        ArchiveError, match="Truncated native archive stream footer"
    ):
        repack_archive_stream(
            truncated, snapshot, target, close_stream=True, **options
        )
    assert truncated.closed and target.read_bytes() == prior

    changed = bytearray(actual)
    changed[skipped.offset] ^= 1
    with pytest.raises(IntegrityError, match="Archive stream SHA-256"):
        repack_archive_stream(
            io.BytesIO(changed),
            snapshot,
            target,
            expected_archive_sha256=expected_wire,
            **options,
        )
    assert target.read_bytes() == prior
    repack_archive_stream(io.BytesIO(changed), snapshot, target, **options)
    with ArchiveReader(target) as archive:
        assert list(archive) == ["pick"] and archive["pick"].equal(
            torch.arange(101)
        )


def test_repack_checked_native_stream_to_a_write_only_sink_without_temporary_files(
    tmp_path,
    monkeypatch,
):
    import io

    from torcharchive import repack_archive_stream

    native, snapshot = tmp_path / "source.tza", tmp_path / "index.bin"
    state = {
        "keep": torch.arange(20, dtype=torch.int16),
        "other": torch.ones(600),
    }
    save_state_dict(state, native, compression="zlib")
    sha = export_archive_index(native, snapshot)
    payload = native.read_bytes()
    next_record = b"other wire frame"

    class Sink:
        def __init__(self):
            self.output = bytearray()

        def write(self, data):
            length = min(19, len(data))
            self.output.extend(data[:length])
            return length

    def reject_temporary(*args, **kwargs):
        pytest.fail("a forward-to-forward archive repack opened a staging file")

    target = Sink()
    source = io.BytesIO(payload + next_record)
    with monkeypatch.context() as patch:
        patch.setattr(
            "torcharchive.archive.tempfile.TemporaryFile", reject_temporary
        )
        patch.setattr(
            "torcharchive.archive.tempfile.NamedTemporaryFile", reject_temporary
        )
        assert (
            repack_archive_stream(
                source,
                snapshot,
                target,
                names="keep",
                expected_index_sha256=sha,
            )
            is target
        )
    assert source.read() == next_record
    with ArchiveReader.from_stream(
        io.BytesIO(target.output), length=len(target.output)
    ) as received:
        assert list(received) == ["keep"]
        assert received["keep"].equal(state["keep"])

    broken = bytearray(payload)
    broken[-1] ^= 1
    interrupted = Sink()
    with pytest.raises(IntegrityError, match="footer differs"):
        repack_archive_stream(
            io.BytesIO(broken),
            snapshot,
            interrupted,
            names="keep",
            expected_index_sha256=sha,
        )
    assert interrupted.output
    with pytest.raises(ArchiveError):
        ArchiveReader.from_stream(
            io.BytesIO(interrupted.output), length=len(interrupted.output)
        )


def test_forward_repack_checks_input_and_index_file_aliases_in_stream_outputs(
    tmp_path,
):
    from torcharchive import repack_archive_stream

    path, snapshot = tmp_path / "archive.tza", tmp_path / "archive.index"
    save_state_dict({"small": torch.ones(16)}, path)
    digest = export_archive_index(path, snapshot)
    prior = path.read_bytes()
    with path.open("rb") as source, path.open("ab") as target:
        with pytest.raises(ValueError, match="separate files"):
            repack_archive_stream(
                source, snapshot, target, expected_index_sha256=digest
            )
        assert source.tell() == 0
    assert path.read_bytes() == prior


def test_verify_selected_forward_frame_checks_payloads_and_keeps_the_framing_boundary(
    tmp_path, monkeypatch
):
    import io

    from torcharchive import verify_archive_stream

    path, snapshot = tmp_path / "model.tza", tmp_path / "model.index"
    save_state_dict({"part": torch.arange(17), "skip": torch.ones(127)}, path)
    expected = export_archive_index(path, snapshot)
    wire = path.read_bytes()
    marker = b"following archive"
    readable = io.BytesIO(wire + marker)

    def unexpected_scratch(*args, **kwargs):
        pytest.fail("archive verification started an input or output spool")

    monkeypatch.setattr(
        "torcharchive.archive.tempfile.TemporaryFile", unexpected_scratch
    )
    monkeypatch.setattr(
        "torcharchive.archive.tempfile.NamedTemporaryFile", unexpected_scratch
    )
    result = verify_archive_stream(
        readable,
        snapshot,
        names="part",
        expected_index_sha256=expected,
        expected_archive_sha256=hashlib.sha256(wire).hexdigest(),
    )
    assert result == 1 and readable.read() == marker

    with ArchiveReader(path) as reader:
        index = reader.info("skip").offset + 1
    damaged = wire[:index] + bytes([wire[index] ^ 1]) + wire[index + 1 :]
    assert (
        verify_archive_stream(
            io.BytesIO(damaged),
            snapshot,
            names="part",
            expected_index_sha256=expected,
        )
        == 1
    )
    with pytest.raises(IntegrityError, match="skip.*SHA-256"):
        verify_archive_stream(
            io.BytesIO(damaged), snapshot, expected_index_sha256=expected
        )


@pytest.mark.parametrize("codec", ["raw", "zlib"])
def test_native_stream_exports_safetensors_directly_without_spooling(
    tmp_path, monkeypatch, codec
):
    import io

    safe = pytest.importorskip("safetensors.torch")
    from torcharchive import export_safetensors_from_archive_stream

    native, snapshot = tmp_path / "native.tza", tmp_path / "known.index"
    values = {
        "first": torch.arange((1 << 18) + 11, dtype=torch.float32),
        "following": torch.arange(64, dtype=torch.bfloat16),
        "skipped": torch.ones(1 << 20, dtype=torch.uint8),
    }
    save_state_dict(values, native, compression=codec)
    expected = export_archive_index(native, snapshot)
    wire = native.read_bytes()
    stream = io.BytesIO(wire + b"following frame")
    output = io.BytesIO()

    def reject_spool(*args, **kwargs):
        pytest.fail("forward Safetensors stream staged either frame")

    with monkeypatch.context() as patch:
        patch.setattr("torcharchive.archive.tempfile.TemporaryFile", reject_spool)
        patch.setattr(
            "torcharchive.archive.tempfile.NamedTemporaryFile", reject_spool
        )
        size = export_safetensors_from_archive_stream(
            stream,
            snapshot,
            output,
            expected_index_sha256=expected,
            names=("following", "first"),
            expected_archive_sha256=hashlib.sha256(wire).hexdigest(),
            max_archive_bytes=len(wire),
            metadata={"source": "roundtrip"},
        )
    assert size == len(output.getvalue())
    assert stream.read() == b"following frame"
    tensors = safe.load(output.getvalue())
    assert tensors.keys() == {"first", "following"}
    assert tensors["first"].equal(values["first"])
    assert tensors["following"].equal(values["following"])


def test_forward_safetensors_holds_last_block_until_native_trailer_checks(
    tmp_path,
):
    import io

    official = pytest.importorskip("safetensors.torch")
    safe = pytest.importorskip("safetensors")
    from torcharchive import export_safetensors_from_archive_stream

    native, snapshot, dest = (
        tmp_path / name
        for name in ("source.tza", "known.index", "target.safetensors")
    )
    checkpoint = {
        "selected": torch.arange((1 << 20) + 31, dtype=torch.uint8),
        "unselected": torch.ones(24),
    }
    save_state_dict(checkpoint, native)
    expected = export_archive_index(native, snapshot)
    wire = native.read_bytes()
    options = {"names": "selected", "expected_index_sha256": expected}
    export_safetensors_from_archive_stream(
        io.BytesIO(wire), snapshot, dest, **options
    )
    valid = dest.read_bytes()
    assert official.load(valid)["selected"].equal(checkpoint["selected"])

    bad_footer = wire[:-1] + bytes([wire[-1] ^ 1])
    target = io.BytesIO()
    with pytest.raises(IntegrityError, match="footer differs"):
        export_safetensors_from_archive_stream(
            io.BytesIO(bad_footer), snapshot, target, **options
        )
    assert target.getvalue() == valid[:-31]
    with pytest.raises(safe.SafetensorError):
        official.load(target.getvalue())
    with pytest.raises(IntegrityError, match="footer differs"):
        export_safetensors_from_archive_stream(
            io.BytesIO(bad_footer), snapshot, dest, **options
        )
    assert dest.read_bytes() == valid

    empty = io.BytesIO()
    with pytest.raises(IntegrityError, match="footer differs"):
        export_safetensors_from_archive_stream(
            io.BytesIO(bad_footer),
            snapshot,
            empty,
            names=(),
            expected_index_sha256=expected,
        )
    assert not empty.getvalue()
