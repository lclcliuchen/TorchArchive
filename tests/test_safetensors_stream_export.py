import io
import os
import struct
import subprocess
import sys
import threading

import pytest
import torch

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    export_safetensors,
    export_safetensors_stream,
)
from torcharchive.archive import save_state_dict


def test_safetensors_pipe_output_matches_the_official_reader_and_local_export(
    tmp_path,
):
    official = pytest.importorskip("safetensors.torch")
    source, standard, drained = (
        tmp_path / name
        for name in (
            "source.tza",
            "standard.safetensors",
            "drained.safetensors",
        )
    )
    weights = torch.arange((1 << 20) // 4 + 7, dtype=torch.float32)
    state = {
        "large": weights,
        "scalar": torch.tensor(7),
        "skipped": torch.arange(43),
    }
    save_state_dict(state, source, compression="zlib")
    names = ("scalar", "large")
    export_safetensors(source, standard, names=names)
    with ArchiveReader(source) as archive:
        anchor = archive.index_sha256
    read_end, write_end = os.pipe()
    lengths = []
    errors = []

    def send():
        try:
            with os.fdopen(write_end, "wb", buffering=0) as outbound:
                result = export_safetensors_stream(
                    source,
                    outbound,
                    names=names,
                    expected_index_sha256=anchor,
                )
                assert not outbound.closed and not outbound.seekable()
                lengths.append(result)
        except BaseException as error:
            errors.append(error)

    sender = threading.Thread(target=send)
    sender.start()
    try:
        with os.fdopen(read_end, "rb") as inbound, drained.open("wb") as target:
            for block in iter(lambda: inbound.read(32768), b""):
                target.write(block)
    finally:
        sender.join(timeout=5)
    assert not sender.is_alive() and not errors
    assert lengths == [standard.stat().st_size]
    assert drained.read_bytes() == standard.read_bytes()
    reopened = official.load_file(drained)
    assert reopened.keys() == set(names)
    assert all(reopened[name].equal(state[name]) for name in names)


def test_encrypted_safetensors_stream_handles_a_short_writer(tmp_path):
    official = pytest.importorskip("safetensors.torch")
    pytest.importorskip("cryptography")

    class ShortWriter(io.BytesIO):
        def write(self, data):
            return super().write(data[: min(len(data), 7)])

    source = tmp_path / "model.tze"
    value = torch.tensor([1.25, -3, 8.5], dtype=torch.bfloat16)
    key = bytes(range(32))
    save_state_dict({"weight": value}, source, encryption_key=key)
    output = ShortWriter()
    with pytest.raises(ValueError, match="plaintext_output=True"):
        export_safetensors_stream(source, output, source_encryption_key=key)
    assert output.getvalue() == b""
    count = export_safetensors_stream(
        source,
        output,
        source_encryption_key=key,
        plaintext_output=True,
        chunk_bytes=2,
    )
    result = output.getvalue()
    assert not output.closed and len(result) == count
    assert official.load(result)["weight"].equal(value)


def test_safetensors_stream_checks_archive_integrity_before_writing_header(
    tmp_path,
):
    source = tmp_path / "model.tza"
    save_state_dict(
        {"first": torch.arange(20), "last": torch.arange(31)}, source
    )
    with ArchiveReader(source) as archive:
        offset = archive.info("last").offset
    with source.open("r+b") as file:
        file.seek(offset)
        before = file.read(1)
        file.seek(offset)
        file.write(bytes([before[0] ^ 1]))
    output = io.BytesIO(b"prior output")
    output.seek(0, io.SEEK_END)
    with pytest.raises(IntegrityError, match="last.*SHA-256"):
        export_safetensors_stream(source, output)
    assert output.getvalue() == b"prior output"


def test_safetensors_stream_rechecks_source_before_emitting_payload(tmp_path):
    source = tmp_path / "model.tza"
    save_state_dict({"weight": torch.arange(20)}, source)
    with ArchiveReader(source) as archive:
        offset = archive.info("weight").offset

    class ChangingOutput(io.BytesIO):
        def write(self, data):
            if self.tell() == 0:
                with source.open("r+b") as file:
                    file.seek(offset)
                    original = file.read(1)
                    file.seek(offset)
                    file.write(bytes([original[0] ^ 1]))
            return super().write(data)

    output = ChangingOutput()
    with pytest.raises(IntegrityError, match="changed during conversion"):
        export_safetensors_stream(source, output)
    actual = output.getvalue()
    (header_length,) = struct.unpack_from("<Q", actual)
    assert len(actual) == 8 + header_length


def test_safetensors_stdout_cli_exports_exact_wire_bytes_and_checks_source_pin(
    tmp_path,
):
    official = pytest.importorskip("safetensors.torch")
    source, output = tmp_path / "source.tza", tmp_path / "expected.safetensors"
    value = torch.arange(28, dtype=torch.int32).reshape(4, 7)
    save_state_dict({"weight": value, "skip": torch.ones(67)}, source)
    with ArchiveReader(source) as archive:
        anchor = archive.index_sha256
    command = [
        sys.executable,
        "-m",
        "torcharchive",
        "export-safetensors",
        str(source),
    ]
    bad = subprocess.run(
        [*command, "-", "weight", "--expected-index-sha256", "0" * 64],
        capture_output=True,
        timeout=15,
    )
    assert bad.returncode == 1 and bad.stdout == b""
    assert b"trusted SHA-256" in bad.stderr
    actual = subprocess.check_output(
        [*command, "-", "weight", "--expected-index-sha256", anchor], timeout=15
    )
    subprocess.run(
        [*command, str(output), "weight", "--expected-index-sha256", anchor],
        check=True,
        timeout=15,
    )
    assert actual == output.read_bytes()
    selected = official.load(actual)
    assert list(selected) == ["weight"] and selected["weight"].equal(value)


def test_safetensors_stream_rejects_buffered_output_sharing_source_inode(
    tmp_path,
):
    source = tmp_path / "model.tza"
    target = tmp_path / "source-alias.tza"
    save_state_dict({"weight": torch.arange(20)}, source)
    original = source.read_bytes()
    target.hardlink_to(source)
    with target.open("ab") as output:
        with pytest.raises(ValueError, match="must be separate files"):
            export_safetensors_stream(source, output)
        assert output.tell() == len(original) and not output.closed
    assert source.read_bytes() == original


def test_open_encrypted_embedded_reader_stays_open_and_rejects_peer_destination(
    tmp_path,
):
    official = pytest.importorskip("safetensors.torch")
    pytest.importorskip("cryptography")
    from torcharchive import ArchiveWriter

    source = tmp_path / "container.bin"
    prefix = b"outer data"
    key = bytes(range(32))
    values = torch.arange(64, dtype=torch.int16)
    with source.open("wb") as file:
        file.write(prefix)
        with ArchiveWriter.append_to(file, encryption_key=key) as writer:
            writer.add("a", values)
    path = tmp_path / "output.safetensors"
    with (
        source.open("rb") as file,
        ArchiveReader.from_file(
            file, offset=len(prefix), encryption_key=key
        ) as reader,
    ):
        baseline = source.read_bytes()
        with pytest.raises(ValueError, match="plaintext_output=True"):
            export_safetensors(reader, path)
        with pytest.raises(IntegrityError, match="trusted SHA-256"):
            export_safetensors_stream(
                reader,
                io.BytesIO(),
                plaintext_output=True,
                expected_index_sha256="0" * 64,
            )
        with pytest.raises(ValueError, match="must be separate files"):
            export_safetensors(reader, source, plaintext_output=True)
        with source.open("ab") as sink:
            with pytest.raises(ValueError, match="must be separate files"):
                export_safetensors_stream(reader, sink, plaintext_output=True)
        count = export_safetensors_stream(
            reader,
            output := io.BytesIO(),
            names="a",
            plaintext_output=True,
            expected_index_sha256=reader.index_sha256.upper(),
        )
        export_safetensors(reader, path, names="a", plaintext_output=True)
        assert count == len(output.getvalue()) and not output.closed
        assert output.getvalue() == path.read_bytes()
        assert official.load_file(path)["a"].equal(values)
        assert reader["a"].equal(values) and not file.closed
        assert source.read_bytes() == baseline


def test_one_pass_export_never_completes_a_frame_after_a_final_chunk_digest_failure(
    tmp_path,
):
    safe = pytest.importorskip("safetensors")
    official = pytest.importorskip("safetensors.torch")
    source = tmp_path / "source.tza"
    expected = torch.arange((1 << 20) + 41, dtype=torch.uint8)
    save_state_dict({"weight": expected}, source)
    good = io.BytesIO()
    export_safetensors_stream(source, good, preverify=False)
    wire = good.getvalue()
    assert official.load(wire)["weight"].equal(expected)
    with ArchiveReader(source) as archive:
        body = archive.info("weight")
    with source.open("r+b") as edit:
        edit.seek(body.offset + body.nbytes - 1)
        old = edit.read(1)
        edit.seek(body.offset + body.nbytes - 1)
        edit.write(bytes([old[0] ^ 1]))
    interrupted = io.BytesIO()
    with pytest.raises(IntegrityError, match="weight.*SHA-256"):
        export_safetensors_stream(source, interrupted, preverify=False)
    assert interrupted.getvalue() == wire[:-41]
    with pytest.raises(safe.SafetensorError):
        official.load(interrupted.getvalue())


def test_one_pass_export_checks_empty_tensor_before_writing_anything(tmp_path):
    import hashlib

    from torcharchive.format import FOOTER

    source = tmp_path / "empty.tza"
    save_state_dict({"empty": torch.empty((0, 17), dtype=torch.int32)}, source)
    good = source.read_bytes()
    magic, start, count, _ = FOOTER.unpack_from(good, len(good) - FOOTER.size)
    changed = good[start : start + count].replace(
        hashlib.sha256().hexdigest().encode("ascii"), b"0" * 64
    )
    source.write_bytes(
        good[:start]
        + changed
        + FOOTER.pack(magic, start, count, hashlib.sha256(changed).digest())
    )
    output = io.BytesIO()
    with pytest.raises(IntegrityError, match="empty.*SHA-256"):
        export_safetensors_stream(source, output, preverify=False)
    assert not output.getvalue()


def test_cli_single_pass_stdout_writes_an_incomplete_frame_on_corrupt_source(
    tmp_path,
):
    safe = pytest.importorskip("safetensors")
    official = pytest.importorskip("safetensors.torch")
    source = tmp_path / "model.tza"
    value = torch.arange((1 << 20) + 57, dtype=torch.int8)
    save_state_dict({"weight": value}, source)
    command = [
        sys.executable,
        "-m",
        "torcharchive",
        "export-safetensors",
        str(source),
    ]
    wire = subprocess.check_output(
        [*command, "-", "weight", "--single-pass"], timeout=15
    )
    assert official.load(wire)["weight"].equal(value)

    with ArchiveReader(source) as reader:
        position = reader.info("weight").offset + value.nbytes - 1
    with source.open("r+b") as changed:
        changed.seek(position)
        original = changed.read(1)
        changed.seek(position)
        changed.write(bytes([original[0] ^ 1]))
    bad = subprocess.run(
        [*command, "-", "--single-pass"], capture_output=True, timeout=15
    )
    assert (
        bad.returncode == 1
        and b"weight" in bad.stderr
        and b"SHA-256" in bad.stderr
    )
    assert bad.stdout == wire[:-57]
    with pytest.raises(safe.SafetensorError):
        official.load(bad.stdout)
    normal = subprocess.run([*command, "-"], capture_output=True, timeout=15)
    assert normal.returncode == 1 and normal.stdout == b""

    target = tmp_path / "old.safetensors"
    target.write_bytes(wire)
    invalid = subprocess.run(
        [*command, str(target), "--single-pass"],
        capture_output=True,
        timeout=15,
    )
    assert invalid.returncode == 1 and b"requires" in invalid.stderr
    assert target.read_bytes() == wire
