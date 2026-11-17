import hashlib
import os
import subprocess
import sys
import threading

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    import_safetensors,
    import_safetensors_stream,
)
from torcharchive.safetensors_io import _read_header
from test_archive_nonseekable import _BlockingInput


@pytest.fixture
def safetensors_frame(tmp_path):
    official = pytest.importorskip("safetensors.torch")
    source = tmp_path / "source.safetensors"
    values = {
        "middle": torch.arange(11, dtype=torch.float32),
        "end": torch.arange(30, dtype=torch.int16),
        "unused": torch.arange((1 << 20) + 17, dtype=torch.uint8),
    }
    official.save_file(values, source, metadata={"producer": "tensor fixtures"})
    wire = source.read_bytes()
    with source.open("rb") as file:
        records, _, base, header = _read_header(
            file, len(wire), include_sha256=True
        )
    order = [
        name
        for name, record in sorted(
            records.items(), key=lambda item: item[1].start
        )
    ]
    return source, wire, values, records, base, header, order


def test_official_safetensors_stream_converts_a_selection_over_a_real_pipe(
    tmp_path, safetensors_frame
):
    _, wire, values, records, base, header, order = safetensors_frame
    selected = [name for name in order if name != "unused"]
    digests = {
        name: hashlib.sha256(
            wire[base + records[name].start : base + records[name].end]
        ).hexdigest()
        for name in selected
    }
    read_end, write_end = os.pipe()
    marker = b"following record"
    failures = []

    def send():
        try:
            with os.fdopen(write_end, "wb") as output:
                for offset in range(0, len(wire), 3793):
                    output.write(wire[offset : offset + 3793])
                output.write(marker)
        except OSError as error:
            failures.append(error)

    transfer = threading.Thread(target=send)
    transfer.start()
    destination = tmp_path / "native.tza"
    try:
        with os.fdopen(read_end, "rb", buffering=0) as source:
            assert not source.seekable()
            result = import_safetensors_stream(
                source,
                destination,
                length=len(wire),
                names=reversed(selected),
                expected_header_sha256=header,
                tensor_sha256=digests,
                chunk_bytes=65536,
                compression="zlib",
            )
            assert source.read(len(marker)) == marker and result == destination
    finally:
        transfer.join(timeout=5)
    assert not transfer.is_alive() and not failures
    with ArchiveReader(destination) as restored:
        assert list(restored) == selected
        for name in selected:
            assert restored[name].equal(values[name])
            assert restored.info(name).sha256 == digests[name]
        assert restored.state_metadata["__torcharchive_safetensors__"][
            "strings"
        ] == {"producer": "tensor fixtures"}


def test_safetensors_stream_rejects_truncation_and_wrong_digest_without_publication(
    tmp_path, safetensors_frame
):
    _, wire, _, records, base, _, order = safetensors_frame
    destination = tmp_path / "model.tza"
    destination.write_bytes(b"previous model")
    name = order[-1]
    start, stop = records[name].start, records[name].end
    correct = hashlib.sha256(wire[base + start : base + stop]).hexdigest()
    short = _BlockingInput(wire[:-1])
    with pytest.raises(ArchiveError, match="Truncated Safetensors payload"):
        import_safetensors_stream(
            short,
            destination,
            length=len(wire),
            names=[name],
            tensor_sha256={name: correct},
            close_stream=True,
        )
    assert short.closed and destination.read_bytes() == b"previous model"
    with pytest.raises(IntegrityError, match="SHA-256 verification failed"):
        import_safetensors_stream(
            _BlockingInput(wire),
            destination,
            length=len(wire),
            names=[name],
            tensor_sha256={name: "0" * 64},
        )
    assert destination.read_bytes() == b"previous model"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_safetensors_stream_checks_header_limits_pins_and_output_alias_before_transfer(
    tmp_path, safetensors_frame
):
    path, wire, _, _, base, _, _ = safetensors_frame
    destination = tmp_path / "native.tza"
    over = _BlockingInput(wire)
    with pytest.raises(ArchiveError, match="headers exceed their size limit"):
        import_safetensors_stream(
            over, destination, length=len(wire), max_header_bytes=base - 1
        )
    assert over.position == 8 and not destination.exists()

    wrong = _BlockingInput(wire)
    with pytest.raises(IntegrityError, match="header SHA-256"):
        import_safetensors_stream(
            wrong,
            destination,
            length=len(wire),
            expected_header_sha256="0" * 64,
        )
    assert wrong.position == base and not destination.exists()

    with path.open("rb") as direct:
        with pytest.raises(ValueError, match="separate files"):
            import_safetensors_stream(direct, path, length=len(wire))
        assert direct.tell() == 0
    assert path.read_bytes() == wire


def test_unknown_safetensors_stream_length_checks_declared_size_and_eof(
    tmp_path, safetensors_frame
):
    _, wire, values, _, base, _, _ = safetensors_frame
    destination = tmp_path / "output.tza"
    oversized = _BlockingInput(wire)
    with pytest.raises(ArchiveError, match="declares a payload beyond"):
        import_safetensors_stream(
            oversized, destination, max_archive_bytes=len(wire) - 1
        )
    assert oversized.position == base and not destination.exists()
    short_frame = _BlockingInput(wire)
    with pytest.raises(ArchiveError, match="frame is too short"):
        import_safetensors_stream(
            short_frame, destination, length=5, max_archive_bytes=len(wire)
        )
    assert short_frame.position == 0

    unknown = _BlockingInput(wire)
    import_safetensors_stream(
        unknown, destination, max_archive_bytes=len(wire), names=["middle"]
    )
    assert unknown.position == len(wire) and unknown.requested[-1] == 1
    with ArchiveReader(destination) as restored:
        assert list(restored) == ["middle"]
        assert restored["middle"].equal(values["middle"])

    incumbent = destination.read_bytes()
    trailing = _BlockingInput(wire + b"outside the file")
    with pytest.raises(IntegrityError, match="Trailing bytes"):
        import_safetensors_stream(
            trailing, destination, max_archive_bytes=len(wire)
        )
    assert trailing.position == len(wire) + 1
    assert destination.read_bytes() == incumbent


def test_cli_import_safetensors_uses_bounded_stdin_and_trusted_header(
    tmp_path, safetensors_frame
):
    _, wire, values, records, base, header, _ = safetensors_frame
    record = records["middle"]
    expected = hashlib.sha256(
        wire[base + record.start : base + record.end]
    ).hexdigest()
    output = tmp_path / "native.tza"
    command = [
        sys.executable,
        "-m",
        "torcharchive",
        "import-safetensors",
        "-",
        str(output),
        "middle",
    ]
    output.write_bytes(b"prior archive")
    failed = subprocess.run(
        [*command, "--max-stream-bytes", str(len(wire) - 1)],
        input=wire,
        capture_output=True,
        timeout=15,
    )
    assert failed.returncode == 1 and b"stream byte limit" in failed.stderr
    assert output.read_bytes() == b"prior archive"
    subprocess.run(
        [
            *command,
            "--stream-bytes",
            str(len(wire)),
            "--header-sha256",
            header,
            "--tensor-sha256",
            "middle",
            expected,
        ],
        input=wire + b"next frame",
        capture_output=True,
        check=True,
        timeout=15,
    )
    with ArchiveReader(output) as archive:
        assert list(archive) == ["middle"]
        assert archive["middle"].equal(values["middle"])


def test_local_import_checks_trusted_header_and_only_selected_payloads(
    tmp_path, safetensors_frame
):
    source, wire, values, records, base, header, _ = safetensors_frame
    target = tmp_path / "native.tza"
    digests = {
        name: hashlib.sha256(
            wire[base + record.start : base + record.end]
        ).hexdigest()
        for name, record in records.items()
    }
    import_safetensors(
        source,
        target,
        names=["end"],
        expected_header_sha256=header,
        tensor_sha256={"end": digests["end"]},
    )
    incumbent = target.read_bytes()
    changed = bytearray(wire)
    changed[base + records["end"].end - 1] ^= 1
    source.write_bytes(changed)
    with pytest.raises(IntegrityError, match="Tensor 'end' SHA-256"):
        import_safetensors(
            source,
            target,
            names=["end"],
            expected_header_sha256=header,
            tensor_sha256=digests,
        )
    assert target.read_bytes() == incumbent
    with pytest.raises(IntegrityError, match="header SHA-256"):
        import_safetensors(
            source, target, names=["middle"], expected_header_sha256="0" * 64
        )
    assert target.read_bytes() == incumbent
    with pytest.raises(IntegrityError, match="missing for 'middle'"):
        import_safetensors(source, target, names=["middle"], tensor_sha256={})
    assert target.read_bytes() == incumbent
    import_safetensors(
        source,
        target,
        names=["middle"],
        expected_header_sha256=header,
        tensor_sha256={"middle": digests["middle"]},
    )
    with ArchiveReader(target) as reader:
        assert list(reader) == ["middle"]
        assert reader["middle"].equal(values["middle"])


def test_local_cli_accepts_payload_pins_and_rejects_duplicates(
    tmp_path, safetensors_frame
):
    from torcharchive.cli import main

    source, wire, values, records, base, header, _ = safetensors_frame
    record = records["middle"]
    digest = hashlib.sha256(
        wire[base + record.start : base + record.end]
    ).hexdigest()
    output = tmp_path / "checked.tza"
    command = [
        "import-safetensors",
        str(source),
        str(output),
        "middle",
        "--header-sha256",
        header,
        "--tensor-sha256",
        "middle",
        digest,
    ]
    main(command)
    before = output.read_bytes()
    with pytest.raises(SystemExit, match="1"):
        main([*command, "--tensor-sha256", "middle", digest])
    assert output.read_bytes() == before
    with ArchiveReader(output) as archive:
        assert archive["middle"].equal(values["middle"])


@pytest.mark.parametrize("codec", ["raw", "zlib"])
def test_safetensors_stream_reuses_one_payload_buffer_across_selected_and_skipped_tensors(
    tmp_path, safetensors_frame, codec
):
    import io

    path, wire, values, _, base, header, order = safetensors_frame

    class SmallReadInto(io.BytesIO):
        def __init__(self, data):
            super().__init__(data)
            self.payload_reads = []
            self.byte_reads = []

        def read(self, size):
            self.byte_reads.append(self.tell())
            return super().read(size)

        def readinto(self, block):
            self.payload_reads.append((id(block.obj), len(block)))
            return super().readinto(block[:8191])

    output, direct = tmp_path / "streamed.tza", tmp_path / "regular.tza"
    selected = tuple(name for name in order if name != "middle")
    reader = SmallReadInto(wire + b"next-frame")
    import_safetensors_stream(
        reader,
        output,
        length=len(wire),
        names=selected,
        chunk_bytes=32768,
        compression=codec,
        expected_header_sha256=header,
    )
    assert len(reader.payload_reads) > 125
    assert max(size for _, size in reader.payload_reads) == 32768
    assert len({address for address, _ in reader.payload_reads}) == 1
    assert max(reader.byte_reads) < base
    assert reader.read(10) == b"next-frame"
    import_safetensors(
        path, direct, names=selected, compression=codec, chunk_bytes=32768
    )
    assert direct.read_bytes() == output.read_bytes()
    with ArchiveReader(output) as archive:
        assert all(archive[name].equal(values[name]) for name in selected)


def test_safetensors_readinto_rejects_midstream_invalid_count_without_publishing(
    tmp_path, safetensors_frame
):
    import io

    _, data, _, _, _, _, _ = safetensors_frame
    target = tmp_path / "archive.tza"
    target.write_bytes(b"previous archive")

    class Interrupted(io.BytesIO):
        calls = 0

        def readinto(self, block):
            self.calls += 1
            if self.calls == 4:
                return None
            return super().readinto(block)

    source = Interrupted(data)
    with pytest.raises(ArchiveError, match="invalid read count"):
        import_safetensors_stream(
            source,
            target,
            length=len(data),
            chunk_bytes=4096,
            close_stream=True,
        )
    assert target.read_bytes() == b"previous archive" and source.closed
