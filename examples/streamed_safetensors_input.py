"""Exchange selected official Safetensors values across binary pipes."""

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import torch
from safetensors.torch import load, save_file

from torcharchive import (
    ArchiveReader,
    export_safetensors_stream,
    import_safetensors_stream,
)


def main():
    torch.set_num_threads(1)
    expected = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    name = "encoder.weight"
    with TemporaryDirectory(prefix="torcharchive-safetensors-pipe-") as directory:
        directory = Path(directory)
        source, output = (
            directory / "model.safetensors",
            directory / "model.tza",
        )
        save_file(
            {
                name: expected,
                "unused": torch.arange(1 << 18, dtype=torch.int32),
            },
            source,
        )
        with source.open("rb") as file:
            prefix = file.read(8)
            (size,) = struct.unpack("<Q", prefix)
            header = file.read(size)
            start, stop = json.loads(header)[name]["data_offsets"]
            file.seek(8 + size + start)
            selected_digest = hashlib.sha256(
                file.read(stop - start)
            ).hexdigest()
        wire_size = source.stat().st_size
        errors = []
        read_end, write_end = os.pipe()

        def send():
            try:
                with (
                    os.fdopen(write_end, "wb") as target,
                    source.open("rb") as wire,
                ):
                    shutil.copyfileobj(wire, target, length=32768)
            except OSError as error:
                errors.append(error)

        sender = Thread(target=send)
        sender.start()
        try:
            with os.fdopen(read_end, "rb", buffering=0) as pipe:
                assert not pipe.seekable()
                import_safetensors_stream(
                    pipe,
                    output,
                    length=wire_size,
                    names=[name],
                    expected_header_sha256=hashlib.sha256(
                        prefix + header
                    ).hexdigest(),
                    tensor_sha256={name: selected_digest},
                )
        finally:
            sender.join(timeout=5)
        assert not sender.is_alive()
        if errors:
            raise errors[0]
        with ArchiveReader(output) as restored:
            assert list(restored) == [name]
            assert restored[name].equal(expected)
            assert restored.info(name).sha256 == selected_digest

            read_end, write_end = os.pipe()
            emitted_sizes = []

            def emit():
                try:
                    with os.fdopen(write_end, "wb", buffering=0) as target:
                        emitted_sizes.append(
                            export_safetensors_stream(
                                restored,
                                target,
                                expected_index_sha256=restored.index_sha256,
                                preverify=False,
                            )
                        )
                except Exception as error:
                    errors.append(error)

            sender = Thread(target=emit)
            sender.start()
            try:
                with os.fdopen(read_end, "rb") as pipe:
                    wire = pipe.read()
            finally:
                sender.join(timeout=5)
            assert not sender.is_alive()
            if errors:
                raise errors[0]
            assert emitted_sizes == [len(wire)]
            assert restored[name].equal(expected)
        checked = load(wire)
        assert list(checked) == [name] and checked[name].equal(expected)
        print(
            json.dumps(
                {
                    "source_frame_bytes": wire_size,
                    "selected_payload_bytes": expected.nbytes,
                    "native_archive_bytes": output.stat().st_size,
                    "exported_frame_bytes": len(wire),
                    "single_pass_stream": True,
                    "selected_values_and_digest_match": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
