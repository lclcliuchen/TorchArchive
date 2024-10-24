"""Export from a native frame to a verified Safetensors pipe."""

import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import SafetensorError
from safetensors.torch import load

from tensorizer import (
    IntegrityError,
    export_archive_index,
    export_safetensors,
    export_safetensors_from_archive_stream,
    save_state_dict,
)

NAME = "decoder.weight"
FOLLOWING_RECORD = b"next application record"


@contextmanager
def source_pipe(pool, source):
    reader, writer = os.pipe()

    def send():
        with os.fdopen(writer, "wb") as sink, source.open("rb") as file:
            shutil.copyfileobj(file, sink, 1 << 16)
            sink.write(FOLLOWING_RECORD)

    producer = pool.submit(send)
    try:
        with os.fdopen(reader, "rb") as stream:
            yield stream
            assert stream.read(len(FOLLOWING_RECORD)) == FOLLOWING_RECORD
    finally:
        producer.result()


def export_over_pipes(pool, source, index, options, *, corrupt=False):
    reader, writer = os.pipe()

    def receive():
        with os.fdopen(reader, "rb") as stream:
            return stream.read()

    consumer = pool.submit(receive)
    with source_pipe(pool, source) as stream, os.fdopen(writer, "wb") as sink:
        try:
            written = export_safetensors_from_archive_stream(
                stream, index, sink, **options
            )
        except IntegrityError as error:
            assert corrupt and "footer differs" in str(error)
            written = None
        else:
            assert not corrupt
    data = consumer.result()
    if written is not None:
        assert len(data) == written
    return data


def main():
    torch.set_num_threads(1)
    weights = torch.arange(524288, dtype=torch.float32).reshape(4096, 128)
    with (
        TemporaryDirectory(prefix="tensorizer-safetensors-pipe-") as scratch,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        root = Path(scratch)
        source = root / "source.tza"
        index = root / "source.index"
        destination = root / "selected.safetensors"
        save_state_dict(
            {"optimizer.unused": torch.zeros_like(weights), NAME: weights},
            source,
        )
        anchor = export_archive_index(source, index)
        native_bytes = source.read_bytes()
        options = {
            "names": [NAME],
            "length": len(native_bytes),
            "expected_index_sha256": anchor,
            "expected_archive_sha256": hashlib.sha256(native_bytes).hexdigest(),
        }
        export_safetensors(source, destination, names=[NAME])
        regular = destination.read_bytes()
        streamed = export_over_pipes(pool, source, index, options)
        assert streamed == regular
        decoded = load(streamed)
        assert tuple(decoded) == (NAME,)
        torch.testing.assert_close(decoded[NAME], weights, atol=0, rtol=0)

        corrupt = root / "damaged-footer.tza"
        corrupt.write_bytes(native_bytes[:-1] + bytes((native_bytes[-1] ^ 1,)))
        incomplete = export_over_pipes(
            pool, corrupt, index, options, corrupt=True
        )
        assert 0 < len(incomplete) < len(regular)
        try:
            load(incomplete)
        except SafetensorError:
            pass
        else:
            raise AssertionError("Expected reader to reject incomplete frame")

        with source_pipe(pool, corrupt) as stream:
            try:
                export_safetensors_from_archive_stream(
                    stream, index, destination, **options
                )
            except IntegrityError as error:
                assert "footer differs" in str(error)
            else:
                raise AssertionError("Expected damaged footer to fail")
        assert destination.read_bytes() == regular
        print(
            json.dumps(
                {
                    "native_input_bytes": len(native_bytes),
                    "index_snapshot_bytes": index.stat().st_size,
                    "safetensors_output_bytes": len(streamed),
                    "selected_payload_bytes": weights.nbytes,
                    "safetensors_sha256": hashlib.sha256(streamed).hexdigest(),
                    "incomplete_output_bytes": len(incomplete),
                    "official_loader_rejected_short_output": True,
                    "failed_file_export_preserved_destination": True,
                    "following_input_record_retained": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
