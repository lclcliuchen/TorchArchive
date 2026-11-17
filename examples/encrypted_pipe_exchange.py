"""Verify, rekey, and export selected weights from an encrypted pipe."""

import hashlib
import io
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from _pipe_input import source_pipe
from safetensors.torch import load
from streamed_safetensors_export import export_over_pipes

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    export_archive_index,
    export_safetensors_from_archive_stream,
    repack_archive_stream,
    save_state_dict,
    verify_archive_stream,
)

NAME = "encoder.weight"


def main():
    torch.set_num_threads(1)
    source_key, target_key = secrets.token_bytes(32), secrets.token_bytes(32)
    weights = torch.arange(524288, dtype=torch.float32).reshape(4096, 128)
    with (
        TemporaryDirectory(prefix="torcharchive-encrypted-pipe-") as scratch,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        root = Path(scratch)
        source = root / "source.tze"
        snapshot = root / "source.index.tze"
        rekeyed = root / "rekeyed.tze"
        save_state_dict(
            {NAME: weights, "optimizer.history": torch.zeros_like(weights)},
            source,
            encryption_key=source_key,
        )
        anchor = export_archive_index(
            source, snapshot, source_encryption_key=source_key
        )
        assert anchor == hashlib.sha256(snapshot.read_bytes()).hexdigest()
        assert NAME.encode() not in snapshot.read_bytes()
        complete = source.read_bytes()
        options = {
            "source_encryption_key": source_key,
            "expected_index_sha256": anchor,
            "expected_archive_sha256": hashlib.sha256(complete).hexdigest(),
            "length": len(complete),
            "names": [NAME],
        }
        with source_pipe(pool, source) as stream:
            verified = verify_archive_stream(stream, snapshot, **options)
            assert verified == 1
        with source_pipe(pool, source) as stream:
            repack_archive_stream(
                stream, snapshot, rekeyed, encryption_key=target_key, **options
            )
        with ArchiveReader(rekeyed, encryption_key=target_key) as checkpoint:
            assert list(checkpoint) == [NAME]
            assert checkpoint[NAME].equal(weights)
        try:
            ArchiveReader(rekeyed, encryption_key=source_key)
        except IntegrityError:
            pass
        else:
            raise AssertionError("Expected the old key to be rejected")

        denied, empty = io.BytesIO(complete), io.BytesIO()
        try:
            export_safetensors_from_archive_stream(
                denied, snapshot, empty, **options
            )
        except ValueError as error:
            assert "plaintext_output=True" in str(error)
        else:
            raise AssertionError("Expected plaintext output to require consent")
        assert denied.tell() == empty.tell() == 0

        wire = export_over_pipes(
            pool,
            source,
            snapshot,
            {**options, "plaintext_output": True},
        )
        restored = load(wire)
        assert tuple(restored) == (NAME,) and restored[NAME].equal(weights)

        prior = rekeyed.read_bytes()
        damaged = root / "damaged-footer.tze"
        damaged.write_bytes(complete[:-1] + bytes((complete[-1] ^ 1,)))
        with source_pipe(pool, damaged) as stream:
            try:
                repack_archive_stream(
                    stream,
                    snapshot,
                    rekeyed,
                    encryption_key=target_key,
                    **options,
                )
            except IntegrityError as error:
                assert "footer authentication failed" in str(error)
            else:
                raise AssertionError("Expected the damaged tag to fail")
        assert rekeyed.read_bytes() == prior
        print(
            json.dumps(
                {
                    "encrypted_source_bytes": len(complete),
                    "encrypted_index_snapshot_bytes": snapshot.stat().st_size,
                    "rekeyed_selection_bytes": rekeyed.stat().st_size,
                    "authorized_safetensors_bytes": len(wire),
                    "selected_tensor_bytes": weights.nbytes,
                    "verified_tensor_count": verified,
                    "wrong_key_rejected": True,
                    "plaintext_requires_permission": True,
                    "authenticated_footer_failure_preserved_destination": True,
                    "following_input_record_retained": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
