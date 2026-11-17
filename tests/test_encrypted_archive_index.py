import hashlib
import io
import os
from threading import Thread

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    export_archive_index,
    export_safetensors_from_archive_stream,
    repack_archive_stream,
    save_state_dict,
    verify_archive_stream,
)

KEY = bytes(range(32))
OTHER_KEY = bytes(reversed(KEY))


@pytest.fixture
def encrypted_frame(tmp_path):
    aead = pytest.importorskip("torcharchive._aead")
    source = tmp_path / "source.tze"
    snapshot = tmp_path / "source.index.tze"
    wanted = torch.arange(65536, dtype=torch.uint8)
    save_state_dict(
        {
            "weights": wanted,
            "optimizer.unused": torch.ones(
                3 * aead.BLOCK_BYTES, dtype=torch.uint8
            ),
        },
        source,
        encryption_key=KEY,
    )
    anchor = export_archive_index(source, snapshot, source_encryption_key=KEY)
    assert anchor == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    return source, snapshot, anchor


def test_verify_encrypted_native_pipe_checks_one_exact_frame_without_spool(
    encrypted_frame, monkeypatch
):
    source, snapshot, anchor = encrypted_frame
    complete = source.read_bytes()
    marker = b"following application record"
    received, sender = os.pipe()
    errors = []

    def produce():
        try:
            with os.fdopen(sender, "wb") as stream:
                stream.write(complete)
                stream.write(marker)
        except OSError as error:
            errors.append(error)

    def deny_spooling(*args, **kwargs):
        pytest.fail("Encrypted stream verification should never create a spool")

    thread = Thread(target=produce)
    thread.start()
    try:
        with (
            os.fdopen(received, "rb") as stream,
            monkeypatch.context() as patch,
        ):
            patch.setattr(
                "torcharchive.archive.tempfile.TemporaryFile", deny_spooling
            )
            patch.setattr(
                "torcharchive.archive.tempfile.NamedTemporaryFile", deny_spooling
            )
            assert (
                verify_archive_stream(
                    stream,
                    snapshot,
                    names="weights",
                    expected_index_sha256=anchor,
                    source_encryption_key=KEY,
                    expected_archive_sha256=hashlib.sha256(
                        complete
                    ).hexdigest(),
                    length=len(complete),
                    max_archive_bytes=len(complete),
                )
                == 1
            )
            assert stream.read(len(marker)) == marker
    finally:
        thread.join(timeout=5)
    assert not thread.is_alive() and not errors


def test_encrypted_sidecar_preflights_trust_and_authenticates_skipped_bytes(
    encrypted_frame,
):
    from torcharchive import _aead

    source, snapshot, anchor = encrypted_frame
    complete = source.read_bytes()
    original_options = {
        "expected_index_sha256": anchor,
        "source_encryption_key": KEY,
        "names": "weights",
    }
    for options, reason in (
        (
            {"expected_index_sha256": "0" * 64},
            "snapshot does not match its trusted",
        ),
        ({"source_encryption_key": OTHER_KEY}, "authentication failed"),
        ({"length": len(complete) - 1}, "expected length"),
        ({"max_archive_bytes": len(complete) - 1}, "byte limit"),
    ):
        stream = io.BytesIO(complete)
        with pytest.raises(ArchiveError, match=reason):
            verify_archive_stream(
                stream, snapshot, **{**original_options, **options}
            )
        assert stream.tell() == 0

    with ArchiveReader(source, encryption_key=KEY) as reader:
        assert reader.index_sha256 != anchor
    for position, reason in (
        (
            _aead.HEADER.size + _aead.BLOCK_BYTES + _aead.TAG_BYTES + 7,
            "block authentication failed",
        ),
        (len(complete) - 1, "footer authentication failed"),
    ):
        changed = bytearray(complete)
        changed[position] ^= 1
        with pytest.raises(IntegrityError, match=reason):
            verify_archive_stream(
                io.BytesIO(changed), snapshot, **original_options
            )
    with pytest.raises(
        IntegrityError, match="Truncated encrypted archive stream"
    ):
        verify_archive_stream(
            io.BytesIO(complete[:-3]), snapshot, **original_options
        )
    with pytest.raises(IntegrityError, match="stream SHA-256"):
        verify_archive_stream(
            io.BytesIO(complete),
            snapshot,
            expected_archive_sha256="0" * 64,
            **original_options,
        )


def test_encrypted_snapshot_binds_the_exact_source_envelope(
    encrypted_frame, tmp_path
):
    from torcharchive._aead import HEADER

    source, snapshot, anchor = encrypted_frame
    assert b"optimizer.unused" not in snapshot.read_bytes()
    second = tmp_path / "different-encryption.tze"
    with ArchiveReader(source, encryption_key=KEY) as reader:
        state = reader.load_state_dict()
        save_state_dict(state, second, encryption_key=KEY)
        with ArchiveReader(second, encryption_key=KEY) as other:
            assert other.index_sha256 == reader.index_sha256

        incumbent = snapshot.read_bytes()
        for key in (None, OTHER_KEY):
            with pytest.raises(ArchiveError, match="key"):
                export_archive_index(
                    reader, snapshot, source_encryption_key=key
                )
            assert snapshot.read_bytes() == incumbent

        verified = export_archive_index(
            reader,
            snapshot,
            source_encryption_key=KEY,
            expected_index_sha256=reader.index_sha256,
        )
        assert len(verified) == 64
        assert verified != anchor
        assert reader["weights"].equal(state["weights"])
    encrypted = io.BytesIO(second.read_bytes())
    with pytest.raises(IntegrityError, match="pinned framing"):
        verify_archive_stream(
            encrypted,
            snapshot,
            expected_index_sha256=verified,
            source_encryption_key=KEY,
        )
    assert encrypted.tell() == HEADER.size


def test_repack_encrypted_pipe_retains_or_rotates_the_key_before_publication(
    encrypted_frame, tmp_path
):
    source, snapshot, anchor = encrypted_frame
    complete = source.read_bytes()
    output = tmp_path / "selected.tze"
    options = {
        "source_encryption_key": KEY,
        "expected_index_sha256": anchor,
        "names": "weights",
        "compression": "preserve",
    }
    repack_archive_stream(io.BytesIO(complete), snapshot, output, **options)
    with ArchiveReader(output, encryption_key=KEY) as archive:
        assert list(archive) == ["weights"]
        assert archive["weights"].equal(torch.arange(65536, dtype=torch.uint8))
    repack_archive_stream(
        io.BytesIO(complete),
        snapshot,
        output,
        encryption_key=OTHER_KEY,
        **options,
    )
    with pytest.raises(IntegrityError, match="authentication failed"):
        ArchiveReader(output, encryption_key=KEY)
    with ArchiveReader(output, encryption_key=OTHER_KEY) as archive:
        archive.verify()
    before = output.read_bytes()

    changed = complete[:-1] + bytes((complete[-1] ^ 1,))
    with pytest.raises(IntegrityError, match="footer authentication failed"):
        repack_archive_stream(io.BytesIO(changed), snapshot, output, **options)
    assert output.read_bytes() == before

    incomplete = io.BytesIO()
    with pytest.raises(IntegrityError, match="footer authentication failed"):
        repack_archive_stream(
            io.BytesIO(changed), snapshot, incomplete, **options
        )
    with pytest.raises(ArchiveError):
        ArchiveReader.from_file(incomplete, encryption_key=KEY)

    plaintext = tmp_path / "selected.tza"
    repack_archive_stream(
        io.BytesIO(complete),
        snapshot,
        plaintext,
        plaintext_output=True,
        **options,
    )
    with ArchiveReader(plaintext) as archive:
        assert list(archive) == ["weights"]
        archive.verify()
    with pytest.raises(ValueError, match="Plaintext output"):
        repack_archive_stream(
            io.BytesIO(complete),
            snapshot,
            output,
            encryption_key=OTHER_KEY,
            plaintext_output=True,
            **options,
        )
    assert output.read_bytes() == before


def test_encrypted_stream_export_requires_plaintext_permission_and_final_tag(
    encrypted_frame, tmp_path
):
    safe_torch = pytest.importorskip("safetensors.torch")
    safetensors = pytest.importorskip("safetensors")
    source, snapshot, anchor = encrypted_frame
    frame = source.read_bytes()
    options = {
        "source_encryption_key": KEY,
        "expected_index_sha256": anchor,
        "names": "weights",
    }
    original, sink = io.BytesIO(frame), io.BytesIO()
    with pytest.raises(ValueError, match="requires plaintext_output=True"):
        export_safetensors_from_archive_stream(
            original, snapshot, sink, **options
        )
    assert original.tell() == sink.tell() == 0

    size = export_safetensors_from_archive_stream(
        original, snapshot, sink, plaintext_output=True, **options
    )
    expected = torch.arange(65536, dtype=torch.uint8)
    assert size == len(sink.getvalue())
    assert safe_torch.load(sink.getvalue())["weights"].equal(expected)

    target = tmp_path / "prior.safetensors"
    target.write_bytes(sink.getvalue())
    damaged = frame[:-1] + bytes((frame[-1] ^ 1,))
    with pytest.raises(IntegrityError, match="footer authentication failed"):
        export_safetensors_from_archive_stream(
            io.BytesIO(damaged),
            snapshot,
            target,
            plaintext_output=True,
            **options,
        )
    assert target.read_bytes() == sink.getvalue()

    partial = io.BytesIO()
    with pytest.raises(IntegrityError, match="footer authentication failed"):
        export_safetensors_from_archive_stream(
            io.BytesIO(damaged),
            snapshot,
            partial,
            plaintext_output=True,
            **options,
        )
    assert 0 < partial.tell() < size
    with pytest.raises(safetensors.SafetensorError):
        safe_torch.load(partial.getvalue())
