import importlib
import json
import os
import stat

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
from torcharchive.cli import main
from torcharchive.format import ENCRYPTED_MAGIC, HEADER, MAGIC

pytest.importorskip("cryptography")
frame = importlib.import_module("torcharchive._aead")
KEY = bytes(range(32))
OTHER_KEY = bytes(reversed(range(32)))


@pytest.mark.parametrize("compression", ("raw", "zlib"))
def test_encrypted_round_trip_with_named_reads_and_state_metadata(
    tmp_path, compression
):
    state = torch.nn.Sequential(torch.nn.Linear(7, 3)).state_dict()
    secret = "private-tensor-label"
    state[secret] = torch.arange(frame.BLOCK_BYTES * 2 + 19, dtype=torch.uint8)
    path = tmp_path / "model.tze"
    save_state_dict(state, path, encryption_key=KEY, compression=compression)
    encoded = path.read_bytes()
    assert encoded.startswith(ENCRYPTED_MAGIC)
    assert secret.encode() not in encoded and MAGIC not in encoded

    with ArchiveReader(path, encryption_key=KEY) as reader:
        assert list(reader) == list(state)
        assert reader.state_metadata == state._metadata
        stream = reader.iter_bytes(secret, chunk_bytes=12903)
        first = next(stream)
        torch.testing.assert_close(reader["0.bias"], state["0.bias"])
        assert first + b"".join(stream) == state[secret].numpy().tobytes()
        reader.verify()

    restored = load_state_dict(path, encryption_key=KEY)
    assert restored._metadata == state._metadata
    for name in state:
        torch.testing.assert_close(restored[name], state[name])


def test_empty_archive_and_encrypted_staging(tmp_path):
    empty = tmp_path / "empty.tze"
    with ArchiveWriter(empty, encryption_key=KEY):
        pass
    with ArchiveReader(empty, encryption_key=KEY) as archived:
        assert not archived
        archived.verify()

    path = tmp_path / "model.tze"
    marker = b"do not stage these cleartext bytes"
    data = bytearray(marker * (frame.BLOCK_BYTES // 16))
    tensor = torch.frombuffer(data, dtype=torch.uint8)
    with ArchiveWriter(path, encryption_key=KEY) as writer:
        writer.add("private staging label", tensor)
        (staging,) = tmp_path.glob(".torcharchive-*")
        staged = staging.read_bytes()
        assert len(staged) > frame.HEADER.size + frame.BLOCK_BYTES
        assert staged.startswith(ENCRYPTED_MAGIC) and marker not in staged
        assert not path.exists()
    assert not list(tmp_path.glob(".torcharchive-*"))
    torch.testing.assert_close(
        load_state_dict(path, encryption_key=KEY)["private staging label"],
        tensor,
    )


def test_encrypted_framing_matches_the_documented_wire_format(tmp_path):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    def cipher(salt, label):
        return AESGCM(
            HKDF(
                algorithm=hashes.SHA256(),
                length=32,
                salt=salt,
                info=b"torcharchive/tze1/aes256-gcm/" + label,
            ).derive(KEY)
        )

    plain, encrypted = tmp_path / "plain.tza", tmp_path / "encrypted.tze"
    state = {"x": torch.arange(2**18 + 23, dtype=torch.uint8)}
    save_state_dict(state, plain)
    save_state_dict(state, encrypted, encryption_key=KEY)
    encoded, expected = encrypted.read_bytes(), plain.read_bytes()
    header, footer = encoded[:40], encoded[-24:]
    salt = header[8:]
    assert header[:8] == b"TZE1\r\n\x1a\n"
    length = len(expected).to_bytes(8, "little")
    assert footer[:8] == length
    assert (
        cipher(salt, b"footer").decrypt(bytes(12), footer[8:], header + length)
        == b""
    )

    block_size = 262144
    records = cipher(salt, b"block" + bytes(8))
    offset = len(header)
    for index, start in enumerate(range(0, len(expected), block_size)):
        block = expected[start : start + block_size]
        end = offset + len(block) + 16
        assert (
            records.decrypt(
                index.to_bytes(12, "little"),
                encoded[offset:end],
                header + index.to_bytes(8, "little"),
            )
            == block
        )
        offset = end
    assert offset == len(encoded) - len(footer)


def test_missing_wrong_and_invalid_keys_fail_without_plaintext_fallback(
    tmp_path,
):
    encrypted = tmp_path / "encrypted.tze"
    plain = tmp_path / "plain.tza"
    state = {"weight": torch.arange(5)}
    save_state_dict(state, encrypted, encryption_key=KEY)
    save_state_dict(state, plain)
    before = encrypted.read_bytes()

    with pytest.raises(ArchiveError, match="requires an encryption key"):
        ArchiveReader(encrypted)
    with pytest.raises(
        IntegrityError, match="header or footer authentication failed"
    ):
        ArchiveReader(encrypted, encryption_key=OTHER_KEY)
    with pytest.raises(
        ArchiveError, match="Expected an encrypted TorchArchive archive"
    ):
        ArchiveReader(plain, encryption_key=KEY)
    for malformed in (b"", b"password", "this is a string", bytes(33)):
        with pytest.raises(ValueError, match="32 raw bytes"):
            ArchiveReader(encrypted, encryption_key=malformed)
        with pytest.raises(ValueError, match="32 raw bytes"):
            save_state_dict(state, encrypted, encryption_key=malformed)
    assert encrypted.read_bytes() == before
    assert not list(tmp_path.glob(".torcharchive-*"))


@pytest.mark.parametrize(
    "damage", ("salt", "size", "tag", "truncate", "append")
)
def test_construction_authenticates_envelope_before_reading_index(
    tmp_path, damage
):
    path = tmp_path / "probe.tze"
    save_state_dict({"x": torch.arange(16)}, path, encryption_key=KEY)
    encoded = bytearray(path.read_bytes())
    if damage == "truncate":
        del encoded[-17:]
    elif damage == "append":
        encoded.extend(b"extra")
    else:
        offset = {
            "salt": len(ENCRYPTED_MAGIC),
            "size": -frame.FOOTER_BYTES,
            "tag": -1,
        }[damage]
        encoded[offset] ^= 1
    path.write_bytes(encoded)
    with pytest.raises(
        IntegrityError, match="header or footer authentication failed"
    ):
        ArchiveReader(path, encryption_key=KEY)


@pytest.mark.parametrize("damage", ("flip", "swap", "other_archive"))
def test_payload_records_follow_position_and_archive_even_without_sha256(
    tmp_path, damage
):
    path, other = tmp_path / "damaged.tze", tmp_path / "other.tze"
    state = {"x": torch.ones(frame.BLOCK_BYTES * 4 + 33, dtype=torch.uint8)}
    save_state_dict(state, path, encryption_key=KEY)
    save_state_dict(state, other, encryption_key=KEY)
    encoded, alternate = bytearray(path.read_bytes()), other.read_bytes()
    assert encoded[: frame.HEADER.size] != alternate[: frame.HEADER.size]
    stride = frame.BLOCK_BYTES + frame.TAG_BYTES
    first, second = frame.HEADER.size + stride, frame.HEADER.size + stride * 2
    if damage == "flip":
        encoded[first + 123] ^= 1
    elif damage == "swap":
        encoded[first:second], encoded[second : second + stride] = (
            encoded[second : second + stride],
            encoded[first:second],
        )
    else:
        encoded[first:second] = alternate[first:second]
    path.write_bytes(encoded)
    with ArchiveReader(path, encryption_key=KEY) as reader:
        assert list(reader) == ["x"]
        stream = reader.iter_bytes(
            "x", chunk_bytes=frame.BLOCK_BYTES - HEADER.size, verify=False
        )
        assert next(stream) == b"\x01" * (frame.BLOCK_BYTES - HEADER.size)
        with pytest.raises(IntegrityError, match="block authentication failed"):
            next(stream)
        with pytest.raises(IntegrityError, match="block authentication failed"):
            reader.read("x", verify=False)

    destination = tmp_path / "prior.tze"
    destination.write_bytes(b"previous output")
    with pytest.raises(IntegrityError, match="block authentication failed"):
        repack_archive(path, destination, source_encryption_key=KEY)
    assert destination.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_encrypted_size_limit_preserves_previous_destination(
    tmp_path, monkeypatch
):
    path = tmp_path / "prior.tze"
    path.write_bytes(b"previous output")
    monkeypatch.setattr(frame, "MAX_OFFSET", 300)
    with pytest.raises(ArchiveError, match="offset limit"):
        save_state_dict(
            {"x": torch.ones(1024, dtype=torch.uint8)}, path, encryption_key=KEY
        )
    assert path.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_reader_reopens_key_groups_on_random_reads(tmp_path, monkeypatch):
    # Smaller blocks exercise the actual group boundary with bounded test memory.
    monkeypatch.setattr(frame, "BLOCK_BYTES", 64)
    path = tmp_path / "groups.tze"
    payload = torch.arange(
        frame.BLOCK_BYTES * frame.BLOCKS_PER_KEY, dtype=torch.uint8
    )
    state = {"first": payload, "second": torch.arange(4)}
    save_state_dict(state, path, encryption_key=KEY)
    with ArchiveReader(path, encryption_key=KEY) as reader:
        for name in ("second", "first", "second"):
            torch.testing.assert_close(reader[name], state[name])


def test_repack_preserves_encryption_or_explicitly_rekeys_or_decrypts(tmp_path):
    source, initial = tmp_path / "base.tza", tmp_path / "initial.tze"
    same_key, changed_key = (
        tmp_path / "same-key.tze",
        tmp_path / "changed-key.tze",
    )
    plaintext = tmp_path / "output.tza"
    state = {"zero": torch.zeros(1024), "one": torch.ones(32)}
    save_state_dict(state, source)
    repack_archive(source, initial, destination_encryption_key=KEY)
    repack_archive(
        initial,
        same_key,
        names="zero",
        compression="zlib",
        source_encryption_key=KEY,
    )
    with ArchiveReader(same_key, encryption_key=KEY) as reader:
        assert list(reader) == ["zero"]
        assert reader.info("zero").codec == "zlib"
        torch.testing.assert_close(reader["zero"], state["zero"])
    repack_archive(
        initial,
        changed_key,
        source_encryption_key=KEY,
        destination_encryption_key=OTHER_KEY,
    )
    with pytest.raises(IntegrityError, match="authentication failed"):
        ArchiveReader(changed_key, encryption_key=KEY)
    torch.testing.assert_close(
        load_state_dict(changed_key, encryption_key=OTHER_KEY)["one"],
        state["one"],
    )
    repack_archive(
        changed_key,
        plaintext,
        source_encryption_key=OTHER_KEY,
        plaintext_output=True,
    )
    torch.testing.assert_close(load_state_dict(plaintext)["one"], state["one"])
    with pytest.raises(ValueError, match="cannot also have an encryption key"):
        repack_archive(
            source,
            plaintext,
            destination_encryption_key=KEY,
            plaintext_output=True,
        )


def test_cli_keygen_encrypted_archive_commands_and_key_file_aliases(
    tmp_path, capsys
):
    source, output = tmp_path / "source.pt", tmp_path / "restored.pt"
    key_file, other_file = tmp_path / "archive.key", tmp_path / "other.key"
    encrypted, rotated = tmp_path / "weights.tze", tmp_path / "rotated.tze"
    weights = torch.arange(4)
    torch.save({"weight": weights}, source)
    main(["keygen", str(key_file)])
    main(["keygen", str(other_file)])
    key = key_file.read_bytes()
    assert len(key) == 32 and key != other_file.read_bytes()
    assert not capsys.readouterr().out
    if os.name == "posix":
        assert stat.S_IMODE(key_file.stat().st_mode) & 0o077 == 0
    with pytest.raises(SystemExit, match="1"):
        main(["keygen", str(key_file)])
    capsys.readouterr()
    assert key_file.read_bytes() == key

    key_args = ["--key-file", str(key_file)]
    main(["pack", str(source), str(encrypted), *key_args])
    main(["list", str(encrypted), "--json", *key_args])
    assert json.loads(capsys.readouterr().out)[0]["name"] == "weight"
    main(["verify", str(encrypted), "weight", *key_args])
    assert "Verified 1 tensor" in capsys.readouterr().out
    main(["unpack", str(encrypted), str(output), "weight", *key_args])
    torch.testing.assert_close(
        torch.load(output, weights_only=True)["weight"], weights
    )
    main(
        [
            "repack",
            str(encrypted),
            str(rotated),
            *key_args,
            "--output-key-file",
            str(other_file),
        ]
    )
    with pytest.raises(SystemExit, match="1"):
        main(["verify", str(rotated), *key_args])
    error = capsys.readouterr().err
    assert "authentication failed" in error and key.hex() not in error
    main(["verify", str(rotated), "--key-file", str(other_file)])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="1"):
        main(["unpack", str(encrypted), str(key_file), *key_args])
    assert "separate files" in capsys.readouterr().err
    assert key_file.read_bytes() == key
