import hashlib
import os
import struct
import zlib
from pathlib import Path

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    LegacyArchiveReader,
)
from torcharchive.cli import main
from torcharchive.legacy import migrate_legacy_archive

if os.getenv("TORCHARCHIVE_REQUIRE_LEGACY_ENCRYPTION") == "1":
    from nacl.secret import SecretBox
else:
    SecretBox = pytest.importorskip("nacl.secret").SecretBox

_FIXTURE_KEY = bytes(range(32))
_FIXTURE_PASSWORD = "fixture only - θ and newline\n"
_UPSTREAM_FIXTURE_SHA256 = (
    "d0589249ef661c349e36eaf7010c0306cc70f8969fcdb7f13fad832e91e8d845"
)
_UPSTREAM_SEQUENTIAL_KEY_SHA256 = (
    "8021e73913b903f06cbf849b5783aa1d22f3fea4e31b1874d46846821bfedc7c"
)
_UPSTREAM_SEQUENTIAL_PASSWORD_SHA256 = (
    "d128920a8795aa1ca6d76c23c44d79fb8c1e293abd5ddcdd7106c296b92f244c"
)
_UPSTREAM_CASES = {
    "v4-key": (
        4,
        "37dadd16949aad46c92af3089f55575cbbb86e72e9c6652080fee3ca146e1199",
    ),
    "v5-key": (
        5,
        "ac526c9809e031b5d2f7e1f6f0ddc86a5a1bcecdbeab797e089baeef3956ca8e",
    ),
    "v3-password": (
        3,
        "f894506797883204ce1a1f7c8ece8dd9d9db2e4bc2f7d7b62a926241a6569dda",
    ),
    "v4-password": (
        4,
        "c7b11bfc8d2a1a74267806ad4f41fd9e60154d1cc10aa235bb04e9c1446f00ab",
    ),
    "v5-password": (
        5,
        "f4416051c5644cec7799d88c1a78121f47794673188688505dfa01ba4ea7d365",
    ),
}


def _upstream_checkpoint(tmp_path, case, sha256):
    # TensorSerializer at 27ecd6d produced these files with synthetic values.
    # Compression chiefly removes the reserved index's padding from the fixture.
    fixture = (
        Path(__file__).with_name("fixtures") / f"legacy-{case}.tensors.zlib"
    )
    data = zlib.decompress(fixture.read_bytes())
    assert hashlib.sha256(data).hexdigest() == sha256
    path = tmp_path / f"{case}.tensors"
    path.write_bytes(data)
    return path


@pytest.fixture
def legacy_v3(tmp_path):
    return _upstream_checkpoint(
        tmp_path, "v3-secretbox", _UPSTREAM_FIXTURE_SHA256
    )


@pytest.fixture
def password_source(tmp_path):
    return _upstream_checkpoint(
        tmp_path, "v3-password", _UPSTREAM_CASES["v3-password"][1]
    )


@pytest.fixture
def sequential_source(tmp_path):
    # The pinned serializer's single-message ciphertext uses its type-3
    # XSalsa20SequentialChunk framing and passes its unmodified CPU reader.
    return _upstream_checkpoint(
        tmp_path, "v3-sequential-key", _UPSTREAM_SEQUENTIAL_KEY_SHA256
    )


def test_reads_real_pinned_upstream_encrypted_tensors(legacy_v3):
    with LegacyArchiveReader(legacy_v3, encryption_key=_FIXTURE_KEY) as reader:
        assert reader.format_version == 3
        assert list(reader) == ["dense", "opaque"]
        torch.testing.assert_close(
            reader["dense"], torch.tensor([1.25, -4.5, 9.0])
        )
        torch.testing.assert_close(
            reader["opaque"], torch.tensor([3, 5], dtype=torch.bfloat16)
        )
        reader.verify()


def test_wrong_missing_and_invalid_source_keys_never_replace_destination(
    legacy_v3, tmp_path
):
    destination = tmp_path / "output.tza"
    destination.write_bytes(b"keep previous archive")
    cases = (
        (None, ArchiveError, "require a source key"),
        (bytes(32), IntegrityError, "failed authentication"),
        (b"no", ValueError, "32 raw bytes"),
    )
    for key, error, message in cases:
        with pytest.raises(error, match=message):
            migrate_legacy_archive(
                legacy_v3, destination, source_encryption_key=key
            )
        assert destination.read_bytes() == b"keep previous archive"
    assert not list(tmp_path.glob(".torcharchive-*"))


def _first_crypto_offset(raw, header=None):
    if header is None:
        header = 73 + struct.unpack_from("<Q", raw, 65)[0]
    name_length = struct.unpack_from("<H", raw, header + 11)[0]
    dtype = header + 13 + name_length
    shape = dtype + 1 + raw[dtype]
    hashes = shape + 1 + raw[shape] * 4
    return hashes + 2 + struct.unpack_from("<H", raw, hashes)[0]


@pytest.mark.parametrize(
    ("field", "offset", "encoding", "value", "message"),
    [
        ("section length", 0, "<Q", 1 << 40, "Truncated legacy tensor header"),
        ("entry count", 8, "<H", 2, "truncated legacy encryption record"),
        ("table length", 10, "<Q", 43, "invalid legacy encrypted block table"),
        ("algorithm", 18, "<H", 4, "unsupported legacy encryption record type"),
        (
            "block size",
            20,
            "<Q",
            3 << 20,
            "invalid legacy encrypted block size",
        ),
        ("tag count", 52, "<Q", 3, "invalid legacy encrypted block table"),
    ],
    ids=[
        "section",
        "entry-count",
        "table",
        "algorithm",
        "block-size",
        "tag-count",
    ],
)
def test_malformed_encryption_tables_fail_before_publishing(
    legacy_v3, tmp_path, field, offset, encoding, value, message
):
    raw = bytearray(legacy_v3.read_bytes())
    struct.pack_into(encoding, raw, _first_crypto_offset(raw) + offset, value)
    legacy_v3.write_bytes(raw)
    output = tmp_path / "output.tza"
    with pytest.raises(ArchiveError, match=f"(?i){message}"):
        migrate_legacy_archive(
            legacy_v3, output, source_encryption_key=_FIXTURE_KEY
        )
    assert not output.exists(), field
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_late_ciphertext_and_unkeyed_digest_damage_abort_migration(
    legacy_v3, tmp_path
):
    raw = legacy_v3.read_bytes()
    with LegacyArchiveReader(legacy_v3, encryption_key=_FIXTURE_KEY) as reader:
        late_offset = reader.info("opaque").offset
    output = tmp_path / "output.tza"
    output.write_bytes(b"prior")
    for offset, message in (
        (late_offset, "failed authentication"),
        (_first_crypto_offset(raw) - 1, "failed hash verification"),
    ):
        corrupted = bytearray(raw)
        corrupted[offset] ^= 1
        legacy_v3.write_bytes(corrupted)
        with pytest.raises(IntegrityError, match=message):
            migrate_legacy_archive(
                legacy_v3, output, source_encryption_key=_FIXTURE_KEY
            )
        assert output.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".torcharchive-*"))


def _two_block_checkpoint(payload):
    box = SecretBox(_FIXTURE_KEY)
    block_size = 1024
    nonce = (255).to_bytes(24, "little")
    blocks = [
        box.encrypt(payload[:block_size], nonce).ciphertext,
        box.encrypt(
            payload[block_size:], (256).to_bytes(24, "little")
        ).ciphertext,
    ]
    table = struct.pack("<HQHQ24sQ", 1, 74, 2, block_size, nonce, len(blocks))
    table += b"".join(block[:16] for block in blocks)
    protected = struct.pack("<Q", len(table)) + table
    name, dtype, shape = (
        b"\x01\x00x",
        b"\x03|u1",
        struct.pack("<BI", 1, len(payload)),
    )
    fields = b"\0\0\x02" + name + dtype + shape
    sha_descriptor = b"\x01\x01\x20"
    hashes = struct.pack("<H", len(sha_descriptor) + 32) + sha_descriptor
    length = struct.pack("<q", len(payload))
    header_bytes = (
        8 + len(fields) + len(hashes) + 32 + len(protected) + len(length)
    )
    header_prefix = struct.pack("<Q", header_bytes) + fields + hashes
    digest = hashlib.sha256(
        header_prefix + bytes(32) + length + payload
    ).digest()
    header = header_prefix + digest + protected + length
    header_offset = 73 + 1024
    prefix = struct.pack(
        "<5sI32sQQQQ", b"|TZR|", 3, bytes(32), len(payload), 0, 1, 1024
    )
    index = name + b"\x02" + dtype + shape
    index += struct.pack(
        "<QQQ", header_offset, header_offset + len(header), len(payload)
    )
    data = b"".join(block[16:] for block in blocks)
    return prefix + index.ljust(1024, b"\0") + header + data + bytes(8)


def test_chunked_probe_and_stream_handle_nonce_carry_and_withhold_damaged_bytes(
    tmp_path,
):
    payload = bytes(range(256)) * 7
    path = tmp_path / "two-blocks.tensors"
    path.write_bytes(_two_block_checkpoint(payload))
    with LegacyArchiveReader(
        path, encryption_key=_FIXTURE_KEY, max_tensor_bytes=1
    ) as reader:
        assert b"".join(reader.iter_bytes("x", chunk_bytes=65)) == payload
        middle = reader.info("x").offset + 1024
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.read("x")
    with path.open("r+b") as output:
        output.seek(middle + 7)
        damaged = output.read(1)[0] ^ 1
        output.seek(middle + 7)
        output.write(bytes([damaged]))
    with LegacyArchiveReader(path, encryption_key=_FIXTURE_KEY) as reader:
        stream = reader.iter_bytes("x")
        assert next(stream) == payload[:1024]
        with pytest.raises(
            IntegrityError, match="block 1 failed authentication"
        ):
            next(stream)


def test_nonce_wrap_and_empty_encrypted_checkpoints_are_rejected(tmp_path):
    path = tmp_path / "synthetic.tensors"
    encoded = bytearray(_two_block_checkpoint(bytes(1200)))
    nonce = _first_crypto_offset(encoded) + 28
    encoded[nonce : nonce + 24] = b"\xff" * 24
    path.write_bytes(encoded)
    with pytest.raises(ArchiveError, match="block table or nonce range"):
        LegacyArchiveReader(path, encryption_key=_FIXTURE_KEY)
    path.write_bytes(
        struct.pack("<5sI32sQQQQ", b"|TZR|", 3, bytes(32), 0, 0, 0, 0)
        + bytes(8)
    )
    with pytest.raises(
        IntegrityError, match="no authenticatable tensor payload"
    ):
        LegacyArchiveReader(path, encryption_key=_FIXTURE_KEY)


def test_cli_legacy_migration_encrypts_by_default_and_allows_explicit_plaintext(
    legacy_v3, tmp_path, capsys
):
    pytest.importorskip("cryptography")
    source_key = tmp_path / "legacy.key"
    plaintext, sealed = tmp_path / "output.tza", tmp_path / "output.tze"
    source_key.write_bytes(_FIXTURE_KEY)
    main(
        [
            "import-legacy",
            str(legacy_v3),
            str(sealed),
            "opaque",
            "--source-key-file",
            str(source_key),
        ]
    )
    with ArchiveReader(sealed, encryption_key=_FIXTURE_KEY) as result:
        assert list(result) == ["opaque"]
    main(
        [
            "import-legacy",
            str(legacy_v3),
            str(plaintext),
            "--source-key-file",
            str(source_key),
            "--plaintext-output",
        ]
    )
    with ArchiveReader(plaintext) as result:
        assert list(result) == ["dense", "opaque"]
        result.verify()
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "import-legacy",
                str(legacy_v3),
                str(source_key),
                "--source-key-file",
                str(source_key),
            ]
        )
    assert "separate files" in capsys.readouterr().err
    assert source_key.read_bytes() == _FIXTURE_KEY


@pytest.mark.parametrize("case", _UPSTREAM_CASES)
def test_migrates_upstream_versions_and_password_sources(case, tmp_path):
    pytest.importorskip("cryptography")
    version, sha256 = _UPSTREAM_CASES[case]
    source = _upstream_checkpoint(tmp_path, case, sha256)
    destination = tmp_path / "new.tze"
    expected = {
        "dense": torch.tensor([1.25, -4.5, 9.0], dtype=torch.float32),
        "opaque": torch.tensor([3, 5], dtype=torch.bfloat16),
    }
    if version >= 4:
        expected["empty"] = torch.empty(
            (2 if version == 4 else 1 << 32, 0), dtype=torch.float32
        )
    if case.endswith("password"):
        reader_options = {"password": _FIXTURE_PASSWORD}
        migration_options = {
            "source_password": _FIXTURE_PASSWORD.encode(),
            "encryption_key": _FIXTURE_KEY,
        }
    else:
        reader_options = {"encryption_key": _FIXTURE_KEY}
        migration_options = {"source_encryption_key": _FIXTURE_KEY}
    migrate_legacy_archive(source, destination, **migration_options)
    with (
        LegacyArchiveReader(source, **reader_options) as legacy,
        ArchiveReader(destination, encryption_key=_FIXTURE_KEY) as migrated,
    ):
        assert legacy.format_version == version
        for reader in (legacy, migrated):
            assert list(reader) == list(expected)
            for name, tensor in expected.items():
                torch.testing.assert_close(reader[name], tensor)
            reader.verify()


def _password_record_offsets(raw):
    """Return the crypto section positions of the two records in the v3 fixture."""
    first = 73 + struct.unpack_from("<Q", raw, 65)[0]
    end = first + struct.unpack_from("<Q", raw, first)[0]
    second = end + struct.unpack_from("<q", raw, end - 8)[0]
    return _first_crypto_offset(raw, first), _first_crypto_offset(raw, second)


def test_consistent_password_records_derive_once_and_exact_key_skips_derivation(
    password_source, monkeypatch
):
    from nacl.pwhash import argon2id

    original_kdf = argon2id.kdf
    calls = []

    def observed_kdf(*args, **kwargs):
        calls.append((kwargs["opslimit"], kwargs["memlimit"]))
        return original_kdf(*args, **kwargs)

    monkeypatch.setattr(argon2id, "kdf", observed_kdf)
    with LegacyArchiveReader(
        password_source, password=_FIXTURE_PASSWORD
    ) as reader:
        reader.verify()
        assert len(reader) == 2
    assert calls == [(2, 1 << 20)]

    key = original_kdf(
        32,
        _FIXTURE_PASSWORD.encode(),
        bytes(range(16)),
        opslimit=2,
        memlimit=1 << 20,
    )
    with LegacyArchiveReader(password_source, encryption_key=key) as reader:
        reader.verify()
    assert calls == [(2, 1 << 20)]


@pytest.mark.parametrize(
    ("field", "encoding", "value"),
    [(22, "<Q", 5), (30, "<Q", (256 << 20) + 1024)],
    ids=["passes", "memory"],
)
def test_over_budget_password_derivation_is_rejected_before_execution(
    password_source, monkeypatch, field, encoding, value
):
    from nacl.pwhash import argon2id

    exact_key = argon2id.kdf(
        32,
        _FIXTURE_PASSWORD.encode(),
        bytes(range(16)),
        opslimit=2,
        memlimit=1 << 20,
    )
    raw = bytearray(password_source.read_bytes())
    for position in _password_record_offsets(raw):
        struct.pack_into(encoding, raw, position + field, value)
    password_source.write_bytes(raw)

    def forbidden(*args, **kwargs):
        pytest.fail("Over-budget Argon2id derivation was started")

    monkeypatch.setattr(argon2id, "kdf", forbidden)
    with pytest.raises(ArchiveError, match="resource limits"):
        LegacyArchiveReader(password_source, password=_FIXTURE_PASSWORD)
    with LegacyArchiveReader(
        password_source, encryption_key=exact_key
    ) as reader:
        reader.verify()


@pytest.mark.parametrize(
    ("offset", "encoding", "value", "message"),
    [
        (18, "<H", 2, "Duplicate legacy encryption record"),
        (38, "<i", 1, "Unsupported legacy key derivation algorithm"),
        (42, "<H", 17, "Invalid legacy Argon2id parameters"),
        (44, "<B", 91, "Conflicting legacy key derivation"),
    ],
    ids=["duplicate", "algorithm", "salt-length", "inconsistent-salt"],
)
def test_invalid_derivation_metadata_is_rejected_before_kdf(
    password_source, monkeypatch, offset, encoding, value, message
):
    from nacl.pwhash import argon2id

    raw = bytearray(password_source.read_bytes())
    _, second = _password_record_offsets(raw)
    struct.pack_into(encoding, raw, second + offset, value)
    password_source.write_bytes(raw)

    def forbidden(*args, **kwargs):
        pytest.fail("Argon2id was called before all headers were validated")

    monkeypatch.setattr(argon2id, "kdf", forbidden)
    with pytest.raises(ArchiveError, match=message):
        LegacyArchiveReader(password_source, password=_FIXTURE_PASSWORD)


def test_password_migration_requires_explicit_output_and_rejects_bad_password(
    password_source, legacy_v3, tmp_path
):
    output = tmp_path / "output.tza"
    output.write_bytes(b"retained")
    with pytest.raises(ValueError, match="destination key"):
        migrate_legacy_archive(
            password_source, output, source_password=_FIXTURE_PASSWORD
        )
    with pytest.raises(IntegrityError, match="failed authentication"):
        migrate_legacy_archive(
            password_source,
            output,
            source_password="invalid",
            plaintext_output=True,
        )
    assert output.read_bytes() == b"retained"
    assert not list(tmp_path.glob(".torcharchive-*"))
    with pytest.raises(ArchiveError, match="exact source key"):
        LegacyArchiveReader(legacy_v3, password=_FIXTURE_PASSWORD)
    with pytest.raises(ValueError, match="source key or password"):
        LegacyArchiveReader(
            password_source, encryption_key=_FIXTURE_KEY, password="x"
        )
    with pytest.raises(ValueError, match="4096 bytes"):
        LegacyArchiveReader(password_source, password="θ" * 2049)


def test_cli_legacy_password_file_reads_utf8_and_newline_verbatim(
    password_source, tmp_path, capsys
):
    password = tmp_path / "source.pass"
    password.write_bytes(_FIXTURE_PASSWORD.encode())
    output = tmp_path / "output.tza"
    args = [
        "import-legacy",
        str(password_source),
        str(output),
        "--source-password-file",
        str(password),
        "--plaintext-output",
    ]
    main(args)
    with ArchiveReader(output) as archive:
        assert list(archive) == ["dense", "opaque"]
        archive.verify()
    before = output.read_bytes()
    password.write_bytes(_FIXTURE_PASSWORD.rstrip().encode())
    with pytest.raises(SystemExit, match="1"):
        main(args)
    report = capsys.readouterr()
    assert "failed authentication" in report.err
    assert _FIXTURE_PASSWORD.rstrip() not in report.err
    assert output.read_bytes() == before


def test_pinned_sequential_message_authentication_limit_and_stream_slices(
    sequential_source, monkeypatch
):
    import torcharchive.legacy as legacy

    original = legacy._read_exact
    payload_reads = []

    def observed(file, length, label):
        if label == "tensor payload":
            payload_reads.append(length)
        return original(file, length, label)

    monkeypatch.setattr(legacy, "_read_exact", observed)
    with pytest.raises(ArchiveError, match="authentication byte limit"):
        LegacyArchiveReader(
            sequential_source,
            encryption_key=_FIXTURE_KEY,
            max_sequential_bytes=11,
        )
    assert not payload_reads

    with LegacyArchiveReader(
        sequential_source,
        encryption_key=_FIXTURE_KEY,
        max_sequential_bytes=12,
        max_tensor_bytes=1,
    ) as reader:
        chunks = list(reader.iter_bytes("dense", chunk_bytes=5))
        assert [len(data) for data in chunks] == [5, 5, 2]
        assert b"".join(chunks) == struct.pack("<fff", 1.25, -4.5, 9.0)
        reader.verify()
        with pytest.raises(ArchiveError, match="materialization limit"):
            reader.read("dense")
    assert payload_reads == [12, 12, 12, 4]


@pytest.mark.parametrize(
    ("damage", "exception", "message"),
    [
        ("payload", IntegrityError, "failed authentication"),
        ("hash", IntegrityError, "failed hash verification"),
        ("truncation", ArchiveError, "invalid byte range"),
    ],
)
def test_sequential_corruption_cannot_replace_output(
    sequential_source, tmp_path, damage, exception, message
):
    raw = bytearray(sequential_source.read_bytes())
    if damage == "payload":
        with LegacyArchiveReader(
            sequential_source, encryption_key=_FIXTURE_KEY
        ) as reader:
            info = reader.info("opaque")
        raw[info.offset + info.nbytes - 1] ^= 1
    elif damage == "hash":
        raw[_first_crypto_offset(raw) - 1] ^= 1
    else:
        del raw[-9:]
    sequential_source.write_bytes(raw)
    if damage == "payload":
        with LegacyArchiveReader(
            sequential_source, encryption_key=_FIXTURE_KEY
        ) as reader:
            with pytest.raises(IntegrityError, match=message):
                next(reader.iter_bytes("opaque", chunk_bytes=1))
    output = tmp_path / "destination.tze"
    output.write_bytes(b"keep prior")
    with pytest.raises(exception, match=message):
        migrate_legacy_archive(
            sequential_source, output, source_encryption_key=_FIXTURE_KEY
        )
    assert output.read_bytes() == b"keep prior"
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_sequential_rejects_a_second_encryption_method():
    from torcharchive._legacy_encryption import read_authentication_table

    # Each record advertises a distinct encryption method.
    raw = struct.pack("<HQHQH", 2, 2, 2, 2, 3)
    with pytest.raises(
        ArchiveError, match="Conflicting legacy encryption methods"
    ):
        read_authentication_table(
            raw, tensor_bytes=16, max_sequential_bytes=100
        )


def test_cli_forwards_sequential_authentication_budget(
    sequential_source, tmp_path, capsys
):
    key = tmp_path / "legacy.key"
    key.write_bytes(_FIXTURE_KEY)
    destination = tmp_path / "modern.tza"
    args = [
        "import-legacy",
        str(sequential_source),
        str(destination),
        "--source-key-file",
        str(key),
        "--plaintext-output",
        "--max-sequential-bytes",
    ]
    with pytest.raises(SystemExit, match="1"):
        main([*args, "11"])
    assert "authentication byte limit" in capsys.readouterr().err
    assert not destination.exists()
    main([*args, "12"])
    with ArchiveReader(destination) as reader:
        assert list(reader) == ["dense", "opaque"]
        reader.verify()


def test_sequential_v5_password_preserves_absent_weights_in_encrypted_output(
    tmp_path,
):
    pytest.importorskip("cryptography")
    source = _upstream_checkpoint(
        tmp_path, "v5-sequential-password", _UPSTREAM_SEQUENTIAL_PASSWORD_SHA256
    )
    output = tmp_path / "modern.tze"
    try:
        LegacyArchiveReader(source, password=_FIXTURE_PASSWORD)
    except ArchiveError as error:
        assert "Metadata-only legacy tensor" in str(error)
    else:
        pytest.fail("A metadata-only tensor was accepted without opt-in")
    options = {
        "source_password": _FIXTURE_PASSWORD,
        "encryption_key": _FIXTURE_KEY,
        "preserve_metadata": True,
    }
    migrate_legacy_archive(source, output, **options)
    with ArchiveReader(output, encryption_key=_FIXTURE_KEY) as reader:
        assert list(reader) == ["dense", "opaque", "wide_empty"]
        torch.testing.assert_close(
            reader["dense"], torch.tensor([1.25, -4.5, 9])
        )
        assert reader["wide_empty"].shape == (1 << 32, 0)
        record = reader.state_metadata["__torcharchive_legacy__"]
        assert record["wire_version"] == 5
        (descriptor,) = record["metadata_only"]
        assert (
            descriptor["name"],
            descriptor["shape"],
            descriptor["nbytes"],
        ) == ("missing", [2, 3], 24)
    before = output.read_bytes()
    with pytest.raises(IntegrityError, match="failed authentication"):
        migrate_legacy_archive(
            source, output, **{**options, "source_password": "wrong"}
        )
    assert output.read_bytes() == before
