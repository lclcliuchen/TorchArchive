"""Authenticate legacy XSalsa20-Poly1305 blocks and bounded Argon2id records."""

import struct
from dataclasses import dataclass

from .format import KEY_BYTES, ArchiveError, IntegrityError

_ENTRY = struct.Struct("<QH")
_BLOCK_HEADER = struct.Struct("<Q24sQ")
_SEQUENTIAL_HEADER = struct.Struct("<24s16s")
_KDF_HEADER = struct.Struct("<HQQiH")
_KEY_DERIVATION = 1
_PARALLEL_XSALSA20 = 2
_SEQUENTIAL_XSALSA20 = 3
_PASSWORD_KDF = 1
_ARGON2ID13 = 2
_SALT_BYTES = 16
_TAG_BYTES = 16
_MAX_BLOCK_BYTES = 2 << 20
_NONCE_LIMIT = 1 << 192
DEFAULT_MAX_SEQUENTIAL_BYTES = 16 << 20
MAX_PASSWORD_BYTES = 4096
_MAX_KDF_PASSES = 4
_MIN_KDF_MEMORY = 8 << 10
_MAX_KDF_MEMORY = 256 << 20


@dataclass(frozen=True, slots=True)
class PasswordParameters:
    passes: int
    memory_bytes: int
    salt: bytes


@dataclass(frozen=True, slots=True)
class ChunkAuthentication:
    block_bytes: int
    first_nonce: int
    tags: bytes
    password_parameters: PasswordParameters | None


def _password_parameters(data):
    if len(data) != _KDF_HEADER.size + _SALT_BYTES:
        raise ArchiveError("Invalid legacy key derivation record length")
    method, passes, memory, algorithm, salt_length = _KDF_HEADER.unpack_from(
        data
    )
    if method != _PASSWORD_KDF or algorithm != _ARGON2ID13:
        raise ArchiveError("Unsupported legacy key derivation algorithm")
    if salt_length != _SALT_BYTES or passes < 1 or memory < _MIN_KDF_MEMORY:
        raise ArchiveError("Invalid legacy Argon2id parameters")
    return PasswordParameters(passes, memory, data[_KDF_HEADER.size :])


def _block_authentication(data, tensor_bytes, password_parameters):
    if len(data) < _BLOCK_HEADER.size:
        raise ArchiveError("Truncated legacy encrypted block table")
    block_bytes, nonce, entries = _BLOCK_HEADER.unpack_from(data)
    if not 1024 <= block_bytes <= _MAX_BLOCK_BYTES or block_bytes % 64:
        raise ArchiveError("Invalid legacy encrypted block size")
    first_nonce = int.from_bytes(nonce, "little")
    expected = (tensor_bytes + block_bytes - 1) // block_bytes
    if (
        entries != expected
        or entries * _TAG_BYTES + _BLOCK_HEADER.size != len(data)
        or first_nonce + entries > _NONCE_LIMIT
    ):
        raise ArchiveError(
            "Invalid legacy encrypted block table or nonce range"
        )
    if not entries:
        return None
    return ChunkAuthentication(
        block_bytes,
        first_nonce,
        data[_BLOCK_HEADER.size :],
        password_parameters,
    )


def read_authentication_table(data, tensor_bytes, max_sequential_bytes):
    if not tensor_bytes and data == b"\0\0":
        return None
    if len(data) < 2:
        raise ArchiveError("Truncated legacy encryption table")
    entries = int.from_bytes(data[:2], "little")
    if entries not in (1, 2):
        raise ArchiveError("Invalid legacy encryption record count")
    records = {}
    offset = 2
    for _ in range(entries):
        if offset + _ENTRY.size > len(data):
            raise ArchiveError("Truncated legacy encryption record")
        length, kind = _ENTRY.unpack_from(data, offset)
        end = offset + 8 + length
        if length < 2 or end > len(data):
            raise ArchiveError("Invalid legacy encryption record length")
        if kind not in (
            _PARALLEL_XSALSA20,
            _SEQUENTIAL_XSALSA20,
            _KEY_DERIVATION,
        ):
            raise ArchiveError("Unsupported legacy encryption record type")
        if kind in records:
            raise ArchiveError("Duplicate legacy encryption record type")
        records[kind] = data[offset + _ENTRY.size : end]
        offset = end
    methods = records.keys() & {_PARALLEL_XSALSA20, _SEQUENTIAL_XSALSA20}
    if len(methods) > 1:
        raise ArchiveError("Conflicting legacy encryption methods")
    if offset != len(data) or not methods:
        raise ArchiveError("Invalid legacy encrypted block table")
    parameters = (
        _password_parameters(records[_KEY_DERIVATION])
        if _KEY_DERIVATION in records
        else None
    )
    if _SEQUENTIAL_XSALSA20 in records:
        data = records[_SEQUENTIAL_XSALSA20]
        if len(data) != _SEQUENTIAL_HEADER.size or not tensor_bytes:
            raise ArchiveError("Invalid legacy sequential encryption record")
        if tensor_bytes > max_sequential_bytes:
            raise ArchiveError(
                "Legacy sequential tensor exceeds its authentication byte limit"
            )
        nonce, tag = _SEQUENTIAL_HEADER.unpack(data)
        return ChunkAuthentication(
            tensor_bytes, int.from_bytes(nonce, "little"), tag, parameters
        )
    return _block_authentication(
        records[_PARALLEL_XSALSA20], tensor_bytes, parameters
    )


def password_bytes(password):
    if password is None:
        return None
    if isinstance(password, str) and len(password) <= MAX_PASSWORD_BYTES:
        try:
            password = password.encode("utf-8")
        except UnicodeError:
            raise ValueError(
                "Legacy encryption password must be UTF-8"
            ) from None
    if (
        not isinstance(password, bytes)
        or not 0 < len(password) <= MAX_PASSWORD_BYTES
    ):
        raise ValueError(
            f"Legacy encryption password must contain 1 to {MAX_PASSWORD_BYTES} bytes"
        )
    return password


class LegacySecretBox:
    """Authenticate detached legacy records with libsodium via PyNaCl."""

    def __init__(self, key, *, password=None, parameters=None):
        if password is None and (
            not isinstance(key, bytes) or len(key) != KEY_BYTES
        ):
            raise ValueError(
                "Legacy encryption key must be exactly 32 raw bytes"
            )
        try:
            from nacl.exceptions import CryptoError
            from nacl.pwhash import argon2id
            from nacl.secret import SecretBox
        except ModuleNotFoundError as error:
            if error.name != "nacl":
                raise
            raise ArchiveError(
                "Legacy encrypted archives require the torcharchive[legacy-encryption] extra"
            ) from None
        if password is not None:
            if parameters is None:
                raise ArchiveError(
                    "Legacy archive requires an exact source key"
                )
            if (
                parameters.passes > _MAX_KDF_PASSES
                or parameters.memory_bytes > _MAX_KDF_MEMORY
            ):
                raise ArchiveError(
                    "Legacy Argon2id parameters exceed the resource limits"
                )
            try:
                key = argon2id.kdf(
                    KEY_BYTES,
                    password,
                    parameters.salt,
                    opslimit=parameters.passes,
                    memlimit=parameters.memory_bytes,
                )
            except (ValueError, RuntimeError):
                raise ArchiveError(
                    "Legacy Argon2id key derivation failed"
                ) from None
        self._open = SecretBox(key).decrypt
        self._error = CryptoError

    def decrypt(self, table, index, ciphertext, name):
        start = index * _TAG_BYTES
        nonce = (table.first_nonce + index).to_bytes(24, "little")
        try:
            return self._open(
                table.tags[start : start + _TAG_BYTES] + ciphertext, nonce
            )
        except self._error:
            raise IntegrityError(
                f"Legacy tensor {name!r} block {index} failed authentication"
            ) from None
