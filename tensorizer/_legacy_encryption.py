"""Read raw-key authentication tables from legacy wire-version-3 archives."""

import struct
from dataclasses import dataclass

from .format import KEY_BYTES, ArchiveError, IntegrityError

_PARALLEL_HEADER = struct.Struct("<HQHQ24sQ")
_PARALLEL_XSALSA20 = 2
_TAG_BYTES = 16
_MAX_BLOCK_BYTES = 2 << 20
_NONCE_LIMIT = 1 << 192


@dataclass(frozen=True, slots=True)
class ChunkAuthentication:
    block_bytes: int
    first_nonce: int
    tags: bytes


def read_authentication_table(data, tensor_bytes):
    if not tensor_bytes and data == b"\0\0":
        return None
    if len(data) < _PARALLEL_HEADER.size:
        raise ArchiveError("Truncated legacy encryption table")
    count, length, method, block_bytes, nonce, entries = (
        _PARALLEL_HEADER.unpack_from(data)
    )
    if count != 1 or method != _PARALLEL_XSALSA20:
        raise ArchiveError(
            "Legacy v3 requires a raw-key XSalsa20-Poly1305 table"
        )
    if not 1024 <= block_bytes <= _MAX_BLOCK_BYTES or block_bytes % 64:
        raise ArchiveError("Invalid legacy encrypted block size")
    first_nonce = int.from_bytes(nonce, "little")
    expected = (tensor_bytes + block_bytes - 1) // block_bytes
    if (
        entries != expected
        or length + 10 != len(data)
        or entries * _TAG_BYTES + _PARALLEL_HEADER.size != len(data)
        or first_nonce + entries > _NONCE_LIMIT
    ):
        raise ArchiveError(
            "Invalid legacy encrypted block table or nonce range"
        )
    if not entries:
        return None
    return ChunkAuthentication(
        block_bytes, first_nonce, data[_PARALLEL_HEADER.size :]
    )


class LegacySecretBox:
    """Authenticate detached legacy records with libsodium via PyNaCl."""

    def __init__(self, key):
        if not isinstance(key, bytes) or len(key) != KEY_BYTES:
            raise ValueError(
                "Legacy encryption key must be exactly 32 raw bytes"
            )
        try:
            from nacl.exceptions import CryptoError
            from nacl.secret import SecretBox
        except ModuleNotFoundError as error:
            if error.name != "nacl":
                raise
            raise ArchiveError(
                "Legacy encrypted archives require the tensorizer[legacy-encryption] extra"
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
