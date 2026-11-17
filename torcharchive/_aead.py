"""Authenticated random-access framing for a TorchArchive v2 byte stream."""

import hashlib
import hmac
import operator
import os
import struct
from contextlib import ExitStack, contextmanager

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from ._prefetch import RangePrefetch, coalesce_ranges, sequential_ranges
from ._stream_region import BlockingInput
from .format import (
    ENCRYPTED_MAGIC,
    KEY_BYTES,
    MAX_OFFSET,
    ArchiveError,
    IntegrityError,
)

BLOCK_BYTES = 256 << 10
BLOCKS_PER_KEY = 4096
TAG_BYTES = 16
HEADER = struct.Struct("<8s32s")
LENGTH = struct.Struct("<Q")
FOOTER_BYTES = LENGTH.size + TAG_BYTES
_FOOTER_NONCE = bytes(12)
_KDF_CONTEXT = b"torcharchive/tze1/aes256-gcm/"


def _physical_size(size):
    blocks = (size + BLOCK_BYTES - 1) // BLOCK_BYTES
    return HEADER.size + size + blocks * TAG_BYTES + FOOTER_BYTES


def _write(file, data):
    if file.write(data) != len(data):
        raise OSError("Short write while saving encrypted archive")


class _ArchiveKeys:
    def __init__(self, master_key, header, salt):
        if not isinstance(master_key, bytes) or len(master_key) != KEY_BYTES:
            raise ValueError("Encryption key must be exactly 32 raw bytes")
        self.master_key = master_key
        self.header = header
        self.salt = salt
        self._group = None
        self._cipher = None

    def _derive(self, label):
        return AESGCM(
            HKDF(
                algorithm=hashes.SHA256(),
                length=KEY_BYTES,
                salt=self.salt,
                info=_KDF_CONTEXT + label,
            ).derive(self.master_key)
        )

    def _block_key(self, index):
        group = index // BLOCKS_PER_KEY
        if group != self._group:
            self._cipher = self._derive(b"block" + LENGTH.pack(group))
            self._group = group
        return self._cipher

    def encrypt_block(self, index, data):
        return self._block_key(index).encrypt(
            index.to_bytes(12, "little"), data, self.header + LENGTH.pack(index)
        )

    def decrypt_block(self, index, data):
        try:
            return self._block_key(index).decrypt(
                index.to_bytes(12, "little"),
                data,
                self.header + LENGTH.pack(index),
            )
        except InvalidTag:
            raise IntegrityError(
                "Encrypted archive block authentication failed"
            ) from None

    def footer(self, size):
        length = LENGTH.pack(size)
        tag = self._derive(b"footer").encrypt(
            _FOOTER_NONCE, b"", self.header + length
        )
        return length + tag

    def check_footer(self, footer):
        length, tag = footer[: LENGTH.size], footer[LENGTH.size :]
        try:
            self._derive(b"footer").decrypt(
                _FOOTER_NONCE, tag, self.header + length
            )
        except InvalidTag:
            raise IntegrityError(
                "Encrypted archive header or footer authentication failed"
            ) from None
        return LENGTH.unpack(length)[0]


class EncryptedWriter:
    """Translate sequential plaintext writes into authenticated blocks."""

    def __init__(self, file, master_key):
        salt = os.urandom(32)
        header = HEADER.pack(ENCRYPTED_MAGIC, salt)
        self._file = file
        self._keys = _ArchiveKeys(master_key, header, salt)
        self._pending = bytearray()
        self._size = 0
        self._block = 0
        self._finished = False
        _write(file, header)

    @property
    def closed(self):
        return self._finished or self._file.closed

    def tell(self):
        return self._size

    def _write_block(self):
        ciphertext = self._keys.encrypt_block(self._block, bytes(self._pending))
        _write(self._file, ciphertext)
        self._block += 1
        self._pending.clear()

    def write(self, data):
        if self.closed:
            raise ValueError("Encrypted archive writer is closed")
        length = len(data)
        if _physical_size(self._size + length) > MAX_OFFSET:
            raise ArchiveError(
                "Encrypted archive exceeds the signed file offset limit"
            )
        with memoryview(data) as view:
            offset = 0
            while offset < length:
                end = min(length, offset + BLOCK_BYTES - len(self._pending))
                self._pending.extend(view[offset:end])
                offset = end
                if len(self._pending) == BLOCK_BYTES:
                    self._write_block()
        self._size += length
        return length

    def finish(self):
        if self.closed:
            raise ValueError("Encrypted archive writer is closed")
        self._finished = True
        if self._pending:
            self._write_block()
        _write(self._file, self._keys.footer(self._size))


class EncryptedReader:
    """A seekable plaintext view over a local or remote ciphertext source."""

    def __init__(self, file, master_key):
        self._file = file
        self._position = 0
        self._cache_index = None
        self._cache_block = None
        physical_size = file.seek(0, os.SEEK_END)
        if not HEADER.size + FOOTER_BYTES <= physical_size <= MAX_OFFSET:
            raise ArchiveError("Invalid encrypted archive length")
        header = self._read_exact(0, HEADER.size)
        magic, salt = HEADER.unpack(header)
        if magic != ENCRYPTED_MAGIC:
            raise ArchiveError(
                "Expected an encrypted TorchArchive archive with a supported version"
            )
        self._keys = _ArchiveKeys(master_key, header, salt)
        footer = self._read_exact(physical_size - FOOTER_BYTES, FOOTER_BYTES)
        self._size = self._keys.check_footer(footer)
        if _physical_size(self._size) != physical_size:
            raise IntegrityError(
                "Encrypted archive length does not match its footer"
            )
        self._framing_sha256 = hashlib.sha256(header + footer).hexdigest()

    def fork(self, fork_source):
        """Reuse the authenticated framing with a separate block cache and cursor."""
        self._check_open()
        fork = EncryptedReader.__new__(EncryptedReader)
        fork._keys = _ArchiveKeys(
            self._keys.master_key, self._keys.header, self._keys.salt
        )
        fork._file = fork_source()
        fork._position = 0
        fork._cache_index = None
        fork._cache_block = None
        fork._size = self._size
        fork._framing_sha256 = self._framing_sha256
        return fork

    def _matches_key(self, key):
        self._check_open()
        return isinstance(key, bytes) and hmac.compare_digest(
            self._keys.master_key, key
        )

    def _read_exact(self, offset, size):
        self._file.seek(offset)
        data = self._file.read(size)
        if len(data) != size:
            raise IntegrityError("Truncated encrypted archive")
        return data

    @property
    def closed(self):
        return self._file.closed

    def _check_open(self):
        if self.closed:
            raise ValueError("Encrypted archive reader is closed")

    def tell(self):
        self._check_open()
        return self._position

    def seek(self, offset, whence=os.SEEK_SET):
        self._check_open()
        offset = operator.index(offset)
        if whence == os.SEEK_CUR:
            offset += self._position
        elif whence == os.SEEK_END:
            offset += self._size
        elif whence != os.SEEK_SET:
            raise ValueError("Invalid encrypted archive seek origin")
        if not 0 <= offset <= MAX_OFFSET:
            raise ValueError(
                "Encrypted archive seek is outside the supported offset range"
            )
        self._position = offset
        return offset

    def _ciphertext_block(self, index):
        width = min(BLOCK_BYTES, self._size - index * BLOCK_BYTES)
        offset = HEADER.size + index * (BLOCK_BYTES + TAG_BYTES)
        return offset, width + TAG_BYTES

    def _ciphertext_ranges(self, plaintext_ranges):
        previous = self._cache_index
        for start, stop in plaintext_ranges:
            first, last = start // BLOCK_BYTES, (stop - 1) // BLOCK_BYTES
            for block in range(first, last + 1):
                if block != previous:
                    offset, width = self._ciphertext_block(block)
                    yield offset, offset + width
                    previous = block

    @contextmanager
    def _read_range_windows(self, plaintext_ranges, *, workers=1):
        """Read bounded ciphertext windows and authenticate each block in order."""
        ranges = coalesce_ranges(self._ciphertext_ranges(plaintext_ranges))
        with ExitStack() as resources:
            if workers == 1:
                read_cipher = resources.enter_context(
                    sequential_ranges(ranges, self._file)
                )
            else:
                prefetch = resources.enter_context(
                    RangePrefetch(ranges, self._file.fork, workers)
                )
                read_cipher = prefetch.read

            def read(offset, length):
                self.seek(offset)
                return self._read(length, read_cipher)

            yield read

    def _read_block(self, index, read_cipher):
        if index != self._cache_index:
            offset, width = self._ciphertext_block(index)
            data = read_cipher(offset, width)
            self._cache_block = self._keys.decrypt_block(index, data)
            self._cache_index = index
        return self._cache_block

    def read(self, size):
        return self._read(size, self._read_exact)

    def _read(self, size, read_cipher):
        self._check_open()
        size = operator.index(size)
        if size < 0:
            raise ValueError("Encrypted archive reads require a bounded length")
        offset = self._position
        stop = min(offset + size, self._size)
        if stop <= offset:
            return b""
        output = bytearray()
        while offset < stop:
            index, start = divmod(offset, BLOCK_BYTES)
            width = min(BLOCK_BYTES - start, stop - offset)
            output.extend(
                memoryview(self._read_block(index, read_cipher))[
                    start : start + width
                ]
            )
            offset += width
        self._position = stop
        return bytes(output)

    def close(self):
        self._cache_block = None
        self._cache_index = None
        self._keys = None
        self._file.close()


class EncryptedStreamReader:
    """Decrypt one pinned ciphertext frame from a forward-only stream."""

    def __init__(self, source, key, size, framing, expected_digest):
        self._size = size
        self._position = 0
        self._cached = b""
        self._expected_digest = expected_digest
        self._digest = hashlib.sha256() if expected_digest is not None else None
        self._source = BlockingInput(
            source, BLOCK_BYTES + TAG_BYTES, "Encrypted archive"
        )
        header = self._read_exact(HEADER.size)
        magic, salt = HEADER.unpack(header)
        if magic != ENCRYPTED_MAGIC:
            raise ArchiveError(
                "Expected an encrypted TorchArchive archive with a supported version"
            )
        self._keys = _ArchiveKeys(key, header, salt)
        expected_footer = self._keys.footer(size)
        if hashlib.sha256(header + expected_footer).digest() != framing:
            raise IntegrityError(
                "Encrypted archive stream differs from its pinned framing"
            )

    def _read_exact(self, size):
        block = self._source.read_block(size, full=True)
        if len(block) != size:
            raise IntegrityError("Truncated encrypted archive stream")
        if self._digest is not None:
            self._digest.update(block)
        return bytes(block)

    def readinto(self, target):
        with memoryview(target).cast("B") as output:
            count = min(len(output), self._size - self._position)
            written = 0
            while written < count:
                index, start = divmod(self._position, BLOCK_BYTES)
                if not start:
                    width = min(BLOCK_BYTES, self._size - self._position)
                    self._cached = self._keys.decrypt_block(
                        index, self._read_exact(width + TAG_BYTES)
                    )
                take = min(len(self._cached) - start, count - written)
                with memoryview(self._cached) as block:
                    output[written : written + take] = block[
                        start : start + take
                    ]
                written += take
                self._position += take
            return written

    def finish(self):
        if self._position != self._size:
            raise IntegrityError(
                "Encrypted archive stream was not completely read"
            )
        footer = self._read_exact(FOOTER_BYTES)
        size = self._keys.check_footer(footer)
        if size != self._size:
            raise IntegrityError(
                "Encrypted archive length does not match its footer"
            )
        if (
            self._digest is not None
            and self._digest.digest() != self._expected_digest
        ):
            raise IntegrityError(
                "Archive stream SHA-256 does not match the expected digest"
            )
        self._cached = b""
