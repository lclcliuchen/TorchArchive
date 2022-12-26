"""Encode a native tensor record without changing the archive wire format."""

import hashlib
import zlib
from dataclasses import dataclass

from .format import ArchiveError, IntegrityError


@dataclass(slots=True)
class _TensorEncoding:
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    codec: str
    sha256: str | None = None

    def encode(self, chunks, *, expected_sha256=None):
        digest = hashlib.sha256()
        compressor = zlib.compressobj() if self.codec == "zlib" else None
        received = 0
        for chunk in chunks:
            received += len(chunk)
            if received > self.nbytes:
                raise ArchiveError(
                    f"Tensor {self.name!r} exceeds its declared size"
                )
            digest.update(chunk)
            data = chunk if compressor is None else compressor.compress(chunk)
            if data:
                yield data
        if received != self.nbytes:
            raise ArchiveError(
                f"Tensor {self.name!r} does not match its declared size"
            )
        checksum = digest.hexdigest()
        if expected_sha256 is not None and checksum != expected_sha256:
            raise IntegrityError(
                f"Tensor {self.name!r} SHA-256 verification failed"
            )
        if compressor is not None:
            yield compressor.flush()
        self.sha256 = checksum
