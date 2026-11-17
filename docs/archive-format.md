# Native archive layout and encryption

## Archive format

The file starts with a versioned header, then stores contiguous tensor payloads
followed by a bounded JSON index and a fixed-size footer. The footer locates the
index and stores its SHA-256 digest. Each index entry carries the tensor shape,
dtype, byte range, compression codec, and digest of its uncompressed payload.
For plaintext archives, digests detect corruption. Compare against a separately
obtained trusted digest if you need to authenticate a plaintext archive.

| Region | Encoding |
| --- | --- |
| Header | 8-byte magic `TZAR2\r\n\x1a` and a little-endian 32-bit zero flags field |
| Payloads | Contiguous row-major bytes in canonical little-endian order, stored raw or in individual zlib streams |
| Index | UTF-8 JSON with `entries` and optional module metadata in `state_metadata` |
| Footer | 8-byte magic `TZIDX2\r\n`, little-endian 64-bit index offset and length, then a 32-byte index digest |

### Pin a trusted index digest

Record the serialized index digest from a trusted copy of the archive and
supply it to the reader opening the selected revision. The index fixes the
tensor names, order, shapes, codecs, byte ranges, and expected payload digests.

```sh
INDEX_SHA256=$(torcharchive list model.tza --index-digest)
torcharchive verify https://storage.example/model.tza weight --http \
  --expected-index-sha256 "$INDEX_SHA256"
```

In Python, `ArchiveReader.index_sha256` exposes the checked index digest.
The `expected_index_sha256` argument is available on `ArchiveReader` and
`load_state_dict`. A mismatch stops the read before the reader fetches the
index body or reads a tensor payload. Encrypted transports can fetch adjacent
bytes carried by an authenticated frame while opening the archive.

### Store independent archives in a seekable file

Use `ArchiveWriter.append_to` to add a native archive after an existing file
prefix. Record the starting byte offset and length of each committed archive.
`ArchiveReader.from_file` presents the specified region as an independent
archive. The index offsets are relative to the region, including when an
encrypted envelope encloses the native index.

```python
import torch
from torcharchive import ArchiveReader, ArchiveWriter

with open("checkpoint-container.bin", "w+b") as container:
    container.write(b"checkpoint container\n")
    offset = container.tell()
    with ArchiveWriter.append_to(container) as writer:
        writer.add("weight", torch.arange(16, dtype=torch.float32))
    length = container.tell() - offset
    with ArchiveReader.from_file(container, offset=offset, length=length) as archive:
        weight = archive["weight"]
```

Appending requires a writable binary file positioned at its end and able to
truncate. An aborted append truncates its incomplete suffix. A borrowed reader
leaves the file open and restores its cursor on close. Pass `close_file=True`
to transfer ownership to a reader. Supply `length` whenever another region
follows the archive and keep the underlying cursor exclusively available until
the writer or reader closes. The [embedded archive example](../examples/embedded_archive.py)
checks append recovery and restores two independent model states.

On POSIX systems, `ArchiveReader.from_file(..., prefetch_workers=2)` can use
independent positional reads on an ordinary regular binary file. Each worker
stays inside the supplied region. Seekable wrappers such as `gzip.GzipFile`
use their own sequential `seek` and `read` behavior.

### Receive a native archive on a nonseekable stream

Use `ArchiveReader.from_stream` for a blocking binary stream such as a pipe.
Native indexes sit at the end of the archive, so the reader first spools
bounded chunks into a private temporary file. Supply `max_archive_bytes` for
an input ending at EOF, or `length` to read exactly one frame and leave later
bytes available. Set `spool_dir` to choose the scratch filesystem. Closing the
reader releases its scratch file. The caller retains the source unless it
passes `close_stream=True`. A binary input with
`readinto` lets the reader reuse one bounded buffer while writing the spool.
A stream that only implements `read` also works.

`expected_archive_sha256` checks the entire physical frame, which includes
the encryption envelope when present. `expected_index_sha256` checks the
embedded archive index. The [pipe example](../examples/streamed_archive_input.py)
reads two separately trusted frames from one stream.

### Encrypted framing

Encrypted archives start with the 8-byte magic `TZE1\r\n\x1a\n` and a 32-byte random
salt. The body divides the inner v2 archive into blocks of 262,144 plaintext
bytes and a final block of up to that size. Each block is AES-256-GCM ciphertext
followed by its 16-byte tag. The footer stores the little-endian 64-bit inner
length and a 16-byte authentication tag. The full encoded size must fit a signed
64-bit file offset.

Block numbers start at zero. HKDF-SHA256 derives a key per group of 4,096 blocks
using the archive salt and the context `torcharchive/tze1/aes256-gcm/block` followed
by the little-endian 64-bit group number. Each block nonce is its little-endian
96-bit block number. The associated data is the outer header followed by the
little-endian 64-bit block number. The footer tag authenticates the header and
inner length as associated data with empty plaintext, a zero nonce, and the
separately derived key for `torcharchive/tze1/aes256-gcm/footer`.
[AES-GCM API](https://cryptography.io/en/latest/hazmat/primitives/aead/#cryptography.hazmat.primitives.ciphers.aead.AESGCM)
· [HKDF specification](https://www.rfc-editor.org/rfc/rfc5869)

## Encrypt an archive

Install the optional encryption dependency to write and read encrypted archives.
Generate a random key file and store it separately from the archives and source
code.

```sh
python -m pip install '.[encryption]'
torcharchive keygen /path/to/archive.key
torcharchive pack model.pt model.tze --key-file /path/to/archive.key
torcharchive verify model.tze weight --key-file /path/to/archive.key
torcharchive list https://storage.example/model.tze --http --key-file /path/to/archive.key
```

`keygen` creates a 32-byte binary file with mode `0600` on POSIX systems,
refuses to replace an existing file, and emits no key material. Use the key
file path on the command line. The API takes exactly 32 random bytes.

```python
from pathlib import Path

from torcharchive import ArchiveReader, save_state_dict

key = Path("/path/to/archive.key").read_bytes()
save_state_dict(model.state_dict(), "model.tze", encryption_key=key)
with ArchiveReader("model.tze", encryption_key=key) as archive:
    weight = archive["weight"]
```

Repacking an encrypted archive keeps it encrypted with the input key and a
fresh salt. Use `--output-key-file` to choose a different key or to encrypt a
plaintext input. Use `--plaintext-output` to write an unencrypted archive
explicitly. The equivalent Python options are `source_encryption_key`,
`destination_encryption_key`, and `plaintext_output`.

The encrypted format wraps the complete v2 archive, including the tensor names
and index. The reader authenticates the outer header and length when opening,
then authenticates each block before returning its bytes. Random access uses a
one-block plaintext cache. Encrypted writes stage ciphertext and publish it
atomically. `unpack` exports a plaintext PyTorch checkpoint. The archive length
and access pattern remain observable, and authentication does not establish
whether a valid archive is the latest revision.
