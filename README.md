# Tensorizer

Tensorizer stores PyTorch tensors in an indexed archive. Read one tensor by name
from a local file or HTTP endpoint, stream its raw bytes, or verify the whole
archive with bounded I/O. The Tensorizer 3.0 package series uses version 2 of
the archive format (`.tza`).

## Install

Use Python 3.10 or newer.

```sh
python -m pip install .
```

## Save and restore a model

```python
import torch
from tensorizer import ArchiveReader, load_state_dict, save_state_dict

model = torch.nn.Linear(4, 2)
save_state_dict(model.state_dict(), "model.tza")

restored = torch.nn.Linear(4, 2)
restored.load_state_dict(load_state_dict("model.tza"))
torch.testing.assert_close(restored.weight, model.weight)

with ArchiveReader("model.tza") as archive:
    print(archive.info("weight").shape)
    weight = archive["weight"]
    archive.verify(["weight"])
```

`save_state_dict` accepts a flat mapping from string names to materialized
dense tensors. It preserves standard PyTorch module version metadata. Payloads
store tensor values, shape, and dtype. Storage aliasing, strides, tensor
subclasses, and device placement are outside the format. Loaded tensors are
contiguous CPU tensors. A model that requires a specific device should move
there after loading.

### Restore directly into a CPU model

An initialized CPU model can receive the archive directly. This uses at most
one materialized tensor at a time, subject to the reader's `max_tensor_bytes`
limit, and keeps existing parameters, buffers, and tied weights in place.

```python
with ArchiveReader("model.tza") as archive:
    archive.restore_module(restored)
```

Direct restore requires matching keys, shapes, dtypes, and any stored module
metadata. It accepts dense tensors in contiguous or channels-last memory formats.
Tied destinations must have the same archived payloads. Partially overlapping
destinations are rejected. Validation and payload verification complete before
copying begins. Keep the module and source file stable during restore. An I/O,
integrity, or allocation failure during copying can leave earlier tensors updated.

For module load hooks, migration, dtype conversion, or moving to another device,
load a state dictionary and use PyTorch's module loading API.

Use `ArchiveWriter.add` to append one tensor at a time without creating a full
state dictionary. The writer stages output beside its destination and publishes
it atomically when the context exits successfully. Pass `compression="zlib"`
to compress each tensor independently. Raw storage is the default.

`archive.iter_bytes(name, chunk_bytes=65536)` yields canonical little-endian
payload bytes. Consume the iterator to completion to verify its digest.
`archive.verify()` checks all payloads without allocating complete tensors.
The reader limits individual tensor materialization to 8 GiB by default.
Pass `max_tensor_bytes` to change that limit.

## Repack an archive

`repack_archive` selects tensors or changes their compression without allocating
a complete tensor. It streams and verifies each selected payload, preserves module
metadata, and replaces the destination atomically after all checks pass.

```python
from tensorizer import repack_archive

repack_archive("model.tza", "weights.tza", names=["weight"], compression="zlib")
```

Omit `names` to copy every tensor in index order. An explicit selection determines
the output order and verifies only selected payloads. The destination must be
separate from the source.

## Command line

```sh
tensorizer pack model.pt model.tza --compression zlib
tensorizer list model.tza --json
tensorizer verify model.tza
tensorizer repack model.tza weights.tza weight --compression zlib
tensorizer unpack model.tza weights.pt weight bias
```

`pack` reads a tensor state dictionary produced by `torch.save` using
PyTorch's weights-only loader. `unpack` can accept tensor names to export a
subset. The same commands are available through `python -m tensorizer`.

## Read an archive over HTTP

Pass `http=True` with a direct HTTP or HTTPS URL to read just the index and the
requested payloads. The endpoint must return `206 Partial Content` for byte
ranges and provide a strong `ETag`. The reader pins the first response's ETag
and object length, then validates both on later responses. Each request reads at
most 1 MiB. Use a stable object URL that supports identity encoding and the
`If-Match` precondition. Supply the final URL because the reader rejects
redirects and responses that ignore range requests. HTTPS uses standard
certificate verification.

```python
from tensorizer import ArchiveReader

with ArchiveReader("https://storage.example/model.tza", http=True, timeout=10) as archive:
    weight = archive["weight"]
```

```sh
tensorizer list https://storage.example/model.tza --http
tensorizer verify https://storage.example/model.tza weight --http --timeout 10
tensorizer repack https://storage.example/model.tza weights.tza weight --http
```

`list`, `verify`, `unpack`, and `repack` accept `--http`. The timeout
applies to individual socket operations and defaults to 30 seconds. Writes
remain local.

## Archive format

The file starts with a versioned header, then stores contiguous tensor payloads
followed by a bounded JSON index and a fixed-size footer. The footer locates the
index and stores its SHA-256 digest. Each index entry carries the tensor shape,
dtype, byte range, compression codec, and digest of its uncompressed payload.
Digests detect corruption. Authentication requires a trusted digest obtained
separately.

| Region | Encoding |
| --- | --- |
| Header | 8-byte magic `TZAR2\r\n\x1a` and a little-endian 32-bit zero flags field |
| Payloads | Contiguous row-major bytes in canonical little-endian order, stored raw or in individual zlib streams |
| Index | UTF-8 JSON with `entries` and optional module metadata in `state_metadata` |
| Footer | 8-byte magic `TZIDX2\r\n`, little-endian 64-bit index offset and length, then a 32-byte index digest |

The previous Tensorizer 2.x package supports its earlier checkpoint format,
encryption, and native S3 and Redis backends. Its implementation is preserved
in the pre-3.0 Git archive. To migrate a Tensorizer 2.x checkpoint, export its
tensors with 2.x, then save the resulting state dictionary as a `.tza` archive
with 3.0.

## Tests

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

Originally developed by [CoreWeave and contributors](https://github.com/coreweave/tensorizer).
[MIT license](LICENSE)
