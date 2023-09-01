# Tensorizer

Tensorizer stores PyTorch tensors in an indexed archive. Read one tensor by name
from a local file, HTTP endpoint, S3 bucket, or Redis cache. Stream its raw bytes or verify the
whole archive with bounded I/O. Tensorizer 3.0 uses the v2 archive format (`.tza`)
and optional authenticated framing (`.tze`).

## Install

Use Python 3.10 or newer.

```sh
python -m pip install .
```

## Runnable examples

Run the [standalone examples](examples/README.md) to check full workflows
with generated CPU data, exact assertions, and measured file sizes.

## Save and restore a model

The [verified restore guide](docs/verified-restore.md) covers tied weights,
integrity failure checks, and comparisons between local and remote loading.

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
there after loading. Reading an uncompressed, unencrypted local tensor with
`read` fills its final CPU storage in bounded blocks and checks the tensor
digest before returning it.

For state dictionaries with several large CPU tensors, pass
`compression="zlib", encode_workers=2` to hash and compress independent
tensors concurrently. `encode_workers` accepts `1` through `4` and defaults to
`1`. Each worker queues at most one 1 MiB encoded chunk. Dense CPU tensors
with a version counter use the worker pool, including strided views. Keep the state dictionary and its tensors stable while
saving. Entries stay in state-dictionary order, and the writer finishes any
authenticated framing before replacing the destination.

### Read into an existing CPU tensor

Use `read_into` to reuse caller-allocated storage. The CPU destination must
match the archived shape and dtype and use a contiguous, channels-last, or
channels-last-3D memory format. Views with those layouts can use separate
slices of a larger allocation. The dtype matches by default. Set
`dtype_policy="floating"` to convert supported real floating-point dtypes
in bounded blocks. The journal budget uses the destination tensor's size.

```python
import torch
from tensorizer import ArchiveReader

with ArchiveReader("model.tza") as archive:
    info = archive.info("weight")
    weight = torch.empty(info.shape, dtype=getattr(torch, info.dtype), device="cpu")
    archive.read_into("weight", weight)
```

The reader verifies the payload in a temporary file before copying it to the
destination. It journals the original destination bytes so a copy failure
can be rolled back. Temporary journals are encrypted when the archive is
encrypted. Scratch memory stays bounded as tensor size grows. Plan for up to
two tensor-sized temporary files and coordinate any concurrent access to the
destination. The materialization limit on `read` does not restrict a caller's
existing allocation. Use `journal_dir` to choose a scratch directory and
`max_journal_bytes` to cap both journals together. The reader checks the
size before opening journals or reading payloads, and counts encrypted framing
when it applies.

Local and remote shard readers and delta overlays expose the same method.
Use a trusted manifest with remote range mode to fetch the selected native
tensor directly. With
`RemoteSafetensorsIndexReader`, supply `tensor_sha256` or open from an S3
publication receipt to check the payload against an independent digest. The
Safetensors reader always checks its pinned transport representation.

For a destination you can discard or refill after failure, pass
`transactional=False`. This streams directly into the CPU tensor without
temporary journals. Archive digests and available independent Safetensors
digests are still checked before a successful return. If the read raises, the
destination can contain partial or unverified bytes. For raw unencrypted local
payloads with a row-major destination, the file reads straight into destination
storage and updates the shared PyTorch mutation counter. Channels-last
destinations use bounded conversion blocks to place values in logical order.

### Read a batch into existing CPU storage

Use `read_into_many` with a mapping from tensor names to existing CPU
tensors. Destinations can share a single allocation when their byte ranges
are disjoint. The reader checks every selected payload before starting to
write. If a copy fails, the already touched buffers are restored from the undo
journal. The caller must keep destinations free of concurrent reads and writes
during the operation.

```python
with ArchiveReader("linear.tza") as archive:
    arena = torch.empty(4 * 3 + 4, dtype=torch.float16)
    targets = {"weight": arena[:12].view(4, 3), "bias": arena[12:]}
    archive.read_into_many(
        targets,
        dtype_policy="floating",
        max_journal_bytes=2 * arena.nbytes,
    )
```

The batch uses one pair of temporary files, sized to the sum of destination
bytes plus any encrypted framing. Native HTTP and S3 readers can coalesce
adjacent selected ranges. The same API is available for local and remote
shards, delta overlays, and remote Safetensors indexes. To independently verify
Safetensors payloads, supply expected tensor digests or a publication receipt.
Run [the CPU arena example](examples/batch_buffer_restore.py) to see a
two-shard restore and recovery from a damaged second shard.

Set `stage_payloads=False` to keep only the undo journal. The reader first
checks all selected payloads, then reads and verifies them again while filling
the target buffers. A source change or copy failure during the second pass
triggers rollback. This reduces journal space to the total destination bytes
plus any encrypted framing. It requires two passes over selected payloads,
which is most practical when local scratch space is scarce or the source is
nearby.

### Restore directly into a CPU model

An initialized CPU model can receive the archive directly. This uses at most
one materialized tensor at a time, subject to the reader's `max_tensor_bytes`
limit, and keeps existing parameters, buffers, and tied weights in place.

For large preallocated models, pass `streaming=True` to restore values in
bounded blocks. The reader verifies the entire archive before updating the
module. Writes keep existing parameter identities and contiguous or
channels-last layout. The materialization limit applies to newly allocated
whole tensors, so it does not restrict this mode. If a read or copy fails
after updates begin, discard the target state or retry with a verified source.

Local and remote sharded readers and delta overlays support the same
full-module restore. They verify the complete state first, then group the
copy pass by shard or contributing archive.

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

For module load hooks or migration, load a state dictionary and use PyTorch's
module loading API.

Use `ArchiveWriter.add` to append one tensor at a time without creating a full
state dictionary. The writer stages output beside its destination and publishes
it atomically when the context exits successfully. Pass `compression="zlib"`
to compress each tensor independently. Raw storage is the default.

`archive.iter_bytes(name, chunk_bytes=65536)` yields canonical little-endian
payload bytes. Consume the iterator to completion to verify its digest.
`archive.verify()` checks all payloads without allocating complete tensors.
The reader limits individual tensor materialization to 8 GiB by default.
Pass `max_tensor_bytes` to change that limit.

### Load weights into a fresh meta model

Create a model on PyTorch's [meta device](https://docs.pytorch.org/docs/stable/meta.html)
to reserve its state without allocating real weights. Hydration fills one final
allocation per distinct parameter or persistent buffer. It uses the same
indexed reader for local files and remote archives.

```python
with torch.device("meta"):
    deferred = torch.nn.Linear(4, 2)

with ArchiveReader("model.tza") as archive:
    archive.hydrate_module(deferred, device="cpu")
```

Use `device` for the default CPU or CUDA device, and `device_map` for overrides
by exact state key. For example, `device_map={"head.weight": "cuda:1"}` places the
head and any tied names on CUDA device 1. All explicit choices for a tied group
must agree. CPU weights receive archive bytes in their final allocation. CUDA
weights receive bounded transfers from CPU chunks.

On CUDA, pass `cuda_staging_buffers=2` to allow archive reads, decoding, and
hashing to overlap with host-to-device copies. The option accepts integers from
`0` through `8`, with `0` using synchronous copies. Each slot uses up to 1 MiB
of pinned CPU memory, and all CUDA destinations share the ring. Each copy uses
a private stream on its destination device. CUDA events protect slots from
reuse during transfer. The reader synchronizes those streams before publishing
the weights. CPU placement uses its usual path and allocates no pinned slots.

Set `decode_workers=2` to decode and hash independent tensor streams in
parallel. Load order stays deterministic, with up to one queued 1 MiB chunk
per active worker. Use any value from `1` through `4`. The default of `1`
keeps the reader's usual range batching and prefetch. Parallel decoding uses
independent cursors for local POSIX files and HTTP or S3 archives, and shares
a serialized read cursor for sources without positional access. It can also
feed CUDA staging buffers when both options are enabled.

Hydration checks names, shapes, dtypes, module metadata, and payload integrity
before publishing the replacements. Use contiguous registered meta tensors.
Distinct views that share storage and aliases across parameters and buffers
are rejected. Parameter ties and `requires_grad` are retained. Nonpersistent
buffers remain registered and preserve their ties to any hydrated buffer.
Initialize independent nonpersistent meta buffers separately if the model uses
them. Hydration replaces parameter objects and skips module load hooks. Create
optimizers after hydration and keep the module stable throughout the operation.

### Verify a loaded model

Use `verify_module` to compare an existing CPU model with an open native
checkpoint. The same method supports local or remote indexed archives, sharded
checkpoints, and delta overlays.

```python
with ArchiveReader("model.tza") as archive:
    report = archive.verify_module(model, prefixes="encoder")
    assert report.matches, report.tensors
```

By default, verification checks stored payloads and then compares each selected
registered value with its indexed checksum. The report lists missing entries,
shape or dtype differences, unsupported state and mismatched values. Exact
comparison includes floating-point bit patterns such as signed zero. Strided
tensors are hashed in logical order in blocks of up to 1 MiB. Repeated
registrations of the same tensor use one computed digest. The stored module
metadata is checked when present. Nonpersistent buffers are outside the
PyTorch state dict.

Set `verify_payloads=False` to compare values against the already loaded
index, for example when its identity has been verified separately. The report's
`payloads_verified` field records that choice. Keep model values and
registrations stable during verification.

### Select and load module weights

Use `load_into_module` to initialize only a named part of an existing or
partially materialized model. Supply exact state keys with `names` or complete
dotted paths with `prefixes`. A prefix such as `encoder` matches `encoder.weight`
and `encoder.layer.weight`. Omit both options to require all module state keys.

```python
with ArchiveReader("model.tza") as archive:
    archive.load_into_module(
        model,
        prefixes="encoder",
        dtype_policy="floating",
        device_map={"encoder": "cpu"},
    )
```

Tensor shapes must match, and the default `dtype_policy="exact"` also requires
matching dtypes. `dtype_policy="floating"` converts between supported real
floating-point dtypes using PyTorch's conversion into the target dtype. Integer,
boolean, and complex tensors still require an exact match.

Materialized state keeps its current device by default, and meta state defaults
to CPU. Use `device` to set a default CPU or CUDA destination and `device_map`
for exact keys or prefix overrides. The longest matching path wins for a key.
Explicit choices for tied weights must agree. A same-device load updates
existing parameters and buffers in place. Loads from meta or to a different
device replace those objects and keep their ties and `requires_grad` settings.
Selecting one tied registration updates its other registrations. The reader
checks every archived alias for that group. Create optimizers after any load
that replaces parameters.

`cuda_staging_buffers` also applies to CUDA replacements in `load_into_module`
on native, sharded, and delta-overlay readers. Same-device updates use the
synchronous rollback path even with staging enabled. Encrypted sources use the
same authentication checks and hold decoded bytes in CPU staging memory during
copies.

Use `decode_workers` for selective loads with native, sharded, and delta-overlay
readers. The latter two run the workers within each verified shard or delta
source group. Workers stop before a failure or interrupt leaves the load, and
the module is published only after every selected payload has been verified.

This path uses registered state with a contiguous memory format and skips
module load hooks. On CPU it supports channels-last and channels-last-3D
state, including meta replacements and transactional updates of existing
allocations. Materialized CPU tensors can use disjoint slices of a shared
allocation.
When a selection updates one slice in place, unselected disjoint registrations
retain their values, objects, and offsets. The reader rejects overlapping
byte ranges and moves that would separate registered views. It checks selected
shapes, dtypes, metadata, and checksums before updating the model. Temporary
disk files hold prepared and previous values for in-place updates. Their sizes
scale with the selected in-place state and they are authenticated and encrypted
when the source archive is encrypted. A load containing only replacement
tensors, such as meta tensors becoming CPU allocations, opens no temporary
journals. In-place updates accept `journal_dir` and `max_journal_bytes`.
The limit is checked before reading weights. It counts each distinct target
tensor once per journal, including changes in dtype width and any
authenticated framing. Values and registrations are restored if
publication fails and rollback succeeds. Keep the model stable throughout and
finish loading before starting a forward or backward pass. Rollback can still
advance PyTorch's tensor version counters.

`load_into_module` can also materialize a shared meta allocation on CPU when
the selection includes every registered view of that allocation. Contiguous
views must occupy disjoint byte ranges. They retain their storage offsets,
strides, and trainability. The reader initializes any gaps to zero and applies
its materialization byte limit to the entire backing allocation.

```python
with ShardedArchiveReader("model.tzm") as archive:
    archive.load_into_module(model, names=["weights.left", "weights.right"], device="cpu")
```

Use both names when those are the registered views of one meta allocation.
The views can come from different shards. A failed payload check leaves the
model's original meta registrations available for a retry.

[Resume, repack, and compose archives](docs/archive-operations.md) covers
transfer planning, replica reuse, projection, and tensor renaming.

[Split and restore native shards](docs/sharded-checkpoints.md) covers
local manifests, selected HTTP and S3 reads, and assembly.

## Command line

```sh
tensorizer pack model.pt model.tza --compression zlib
tensorizer list model.tza --json
tensorizer verify model.tza
tensorizer repack model.tza weights.tza weight --compression zlib
tensorizer unpack model.tza weights.pt weight bias
```

`pack` reads a tensor state dictionary produced by `torch.save` using
PyTorch's weights-only loader. Pass `--encode-workers 2` to enable parallel
CPU encoding. `unpack` can accept tensor names to export a subset. The same
commands are available through `python -m tensorizer`.

When writing PyTorch CPU tensors, Tensorizer reads strided views in logical
row-major order and uses contiguous conversion blocks of up to 1 MiB. This
covers transposed and channels-last tensors, repeated views, and conjugated
values. The archive stores values in a packed layout. Each active CPU encoder
uses the same block bound. Keep tensors stable while saving. The writer
checks ordinary CPU tensor versions and storage identities and discards
the staged archive when it detects a change during encoding.

### Pack raw tensor files

Use `ArchiveWriter.add_bytes` when a producer already emits little-endian tensor
bytes. It accepts an iterable of contiguous buffers in row-major order and can
verify an expected SHA-256 before publishing the archive.

```python
from tensorizer import ArchiveWriter

with open("weight.f32", "rb") as payload, ArchiveWriter("weights.tza") as writer:
    writer.add_bytes("weight", "float32", (2, 3), iter(lambda: payload.read(65536), b""))
```

The CLI takes a JSON manifest with a nonempty `tensors` list and optional
`state_metadata`. Each record names a separate raw file beside the manifest
and gives its tensor name, dtype, shape and optional `sha256`. Records appear
in archive order. Shape `[]` represents a scalar. Each file must match the
declared byte length.

```json
{"tensors":[{"file":"weight.f32","name":"weight","dtype":"float32","shape":[2,3]}]}
```

```sh
tensorizer pack-raw weights.json weights.tza --compression zlib
```

`--key-file` encrypts the output. A size mismatch, digest mismatch, or source
read failure aborts publication and preserves an existing destination.

[Select state from a structured PyTorch checkpoint](docs/structured-checkpoints.md)
to convert nested state, inspect typed paths, and preserve shared tensor views.

## Encrypt an archive

Install the optional encryption dependency to write and read encrypted archives.
Generate a random key file and store it separately from the archives and source
code.

```sh
python -m pip install '.[encryption]'
tensorizer keygen /path/to/archive.key
tensorizer pack model.pt model.tze --key-file /path/to/archive.key
tensorizer verify model.tze weight --key-file /path/to/archive.key
tensorizer list https://storage.example/model.tze --http --key-file /path/to/archive.key
```

`keygen` creates a 32-byte binary file with mode `0600` on POSIX systems,
refuses to replace an existing file, and emits no key material. Use the key
file path on the command line. The API takes exactly 32 random bytes.

```python
from pathlib import Path

from tensorizer import ArchiveReader, save_state_dict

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

[Read and publish archives on remote storage](docs/remote-storage.md) covers
HTTP, S3, Redis, verified rows, and concurrent range reads.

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

### Encrypted framing

Encrypted archives start with the 8-byte magic `TZE1\r\n\x1a\n` and a 32-byte random
salt. The body divides the inner v2 archive into blocks of 262,144 plaintext
bytes and a final block of up to that size. Each block is AES-256-GCM ciphertext
followed by its 16-byte tag. The footer stores the little-endian 64-bit inner
length and a 16-byte authentication tag. The full encoded size must fit a signed
64-bit file offset.

Block numbers start at zero. HKDF-SHA256 derives a key per group of 4,096 blocks
using the archive salt and the context `tensorizer/tze1/aes256-gcm/block` followed
by the little-endian 64-bit group number. Each block nonce is its little-endian
96-bit block number. The associated data is the outer header followed by the
little-endian 64-bit block number. The footer tag authenticates the header and
inner length as associated data with empty plaintext, a zero nonce, and the
separately derived key for `tensorizer/tze1/aes256-gcm/footer`.
[AES-GCM API](https://cryptography.io/en/latest/hazmat/primitives/aead/#cryptography.hazmat.primitives.ciphers.aead.AESGCM)
· [HKDF specification](https://www.rfc-editor.org/rfc/rfc5869)

[Exchange Tensorizer wire checkpoints](docs/tensorizer-wire-checkpoints.md)
covers supported versions, and [work with Safetensors checkpoints](docs/safetensors.md)
covers local conversion, remote selection, and S3 receipts.

## Create incremental checkpoints

The [delta chain guide](docs/checkpoint-deltas.md) explains target pins,
inference loading, and verified extraction from multiple deltas.

```sh
tensorizer create-delta base.tza target.tza update.tza
tensorizer apply-delta base.tza update.tza restored.tza
```

The delta stores added or changed tensor payloads and a versioned description
of the target's order, metadata, shapes, dtypes, and digests. An omitted tensor
is deleted during reconstruction. A logical checkpoint fingerprint identifies
the exact base independent of archive compression and framing. Apply verifies
that base and the complete staged output before replacing the destination.

Use `--base-key-file` and `--target-key-file` or `--delta-key-file` for encrypted
inputs. A single input key or matching input keys are carried to the destination
by default. When input keys differ, set `--output-key-file` or explicitly select
`--plaintext-output`. Use `create_delta` and `apply_delta` in Python.

### Read the final checkpoint without reconstruction

Use `DeltaArchiveReader.iter_tensors` or `iter_numpy_arrays` to process
selected final-state values in order, one tensor or array at a time. Each
value is read directly from its contributing base or delta and verified
before it is yielded. Consecutive selections from the same source share
its ordered range reader.

```sh
tensorizer extract-delta base.tza update.tza weights.tza encoder.weight
tensorizer extract-delta https://storage.example/base.tza \
  s3://example-models/checkpoints/update.tza weights.tza encoder.weight \
  --next-delta latest.tza --target-sha256 "$EXPECTED_CHECKPOINT_SHA256"
```

```python
from tensorizer import DeltaArchiveReader

with DeltaArchiveReader("base.tza", ["update.tza", "latest.tza"]) as checkpoint:
    checkpoint.load_into_module(model, names=["encoder.weight"])
```

An overlay accepts a base and up to eight ordered deltas. It validates every
manifest and checks each base-to-target fingerprint before reading tensor
payloads. The final view follows the target's order and metadata, reads
changed tensors from their supplying deltas, and omits deleted tensors.
Read operations verify their selected payloads. Opening the overlay verifies
the manifests, and `verify()` checks all payloads in the final view. The
complete `apply-delta` workflow also verifies base tensors that were removed
or replaced. Encrypted range transports may fetch adjacent ciphertext from
the same authenticated block.

Supply the expected final logical fingerprint as `expected_target_sha256`
in Python or `--target-sha256` on the CLI to pin the final checkpoint against
an independently obtained digest. `target_sha256` exposes the verified
logical fingerprint on the reader. Each source may be local, HTTP(S), or S3.
Use `--base-key-file` and `--delta-key-file` for protected inputs, or
`delta_encryption_keys` in Python for chains with different keys. Extraction
uses the same output-key and explicit plaintext options as `apply-delta`.

## Tests

```sh
python -m pip install -e '.[test,encryption,legacy-encryption,s3,redis]'
python -m pytest -q
```

Redis tests start a disposable server with a Unix socket and persistence
disabled. Install `redis-server` to run them locally.

Originally developed by [CoreWeave and contributors](https://github.com/coreweave/tensorizer).
[MIT license](LICENSE)
