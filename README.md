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

## Resume an archive copy

Build a replica manifest from a trusted local `.tza` or `.tze` file. Distribute
the printed manifest SHA-256 through a trusted channel. The manifest contains a
digest for each physical block and for the complete archive.

```sh
tensorizer build-replica-manifest model.tza model.replica
tensorizer replicate-archive https://mirror.example/model.tza model-copy.tza \
  model.replica --http --manifest-sha256 "$REPLICA_MANIFEST_SHA256"
```

The source can be a local file, HTTP(S) endpoint, or S3 object. Replica
publication requires POSIX file locking. Each destination has one adjacent
private `.tensorizer-replica-*.part` file. Run the same command after an
interruption to revalidate retained blocks and fetch missing or damaged ones.
Valid blocks after a damaged block are reused as well. Adjacent missing
HTTP or S3 blocks share a range of up to 1 MiB. Each block must match its
catalog digest before it is written, so an error on a later block keeps
earlier verified progress. The command reports reused and transferred bytes.
The staging file becomes the destination once a complete readback matches
the trusted SHA-256. Earlier failures keep the previous destination in place.

When updating a published replica, pass `--reuse-destination` to copy blocks
from the existing destination if their bytes match the new catalog. The
remaining blocks come from the source. Tensorizer verifies the staged archive
and checks that the original destination has stayed unchanged before replacing
it.

Before resuming a transfer, inspect the saved progress with
`plan-archive-replica`. It verifies the local blocks and reports what remains
without opening a network connection or creating staging files. The payload
request count reflects the HTTP or S3 batching limit. Pass the same
`--reuse-destination` setting when planning and resuming.

```sh
tensorizer plan-archive-replica model-copy.tza model.replica \
  --manifest-sha256 "$REPLICA_MANIFEST_SHA256" --reuse-destination
```

The catalog uses 1 MiB blocks by default. `--chunk-bytes` accepts 4096 through
1048576 bytes. `.tze` replicas preserve the exact authenticated ciphertext and
can be copied without the encryption key. Use the key with `ArchiveReader`
to load or verify the replicated tensor payloads.

### Replicate into a versioned S3 bucket

```sh
tensorizer replicate-archive-to-s3 https://mirror.example/model.tze \
  s3://model-registry/model.tze model.replica --http \
  --manifest-sha256 "$REPLICA_MANIFEST_SHA256"
```

The S3 destination bucket must have versioning enabled. Each transfer verifies
the catalog blocks while staging one request body or multipart part at a time.
The publisher checks the complete archive digest before the conditional commit
and verifies the exact returned version by reading it back. The destination
defaults to create-only. An existing version with matching bytes can be
verified and reused. Supply `--if-match` with the current ETag to replace it.

On a pre-commit failure or cancellation, the publisher aborts an active
multipart upload. If S3's commit response is lost, it checks the current
version against the catalog before returning a result. Rerunning an aborted
multipart transfer starts a new upload. The local replica command retains
staged blocks across interruptions and verifies them again before reuse.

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

### Compose a checkpoint and rename tensor keys

Use `compose_archive` to copy selected tensors from open native archives or
shard readers. Each selection names an input and an output key. The selection
order determines the output index order. Specify `state_metadata` for the
target model when it needs module version metadata.

```python
from tensorizer import ArchiveReader, ShardedArchiveReader, TensorSelection, compose_archive

with ArchiveReader("base.tza") as base, ShardedArchiveReader("head.tzm") as head:
    compose_archive(
        "model.tza", {"base": base, "head": head},
        [TensorSelection("base", "module.encoder.weight", "encoder.weight"),
         TensorSelection("head", "classifier.bias", "head.bias")],
        compression="zlib",
    )
```

The composer rejects duplicate output names, checks each selected payload,
then verifies the staged archive before replacing the destination. Optional
`TensorSelection.sha256` values pin logical tensor bytes. With the same
encoder, repeated plaintext exports with the same ordered selection, tensor
bytes, metadata, and codec produce identical files. When any selected source
is encrypted, supply an output encryption key or explicitly authorize
plaintext output.

For repeated conversions, save the selections in a version 1 JSON plan.
Source paths are relative to the plan directory. A native shard source can
also specify `manifest_sha256` for the exact manifest file.

```json
{
  "version": 1,
  "sources": {
    "base": {"format": "archive", "path": "base.tza"},
    "head": {"format": "shards", "path": "head.tzm"}
  },
  "tensors": [
    {"source": "base", "tensor": "module.encoder.weight", "output": "encoder.weight"},
    {"source": "head", "tensor": "classifier.bias", "output": "head.bias"}
  ]
}
```

```sh
tensorizer compose-archive compose.json model.tza --compression zlib
```

An encrypted source uses `--source-key SOURCE KEY_FILE`, where `SOURCE` is
its label in the plan. Use `--output-key-file` to encrypt the result or
`--plaintext-output` to explicitly authorize a plaintext result.

Python compositions also accept a pinned `RemoteSafetensorsIndexReader`.
An S3 publication receipt supplies the trusted index, shard header, and
tensor digests. A manually configured reader needs the same pins. A selection
can supply its own payload SHA-256 when the reader lacks that tensor digest.

```python
from tensorizer import TensorSelection, compose_archive, load_s3_safetensors_receipt

receipt = load_s3_safetensors_receipt("published.receipt.json", expected_sha256=trusted_receipt_sha256)
with receipt.open_reader() as published:
    compose_archive(
        "encoder.tza", {"published": published},
        [TensorSelection("published", "model.encoder.weight", "encoder.weight")],
    )
```

## Split a checkpoint into independently readable shards

`split_archive` streams tensors into native indexed shards from a local archive
path or an open `ArchiveReader`, `ShardedArchiveReader` (including remote
shards), or `DeltaArchiveReader`. Each shard fits its uncompressed payload budget, and tensor order
determines placement. A tensor must fit in one shard. The total file size also
includes the archive index, framing, and any compression overhead.

```python
from tensorizer.shards import ShardedArchiveReader, split_archive

split_archive("model.tza", "model.tzm", max_shard_bytes=64 << 20, compression="zlib")
with ShardedArchiveReader("model.tzm") as checkpoint:
    checkpoint.verify(["weight"])
    state = checkpoint.load_state_dict(["weight", "bias"])
```

```sh
tensorizer split-archive model.tza model.tzm --max-shard-bytes 67108864 --compression zlib
tensorizer verify-shards model.tzm weight bias
```

Both commands accept selected tensor names as positional arguments.
`split-archive --key-file` opens an encrypted source and
`--output-key-file` sets a new destination key. Use `--plaintext-output` to
explicitly decrypt the output, and `verify-shards --key-file` to check an
encrypted checkpoint.

Reshard a selected remote checkpoint using a pinned manifest digest. Range
mode checks the selected tensor digests and transfers their encoded ranges
and the shard indexes. It skips untouched shards.

```sh
tensorizer split-archive s3://bucket/model.tzm encoder.tzm encoder.weight \
  --s3 --source-shards --range-only --manifest-sha256 "$MANIFEST_SHA256" \
  --max-shard-bytes 67108864
```

In Python, an open reader stays under the caller's ownership. Set
`destination_encryption_key` or `plaintext_output=True` when passing an open
encrypted reader. A local archive path can reuse `source_encryption_key`
automatically.

The manifest records each shard's exact file size and SHA-256, its tensor
order and metadata, and the checkpoint's module metadata. The reader opens
only the shards selected by the request. It checks each opened shard against
the manifest and verifies selected tensors as it reads them. Use
`checkpoint.shard_files` to open any member separately with `ArchiveReader`.
Keep the manifest and its sibling generation directory together when moving a
checkpoint. For repeated selections from the same local shard, set
`cache_verified_shards=True` on `ShardedArchiveReader`. It retains up to
32 verified file revisions and repeats the complete shard hash when a file's
identity or timestamps change. The index and selected tensor digests are
checked on every read.

Publication checks the staged shard indexes, reads back each tensor to verify
its logical checksum, and checks the staged manifest against its planned
contents. It then installs the manifest with an atomic hard link and a
create-only destination rule. Use a filesystem with
hard-link support.
`cancel` accepts an event and discards incomplete shards before publication.
Encrypted source archives carry their key to the destination by default.
Set `destination_encryption_key` to rotate the key or encrypt plaintext
input. The resulting manifest and all shards use the same key.

### Load module weights directly from shards

```python
with ShardedArchiveReader("model.tzm") as checkpoint:
    checkpoint.load_into_module(model, prefixes="encoder", device="cpu")
```

The sharded reader uses the same selection, dtype, placement, and rollback
rules as [loading module weights from one archive](#select-and-load-module-weights).
It verifies each required shard's file digest once and waits for all checks
before updating the model. Tied keys can require additional shards even when
only one key was selected. Encrypted checkpoints protect the temporary files
used to prepare and roll back in-place updates.

Pass `prefetch_workers=3` to `ShardedArchiveReader` to check several local shard
files concurrently during model loading. The reader still parses one shard
index at a time and streams tensor ranges into the existing transactional
loader. The default uses one worker. Measure the effect on your filesystem,
since hashing in parallel uses more CPU and may slow down already-cached reads.

### Open a sharded checkpoint over HTTP or S3

```python
from tensorizer import RemoteShardedArchiveReader

with RemoteShardedArchiveReader("https://storage.example/model.tzm", http=True) as checkpoint:
    checkpoint.load_into_module(model, prefixes="encoder", device="cpu")
```

Use `s3=True` for an `s3://` manifest. A requested tensor first causes its shard
to be streamed to a bounded temporary spool. The reader checks the full shard
digest and its tensor index before exposing values. Untouched shards require no
reads. Keep the shard generation directory next to the manifest and use a
trusted manifest or a shared encryption key to establish the expected digests.
Set `max_shard_bytes` to cap a single download and `spool_memory_bytes` to choose
when spooling moves from memory to a temporary file.

```sh
tensorizer verify-shards https://storage.example/model.tzm encoder.weight --http
```

For selective access within large shards, provide a trusted SHA-256 of the
manifest file and use `range_only=True` or `--range-only`. The reader checks
each opened shard's index against the trusted manifest, pins its transport
revision, and verifies the selected tensor payloads. It reads the native
index and the byte ranges needed by the selection. An encrypted shard also
reads and authenticates the surrounding encryption blocks. The default mode
verifies each opened shard's complete physical contents.
When using `iter_bytes` directly, exhaust the iterator to complete the logical
tensor digest check before publishing its output.

```sh
tensorizer verify-shards https://storage.example/model.tzm encoder.weight \
  --http --range-only --manifest-sha256 "$MANIFEST_SHA256"
tensorizer merge-shards https://storage.example/model.tzm encoder.tza encoder.weight \
  --http --range-only --manifest-sha256 "$MANIFEST_SHA256"
```

Distribute the manifest SHA-256 separately from the download URL. For versioned
S3 publications, use the exact manifest version and its SHA-256 from the
publication receipt. `merge_sharded_archive` accepts an open remote shard reader
and publishes the local archive only after its selected tensors verify.

### Assemble shards into one archive

```sh
tensorizer merge-shards model.tzm selected.tza weight bias --compression zlib
tensorizer verify selected.tza
```

`merge_sharded_archive` and `merge-shards` stream selected tensors in the
requested order. Omit the names to assemble the entire checkpoint in manifest
order. The output retains module metadata. The staged archive is verified before
it replaces the destination, so a failed merge preserves an existing output.

Use `--key-file` for protected inputs. The source key is reused by default.
Use `--output-key-file` to set a new key or `--plaintext-output` to explicitly
remove encryption from the new archive.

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

### Convert a PyTorch training checkpoint

The [structured checkpoint guide](docs/structured-checkpoints.md) demonstrates
typed paths, tied views, allocation budgets, and remote selection checks.

Use the structured checkpoint commands for nested state such as a model's
state dictionary, optimizer state, and training progress.

```sh
tensorizer import-torch-checkpoint training.pt training.tza --compression zlib
tensorizer export-torch-checkpoint training.tza restored.pt
```

The Python APIs are `import_torch_checkpoint`, `export_torch_checkpoint`,
`save_torch_checkpoint`, and `load_torch_checkpoint`. Native structured
checkpoints use a versioned data-only graph with one payload per PyTorch
storage. A round trip preserves dict and `OrderedDict` entries and order,
module `_metadata`, lists, tuples, `torch.Size`, primitive values, repeated
containers and tensors, and same-dtype strided tensor views. The importer
moves serialized tensors to CPU. The native loader restores supported tensor
dtypes, offsets, strides, and `requires_grad` flags. It allocates only the
distinct shared storages, including storage bytes outside individual views.
Use `--max-storage-bytes` or `max_storage_bytes` to limit their combined size.

Import accepts uncompressed ZIP checkpoints written with the default
`torch.save` pickle protocol. It checks references against PyTorch's built-in
allowlist and uses `weights_only=True` on PyTorch 2.6 or later. PyTorch's
weights-only loader still has resource and memory-safety
limitations. Use a current patched release. [PyTorch serialization documentation](https://docs.pytorch.org/docs/2.15/notes/serialization.html#weights-only-security) · [PyTorch 2.6 security fix](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)

Cyclic graphs, arbitrary Python objects, tensor subclasses, mixed-dtype
shared storage, and non-strided layouts are unsupported. Export writes a
standard unencrypted PyTorch file. If the native input uses `--key-file`, add
`--plaintext-output` to explicitly authorize that conversion.

#### Load selected checkpoint branches

`TorchCheckpointReader` validates the complete native manifest when it opens
a local, HTTP(S), or S3 archive. Use `read` for one subtree or `read_many` for
several paths in a single call. An empty path selects the entire checkpoint.

```python
from tensorizer import TorchCheckpointReader

with TorchCheckpointReader("training.tza", max_storage_bytes=64 << 20) as checkpoint:
    weights = checkpoint.read(["model"])
    step, average = checkpoint.read_many([
        ["optimizer", "state", 0, "step"],
        ["optimizer", "state", 0, "exp_avg"],
    ])
```

Mapping keys use their exact type. The integer `0` and the string `"0"` address
different keys. Lists and tuples take nonnegative integer indices. Joint reads
preserve shared storage and repeated objects across the returned branches. The
storage budget counts entire backing storages once per call, including bytes
outside a selected view. `max_index_bytes` sets the native index byte limit.
`max_storage_bytes` bounds selected tensor storage allocation.

```sh
tensorizer export-torch-checkpoint training.tza weights.pt --path '["model"]'
tensorizer export-torch-checkpoint https://host.example/training.tza state.pt --http \
  --path '["model"]' --path '["optimizer","state",0,"step"]'
```

One `--path` exports its subtree. Repeated `--path` options export a tuple in
that order. Selected backing storages pass digest verification. Skipped
storages are outside the verification scope of a selective read. Encrypted
archive framing can require fetching adjacent bytes in the same authenticated
block. Use a whole checkpoint load or archive verification to check all
payloads.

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

### Verify a tensor row selection

Build a page index from a trusted local checkpoint and keep the SHA-256 value
printed by the command. Use that value when opening the same archive locally
or over HTTP/S3.

```sh
tensorizer build-row-index model.tza model.rows encoder.weight --page-bytes 65536
tensorizer read-rows https://storage.example/model.tza model.rows encoder.weight \
  127 130 selected.tza --http --index-sha256 "$EXPECTED_ROW_INDEX_SHA256"
```

The reader uses the half-open first-axis range `[127, 130)` and checks the
index digest, its binding to the exact archive layout, and every page needed
for the selected rows. It allocates the selected tensor, and `read-rows` saves
it under the original name. The page reader supports raw entries with a row
axis in plaintext and AES-GCM archives.

```sh
tensorizer build-row-index model.tze model.rows encoder.weight \
  --page-bytes 65536 --key-file model.key
tensorizer read-rows https://storage.example/model.tze model.rows encoder.weight \
  127 130 selected.tze --http --key-file model.key \
  --index-sha256 "$EXPECTED_ROW_INDEX_SHA256"
```

For an encrypted source, both commands use the same 32-byte key. The row
index and CLI output remain encrypted. The printed digest covers the stored
index ciphertext, and the decrypted index binds its page digests to the
archive's authenticated framing and logical tensor layout. Repacking or
re-encrypting an archive requires a new row index. An invalid key fails
authentication before a slice is written. The reader fetches the encrypted
blocks needed to authenticate the selected pages.

In Python, pass `encryption_key=` to `build_row_index`, `ArchiveReader`,
and `TensorRowReader` for encrypted row access.

### Prefetch ranges in parallel

Bulk loading, verification, and meta model hydration support opt-in range
prefetch for local, HTTP(S), and S3 archives. Pass `prefetch_workers` to
`ArchiveReader` or `load_state_dict`, or use `--prefetch-workers` with
`verify` and `unpack`. The default of one uses sequential reads.

```python
with ArchiveReader("https://storage.example/model.tza", http=True, prefetch_workers=3) as archive:
    state = archive.load_state_dict(["weight", "bias"])
```

```sh
tensorizer verify model.tza --prefetch-workers 3
```

The reader keeps requested order and at most one 1 MiB logical range per
worker, with a limit of eight workers. It verifies each tensor after decoding
and authenticates encrypted blocks in a separate cache per worker. Worker
connections stay pinned to the original object ETag and, for S3, any known
version ID. Supplied S3 clients must be safe to use from multiple threads.
Local workers use POSIX positional reads on the original open file. Use atomic
replacement to publish a new local archive while other readers are active.

#### Stream one verified tensor at a time

Use `iter_tensors` when the consumer can process or release each tensor as it
arrives. It yields `(name, tensor)` in the requested order, or in archive
order when the selection is omitted. Each yielded tensor is already decoded
and verified. Remaining selected ranges can be fetched in the background.

```python
from contextlib import closing

with ArchiveReader("model.tza") as archive:
    with closing(archive.iter_tensors(["weight", "bias"], prefetch_workers=2)) as tensors:
        for name, tensor in tensors:
            consume(name, tensor)
```

The iterator materializes one tensor per step and shares the same range and
worker limits as bulk loading. With one worker, unencrypted HTTP and S3
streams batch adjacent selected payloads in one range of up to 1 MiB.
Gaps in the selection start a new request. With one worker, a local raw
unencrypted stream fills each NumPy array or PyTorch tensor directly using
bounded file reads. Separate positional cursors keep interleaved streams
independent where positional reads are available. The reader checks all names
before reading payloads. A corrupt tensor raises before it is yielded, and earlier yielded
tensors can still be used. Separate iterators can be interleaved on the same
archive. Close an iterator when stopping early to cancel reads that have not
started and release its connections. Closing the archive also closes active
iterators. Redis uses one worker.

Local and remote shard readers also offer `iter_tensors`. A run of consecutive
selections in the same shard shares one open reader. A selection can revisit a
shard in any order, and skipped shards stay unopened. Set
`shard_prefetch_workers=2` on a local shard iterator to verify the next selected
shard concurrently. The iterator opens one shard by default and always yields
in the requested order. Use `prefetch_workers` for byte ranges within a shard,
or use one worker for shards spooled entirely in memory. Remote range mode
prefetches within the pinned shard object.

#### Stream directly into NumPy

Use `iter_numpy_arrays` for consumers that work with NumPy arrays. The reader
decodes and verifies each selected payload directly into one writable CPU
array, preserving shape and dtype. It uses the same ordered and bounded
range workers as `iter_tensors`. Local and remote sharded readers provide
the same API and open only shards containing selected arrays.

```python
from contextlib import closing

with ArchiveReader("model.tza") as archive:
    with closing(archive.iter_numpy_arrays("encoder.weight")) as arrays:
        name, weights = next(arrays)
```

For dtypes without a native NumPy representation, such as PyTorch bfloat16,
pass `allow_opaque=True`. The resulting fixed-width void array preserves the
logical shape and little-endian bytes. The original dtype remains available
as `archive.info(name).dtype`.

## Read an archive directly from S3

Install `tensorizer[s3]` and configure credentials and a region for the AWS
SDK. Supply an S3 URI with a bucket and a percent-encoded object key. An
optional `versionId` selects a specific version. Python callers can use
`s3_client` to supply their own SDK client. The caller retains ownership of
that client.

```python
from tensorizer import ArchiveReader

with ArchiveReader("s3://example-models/checkpoints/model.tza", s3=True) as archive:
    weight = archive["weight"]
```

```sh
tensorizer list s3://example-models/checkpoints/model.tza --s3
tensorizer verify s3://example-models/checkpoints/model.tze --s3 --key-file model.key
```

The SDK reads the object metadata first. Each payload request includes
`If-Match` and reads at most 1 MiB. The reader checks the returned range,
object size, ETag, and recorded version. When loading several adjacent plaintext
tensors together, one bounded request can cover their selected payloads. The
same option works for `unpack` and `repack`, with local output paths.
[S3 conditional reads](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-reads.html)

### Publish a verified archive to S3

Publish an existing local archive with a SigV4 SDK client that supports S3
conditional writes and SHA-256 checksums. The default creates an object only
when its key is absent. To replace an object, supply its current quoted ETag.
[S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)

```sh
tensorizer publish-s3 model.tza s3://example-models/checkpoints/model.tza
tensorizer publish-s3 model.tza s3://example-models/checkpoints/model.tza --if-match '"current-etag"'
```

```python
from tensorizer import publish_s3_archive

result = publish_s3_archive("model.tza", "s3://example-models/checkpoints/model.tza")
print(result.sha256, result.version_id)
```

Publication copies the source to a private temporary file and verifies the
archive before sending data. It uses a single conditional PUT through 32 MiB.
Larger archives use multipart upload with SHA-256 checksums and a conditional
completion request. `--multipart-threshold-mib` and `--part-size-mib` adjust
the cutoff and target part size. The SDK request bodies stream in chunks of at
most 1 MiB. Encrypted archives are uploaded byte for byte. Supply `--key-file`
to verify their contents before upload.

The result includes the exact byte length, raw SHA-256, ETag, part count, and
version ID when S3 supplies one. Publication requires read permission because
the client reads the acknowledged version back and checks its full SHA-256.
On a post-publication verification error, the acknowledged object remains in
place.

Pass a Python event as `cancel` to stop while preparing the source or between
multipart requests. A running SDK request can finish before cancellation takes
effect. If multipart publication stops before completion, the publisher
aborts the upload by its ID.
[S3 multipart abort behavior](https://docs.aws.amazon.com/AmazonS3/latest/API/API_AbortMultipartUpload.html)

### Publish a sharded checkpoint to S3

```sh
tensorizer publish-s3-shards model.tzm s3://example-models/checkpoints/model.tzm
tensorizer verify-shards s3://example-models/checkpoints/model.tzm weight --s3
```

The publisher stages one shard at a time. It checks the shard bytes and tensor
index against the local manifest, uploads each shard with a create-only
condition, and verifies the resulting object by reading it back. The manifest
retains its original relative directory and is published after the shard
checks finish. Its default condition is create-only, with verified reuse of
an existing byte-identical manifest. Use `--if-match` with the manifest's
current quoted ETag to publish a different generation at the same URI.
`--key-file` verifies encrypted sources while preserving their ciphertext.

An error before the final manifest write leaves the destination manifest in
place. Successfully uploaded generation objects can remain after an error
and can be reused after exact readback on retry. Older manifests and readers
can still reference their own shard generations. A lost response or failed
readback after the final write leaves its outcome unconfirmed, so a retry
checks the current object before writing.
[S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)

In Python, `publish_s3_shards` returns the manifest's verified identity and
the ordered shard identities, including each object's byte length, SHA-256,
ETag and version ID when recorded. Use `reused_shards` and `reused_manifest`
to inspect verified objects reused by the publication.

## Cache an archive in Redis

Install `tensorizer[redis]` and use a URI of the form
`redis://host:port/database/archive`. Percent-encode non-ASCII characters and
reserved URI characters in the archive name. Use `rediss` for a TLS connection.
Python callers can pass their own binary-response Redis client as
`redis_client` for connection configuration and credentials.

```sh
tensorizer publish-redis model.tza redis://localhost:6379/0/model
tensorizer verify redis://localhost:6379/0/model --redis
```

```python
from tensorizer import ArchiveReader, publish_redis_archive

location = "redis://localhost:6379/0/model"
publish_redis_archive("model.tza", location, overwrite=True)
with ArchiveReader(location, redis=True) as archive:
    weight = archive["weight"]
```

Publication streams 256 KiB chunks in batches of at most 1 MiB into a temporary
hash, verifies the staged archive, and atomically moves it to the public name. The default preserves
an existing archive. Supply `--overwrite` to replace it. Readers pin the
generation at open time. If a writer replaces it, the reader reports an
integrity error and a new reader can open the updated archive. Encrypted
archives remain encrypted in Redis. Supply `--key-file` to verify or read them.
The Redis client needs the commands used by the bounded reads and publication
scripts. [Redis scripting](https://redis.io/docs/latest/develop/programmability/eval-intro/)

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

## Import a Tensorizer 2.x checkpoint

Use `import-legacy` to stream materialized tensors from the earlier
CoreWeave format into the current archive. The importer validates the legacy
directory, tensor headers, payload lengths, SHA-256, and recorded CRC32 before
publishing the output. Compatibility has been checked against checkpoints
emitted by Tensorizer 2.12.1 in wire versions 1, 2, and 5. The reader also
accepts materialized dense records in version 4.

```sh
tensorizer import-legacy legacy.tensors model.tza --compression zlib
tensorizer import-legacy legacy.tensors model.tze layer.weight --key-file model.key
```

```python
from tensorizer import LegacyArchiveReader, migrate_legacy_archive

with LegacyArchiveReader("legacy.tensors") as source:
    source.verify(["layer.weight"])
    weight = source["layer.weight"]

migrate_legacy_archive("legacy.tensors", "model.tza", names=["layer.weight"])
```

Use `--http` or `--s3` to migrate directly from a remote object to a local
archive. The legacy reader validates the directory and headers, and transfers
only the selected tensor payloads. HTTP reads use a pinned strong ETag. S3
reads pin the object version when the service provides one and check its ETag.
Python exposes the same transport flags on both legacy entry points.

```sh
tensorizer import-legacy s3://bucket/model.tensors encoder.tza encoder.weight --s3 --lazy-headers
```

For plaintext archives, `--lazy-headers` or `lazy_headers=True` validates the
complete index and file terminator, then checks individual headers on demand.
This reduces remote requests when selecting a few names. Eager validation is
the default and checks every tensor header. A lazy reader's `verify()` checks
all headers and payloads.

The key option encrypts the new archive. The legacy reader supports flat tensor
names and module parameter or buffer paths. It normalizes root-module names
such as `.weight` to standard state-dictionary names such as `weight`.
Nested containers require export through Tensorizer 2.x. Its legacy Redis key
layout uses a separate representation.
[CoreWeave Tensorizer 2.x](https://github.com/coreweave/tensorizer/tree/27ecd6d44e7cad112070ce8ab2660a48213a63f0)

### Import an encrypted checkpoint

Install the `legacy-encryption` extra and supply the original 32-byte binary key
for a Tensorizer 2.x wire-version 3, 4, or 5 archive using XSalsa20-Poly1305
blocks or sequential records. Each block in the block format is at most
2 MiB. A sequential record has one tag for the whole tensor, so the reader
authenticates it as one message before yielding bytes. Its default size limit
is 16 MiB. Set `--max-sequential-bytes` or the Python `max_sequential_bytes`
argument to budget for a larger message and the crypto backend's temporary
copies. The reader checks the first protected message on open, then verifies
the messages and complete legacy tensor digest for each selected tensor.
Encrypted wire version 5 can use wide index fields for long dimensions.

```sh
python -m pip install '.[encryption,legacy-encryption]'
tensorizer import-legacy legacy.tensors model.tze --source-key-file legacy.key
tensorizer import-legacy legacy.tensors rotated.tze --source-key-file legacy.key --key-file model.key
tensorizer import-legacy legacy.tensors rotated.tze --source-password-file legacy.pass --key-file model.key
```

Use `LegacyArchiveReader(path, encryption_key=key)` for direct reading, or
`migrate_legacy_archive(source, destination, source_encryption_key=key)` to
convert. The destination uses the current encrypted format and retains the
source key unless you supply a destination key. Use `--plaintext-output` or
`plaintext_output=True` to export an unencrypted archive. That path needs only
the `legacy-encryption` extra.

For a password-derived archive, pass `LegacyArchiveReader(path, password=value)`
or `source_password=value` to the migration API. Text values are encoded as
UTF-8. The CLI reads the password file verbatim, including any newline. Passwords
may contain 1 to 4,096 bytes. The reader requires one consistent set of
Argon2id parameters across the protected tensors and derives the key once,
with a limit of four passes and 256 MiB of memory. An exact binary source key
can read an archive whose recorded derivation cost exceeds those limits.
Password-based migration requires an explicit destination key or a plaintext
export. [PyNaCl key derivation](https://pynacl.readthedocs.io/en/latest/password_hashing/)

Legacy authentication covers the payload blocks. The legacy directory and
tensor descriptors use unkeyed hashes, so obtain the checkpoint and its
reference digest from a trusted source. The reader requires an authenticated,
nonempty payload to validate an input key or password.
[Legacy encryption specification](https://github.com/coreweave/tensorizer/blob/27ecd6d44e7cad112070ce8ab2660a48213a63f0/docs/encryption.md)

### Preserve metadata-only tensors

Wire versions 4 and 5 can store a nonempty tensor's shape and dtype without
its values. Upstream produces zero-filled CPU tensors for these records.
Opt in with `LegacyArchiveReader(path, preserve_metadata=True)` to get
PyTorch meta tensors for these descriptors. Their `info(name).metadata_only`
field is true and `info(name).stored_nbytes` is zero. Empty shapes with zero
logical bytes remain ordinary empty tensors.

```sh
tensorizer import-legacy legacy.tensors model.tza --preserve-metadata
```

Migration verifies the metadata-only record headers and stores selected
descriptors in `archive.state_metadata["__tensorizer_legacy__"]`. Its
`metadata_only` list contains the name, dtype, shape, logical byte length, and
legacy digest for each descriptor, alongside the source `wire_version`.
The destination tensor table contains only tensors with serialized values
and ordinary empty tensors. Applications loading model weights must supply
values for the metadata-only names. Use `preserve_metadata=True` in
`migrate_legacy_archive` to request the same behavior in Python.
[PyTorch meta device](https://pytorch.org/docs/stable/meta.html)

## Export a Tensorizer wire v5 checkpoint

```sh
tensorizer export-legacy model.tza checkpoint.tensors weight bias
```

`export_legacy_archive("model.tza", "checkpoint.tensors")` streams an indexed
archive into a checkpoint readable by CoreWeave's wire v5 reader. It verifies
each selected source tensor, writes legacy checksums, and replaces the local
destination only after the complete export succeeds. Use `names=` to select
records and pass `http=True`, `s3=True`, or `redis=True` for a remote source.
[Upstream writer and reader](https://github.com/coreweave/tensorizer/blob/27ecd6d44e7cad112070ce8ab2660a48213a63f0/tensorizer/serialization.py)

Dotted names are literal by default. Pass
`tensor_paths={"layer.0.weight": ["layer", 0, "weight"]}` to place selected
tensors in upstream mappings and sequences. Sequence indexes must be
consecutive from zero. Each branch uses one key type and each leaf has a
unique path. The CLI accepts the same mapping as a JSON file through
`--tensor-paths`. The file contains a state dictionary, whose wire
representation has no fields for the indexed archive's module version metadata.

Metadata-only records imported from a legacy checkpoint can be exported as
zero-byte descriptors with `preserve_metadata=True`. Upstream fills their
values with zeros when loading to CPU. This option preserves the wire
descriptors, so select only materialized tensors if downstream training
expects usable weights. Wire v5 requires at least one tensor, and the
upstream reader rejects zero-byte records with opaque dtypes such as
`bfloat16`.

Install `tensorizer[legacy-encryption]` for raw-key encrypted output with
2 MiB XSalsa20-Poly1305 blocks. An encrypted indexed source retains
encryption with its source key by default. Set `encryption_key=` to choose a
different raw destination key, or `plaintext_output=True` to explicitly
write plaintext. The CLI takes separate `--key-file` and `--output-key-file`
arguments, with `--plaintext-output` for a plaintext destination. The
1 MiB index and 128 KiB tensor header budgets also
bound the number of encrypted blocks per tensor. Wire v5 authenticates
payload blocks and stores the tensor paths and descriptors in plaintext.
[Upstream encryption format](https://github.com/coreweave/tensorizer/blob/27ecd6d44e7cad112070ce8ab2660a48213a63f0/docs/encryption.md)

## Convert local Safetensors files

```sh
tensorizer import-safetensors model.safetensors model.tza --compression zlib
tensorizer export-safetensors model.tza selected.safetensors layer.weight layer.bias
```

Both commands stream payloads and preserve dtype, shape, exact little-endian
bytes, and the Safetensors string metadata map. With no selection, they use
lexicographic tensor-name order. A native archive created by importing a
Safetensors file retains the original string metadata for re-export. The
Safetensors format requires materialized tensors. Resolve meta descriptors
to actual weights before exporting them.

`--key-file` encrypts the native destination on import and opens the native
source on export. Export of a protected native archive requires
`--plaintext-output`. The conversion checks the index and streamed bytes
before replacing the destination. In Python, use `import_safetensors` and
`export_safetensors`. The export API also accepts a replacement string metadata
mapping. [Safetensors wire format](https://github.com/huggingface/safetensors#format)

### Import and export Safetensors shard indexes

```sh
tensorizer import-safetensors-index model.safetensors.index.json model.tza --compression zlib
tensorizer export-safetensors-index model.tza model.safetensors.index.json \
  --max-shard-bytes 67108864
```

The index uses the Hugging Face `weight_map` and `metadata.total_size` fields.
Local import validates relative paths and the tensor inventories of all referenced
shards before copying selected ranges. Export packs whole tensors under the
logical payload budget, verifies the completed shard group, and then replaces
the index. Keep its relative shard directory together with the index when
moving an export. Both commands accept selected tensor names. Use `--key-file`
to read or create the native encrypted archive. Export from an encrypted
archive requires `--plaintext-output`. The Python equivalents are
`import_safetensors_index` and `export_safetensors_index`.

The exporter also accepts an open native shard reader. It streams selected
tensors directly into Safetensors files and verifies the completed generation
before publishing its index. Consecutive tensors from one source shard share
the same open reader, even when they go to different output files.

```python
from tensorizer import ShardedArchiveReader, export_safetensors_index

with ShardedArchiveReader("model.tzm") as checkpoint:
    export_safetensors_index(
        checkpoint, "encoder.safetensors.index.json",
        names=["encoder.weight", "encoder.bias"], max_shard_bytes=64 << 20,
    )
```

An open `RemoteShardedArchiveReader` works the same way. Its range mode uses
the trusted native manifest to verify only the selected source tensors, so the
export can stream from remote storage without a merged staging archive.

```sh
tensorizer export-safetensors-index model.tzm encoder.safetensors.index.json \
  encoder.weight encoder.bias --sharded-source --max-shard-bytes 67108864
tensorizer export-safetensors-index https://storage.example/model.tzm encoder.safetensors.index.json \
  encoder.weight encoder.bias --sharded-source --http --range-only \
  --manifest-sha256 "$TRUSTED_MANIFEST_SHA256" --max-shard-bytes 67108864
```

Use `--s3` for an S3 manifest. An encrypted native source requires its key
and the same explicit plaintext-output option as a single native archive.

#### Read selected remote Safetensors shards

```sh
tensorizer import-safetensors-index https://host.example/model.safetensors.index.json \
  selected.tza encoder.weight encoder.bias --http --index-sha256 "$TRUSTED_INDEX_SHA256"
```

Use `--s3` for an `s3://` index. The reader opens only shards that own the
requested tensors. It validates each chosen shard's complete header against
the weight map, then reads only the requested payload ranges. HTTP members
are fetched from the same origin and index directory with the index query
omitted. S3 members remain in the index bucket and key prefix. A version ID
on the index applies to the index alone. Each selected shard gets its own
pinned ETag and, when available, S3 version ID.

```python
from tensorizer import RemoteSafetensorsIndexReader

with RemoteSafetensorsIndexReader(
    "https://host.example/model.safetensors.index.json", http=True,
    expected_index_sha256=trusted_index_digest,
) as checkpoint:
    weights = checkpoint.load_state_dict(["encoder.weight", "encoder.bias"])
model.load_state_dict(weights, strict=False)
```

`load_state_dict` preserves explicit tensor order, checks individual and
combined tensor allocation limits, and materializes only the selected values.
`write_archive` streams selected values without materializing tensors. Native
Safetensors headers specify offsets and tensor metadata. Supply an independent
`shard_identities` mapping using `SafetensorsShardIdentity`, or a
`tensor_sha256` mapping covering every requested tensor, to check against
trusted revision or content identities. A shard identity can also anchor the
SHA-256 of the exact wire header, including its length prefix. An index SHA-256 authenticates the
index bytes. Unopened shards and their contribution to the full checkpoint
size remain outside a selective read's verification scope.
[Hugging Face index format](https://huggingface.co/docs/huggingface_hub/en/package_reference/serialization#huggingface_hub.split_torch_state_dict_into_shards)

#### Load directly into a PyTorch module

Use `load_into_module` to stream chosen remote Safetensors weights into an
existing module or a module constructed on PyTorch's meta device.

```python
with RemoteSafetensorsIndexReader(index_url, http=True) as checkpoint:
    checkpoint.load_into_module(
        model, prefixes=["encoder", "lm_head"], device="cpu"
    )
```

`names` selects individual weights and `prefixes` selects dotted module
paths. `dtype_policy="exact"` requires matching dtypes and
`dtype_policy="floating"` allows real floating-point casts. The reader verifies
the selected payloads before updating registered parameters or buffers. It
stages existing values through temporary storage for rollback and keeps
parameter identity where tensors stay on their current device. Meta tensor
replacements are registered after the checks succeed. Payloads stream into
candidate allocations or journals in bounded chunks.
The selection byte limit applies separately to source bytes and unique
target tensor bytes.

Hugging Face checkpoints can omit a repeated tied name. By default this
loader accepts that omission when the target already registers the same
parameter or buffer object under a name present in the index. Set
`allow_missing_tied=False` to require every selected name to be present.
If several names for a tie are stored, their raw dtype and bytes must agree,
including aliases outside an explicit selection.

#### Publish Safetensors shards to versioned S3

```sh
tensorizer publish-s3-safetensors model.tza \
  s3://published-models/checkpoints/model.safetensors.index.json \
  --max-shard-bytes 67108864 --receipt model.receipt.json
```

Add tensor names to publish a subset, or omit them to publish the complete
archive. The publisher stages and verifies one shard at a time. Shard keys
contain their content SHA-256. The publisher creates each shard conditionally
or reuses a byte-identical object, verifies each exact S3 version, then
conditionally writes the Hugging Face index. Use `--if-match` with the
current index ETag to replace it. The bucket must return non-null object
version IDs. [S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html) · [S3 versioned objects](https://docs.aws.amazon.com/AmazonS3/latest/userguide/versioning-workflows.html)

```python
from tensorizer import load_s3_safetensors_receipt, publish_s3_safetensors

receipt = publish_s3_safetensors(
    "model.tza", "s3://published-models/checkpoints/model.safetensors.index.json",
    max_shard_bytes=64 << 20,
)
receipt_sha256 = receipt.write_receipt("model.receipt.json")

# Use the digest recorded through a trusted channel when restoring later.
saved = load_s3_safetensors_receipt(
    "model.receipt.json", expected_sha256=receipt_sha256
)
with saved.open_reader() as checkpoint:
    checkpoint.load_into_module(model, prefixes="encoder")
    checkpoint.write_archive("encoder.tza", names=["encoder.weight", "encoder.bias"])
```

```sh
tensorizer inspect-s3-safetensors-receipt model.receipt.json \
  --receipt-sha256 "$TRUSTED_RECEIPT_SHA256"
tensorizer restore-s3-safetensors model.receipt.json encoder.tza \
  encoder.weight encoder.bias --receipt-sha256 "$TRUSTED_RECEIPT_SHA256"
```

The inspector works offline. The loader also accepts earlier unversioned
`publish-s3-safetensors` JSON receipts. Restoring uses the exact index and
shard versions from the receipt, even when their current keys have changed.
It checks the index against its complete set of pins and fetches headers and
payload byte ranges for the chosen tensors. The restore publishes the local
archive only after all selected payload digests match. Omit tensor names for
a full restore. Reading through `saved.open_reader().iter_bytes(...)`
requires exhausting the iterator to complete the tensor digest check. Closing
an iterator early stops further reads.

A failure before the index write leaves the prior index in place. Completed
immutable shards can be reused on retry. An incomplete multipart upload is
aborted. If S3 accepts the index write and readback fails, the API reports
the verification failure so the caller can reconcile the destination.
Publishing from a protected native archive requires `--key-file` and
`--plaintext-output` to authorize a standard Safetensors export.

#### Verify remote Safetensors row slices

Build a row catalog once for tensors that are often read in slices. Catalog
construction reads each named tensor in full and verifies its SHA-256 from the
receipt. Keep the printed catalog fingerprint with the publication receipt in
a trusted channel.

```sh
tensorizer build-safetensors-row-catalog model.receipt.json model.rows \
  embedding.weight --block-bytes 65536 --receipt-sha256 "$TRUSTED_RECEIPT_SHA256"
tensorizer read-safetensors-rows model.receipt.json model.rows embedding.tza \
  embedding.weight 128 256 --catalog-sha256 "$TRUSTED_CATALOG_SHA256"
```

The read checks the index digest, exact Safetensors wire header, tensor offsets,
and SHA-256 for every block that intersects the half-open row interval. It
fetches the whole intersecting blocks, then copies only the requested rows.
The publication receipt pins the exact S3 versions. With
`--http`, pass an HTTP(S) index URL as the first argument. The same catalog
works on a byte-identical mirror with matching index and shard headers.

In Python, borrow an open receipt or HTTP reader with
`SafetensorsRowReader(checkpoint, "model.rows", expected_sha256=digest)`. Its
`read_rows("embedding.weight", 128, 256)` returns a contiguous CPU tensor.
`write_archive` streams the slice and replaces the output only after every
required block verifies. Catalog and block bounds are limited to 32 MiB and
1 MiB respectively. A catalog authenticates only the names indexed into it
and the blocks fetched for a given slice.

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
