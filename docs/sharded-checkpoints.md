# Split and restore native shards

Use a sharded checkpoint to publish a manifest for several independent
archives. Restore a selection without assembling a single large archive.

## Save a state dictionary directly as shards

Use `save_sharded_state_dict` to write a PyTorch state dictionary directly
into a shard generation. The budget counts each tensor's uncompressed bytes.
The manifest preserves state order and module metadata, and is published
after the member indexes and tensor payloads pass verification.

```python
from torcharchive import save_sharded_state_dict

save_sharded_state_dict(
    model.state_dict(),
    "model.tzm",
    max_shard_bytes=64 << 20,
    compression="zlib",
    tensor_compression={"encoder.weight": "raw"},
    encode_workers=2,
)
```

For a `torch.save` state dictionary, use the weights-only CLI loader.

```sh
torcharchive pack-shards model.pt model.tzm \
  --max-shard-bytes 67108864 --compression zlib \
  --tensor-compression encoder.weight raw --encode-workers 2
torcharchive verify-shards model.tzm
```

Keep input tensors stable until the save finishes. The writer checks ordinary
CPU tensor storage and version counters before publication. CPU encoding
defaults to one worker and adds each shard's tensors in the original selection
order. Pass `--key-file` or Python's `encryption_key` to encrypt the
manifest and all shard files. The
[direct shard example](../examples/save_sharded_state.py) compares member
digests with a write-then-split workflow and checks that cross-shard tied
weights restore correctly.

## Inspect a shard manifest

Use `list-shards` to read the manifest without opening shard payloads. It
prints one entry per tensor with its declared dtype, shape, byte count, and
shard file. `--json` emits the full entries, while `--summary` reports decoded
tensor bytes by dtype, total shard file bytes, and the largest tensors.

```sh
torcharchive list-shards model.tzm --summary
torcharchive list-shards model.tzm --json
```

The summary's `shard_file_bytes` is the exact manifest size of each shard
archive. Codec-specific stored bytes and compression ratios require opening
the member shard indexes (for example with `ArchiveReader`). The same command
accepts `--http`, `--s3`, `--manifest-sha256`, and `--key-file` for remote or
encrypted manifests.

Use `diff-shards` to compare two manifests without reading tensor payloads.
The report lists added, removed, and changed tensor records, separates
content-identical tensors moved to another shard in `moved`, and includes the
manifest summaries, `metadata_changed`, and an `identical` flag. The CLI
accepts `--key-file` for encrypted manifests; the Python API is
`compare_sharded_archives`.

```sh
torcharchive diff-shards baseline.tzm candidate.tzm
```

## Import NumPy files directly into shards

Use a JSON source manifest to name local NumPy files. Paths are relative to
the source manifest's directory. Each file provides its own dtype and shape.
The importer supports C-order files and converts Fortran-order files to
canonical little-endian C-order values in buffered blocks.

```json
{
  "tensors": [
    {"name": "encoder.weight", "file": "arrays/encoder.npy", "compression": "raw"},
    {"name": "optimizer.accumulator", "file": "arrays/accumulator.npy"}
  ]
}
```

```sh
torcharchive import-numpy-shards sources.json model.tzm \
  --max-shard-bytes 67108864 --compression zlib
torcharchive verify-shards model.tzm
```

An optional `sha256` in a tensor record checks its logical little-endian
payload, independent of the NumPy header or source byte order. Use
`opaque_dtype` when a file stores native bits in NumPy void items. A
top-level `state_metadata` preserves per-module restore metadata.
The importer checks the source file revisions and verifies the staged
members before publishing the manifest. Use `--key-file` for encrypted
shards and manifest.

The Python entry point is `import_numpy_shards`, which takes an ordered
mapping from tensor names to file paths. The
[NumPy shard example](../examples/shard_numpy_files.py) compares the exact
values from big-endian Fortran-order weights and a C-order accumulator,
then checks cleanup after a wrong tensor digest.

## Split a checkpoint into independently readable shards

`split_archive` streams tensors into native indexed shards from a local archive
path or an open `ArchiveReader`, `ShardedArchiveReader` (including remote
shards), or `DeltaArchiveReader`. Each shard fits its uncompressed payload budget, and tensor order
determines placement. A tensor must fit in one shard. The total file size also
includes the archive index, framing, and any compression overhead.

```python
from torcharchive.shards import ShardedArchiveReader, split_archive

split_archive("model.tza", "model.tzm", max_shard_bytes=64 << 20, compression="zlib")
with ShardedArchiveReader("model.tzm") as checkpoint:
    checkpoint.verify(["weight"])
    state = checkpoint.load_state_dict(["weight", "bias"])
```

```sh
torcharchive split-archive model.tza model.tzm --max-shard-bytes 67108864 --compression zlib
torcharchive verify-shards model.tzm weight bias
```

Both commands accept selected tensor names as positional arguments. Use
`--compression preserve` with `split-archive` or `merge-shards` to retain each
selected tensor's raw or zlib bytes. The shard budget continues to count
uncompressed tensor bytes. The reader verifies logical digests on both
the incoming payload and the staged output.

`split-archive --expected-index-sha256` pins a native source before any
shard is staged. Adjacent ranges within each output shard can share a
bounded request when the source is remote.
`split-archive --key-file` opens an encrypted source and
`--output-key-file` sets a new destination key. Use `--plaintext-output` to
explicitly decrypt the output, and `verify-shards --key-file` to check an
encrypted checkpoint.

Reshard a selected remote checkpoint using a pinned manifest digest. Range
mode checks the selected tensor digests and transfers their encoded ranges
and the shard indexes. It skips untouched shards.

```sh
torcharchive split-archive s3://bucket/model.tzm encoder.tzm encoder.weight \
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

### Publish shards from a native pipe

Create a [trusted index snapshot](archive-operations.md#repack-a-native-checkpoint-from-a-pipe)
first. The byte budget is uncompressed payload bytes. Names in a
`split-stream` selection are written in their original source order.

```sh
INDEX_SHA256="$(torcharchive export-archive-index model.tza model.index)"
cat model.tza | torcharchive split-stream model.index model.tzm weight bias \
  --expected-index-sha256 "$INDEX_SHA256" --max-shard-bytes 67108864 \
  --compression preserve
```

The reader consumes one source frame and stages shard files directly. It
verifies every selected digest, the original index and footer, and the staged
shards before publishing the manifest. A malformed source or cancellation
removes the unpublished generation. Keep the manifest and generation
directory together.

For an encrypted frame, use an
[encrypted index snapshot](archive-operations.md#verify-and-rekey-an-encrypted-checkpoint-from-a-pipe)
and pass `--key-file`. Shards retain the source key by default. Pass
`--output-key-file` to rotate the key or `--plaintext-output` to authorize
plaintext. For Python, use `split_archive_stream` with the archive stream and
snapshot path. The
[pipe-to-shard example](../examples/shard_from_pipe.py) checks the same
member digests as file-based sharding and restores a model whose tied
weights are in separate shards.

### Load module weights directly from shards

```python
with ShardedArchiveReader("model.tzm") as checkpoint:
    checkpoint.load_into_module(model, prefixes="encoder", device="cpu")
```

The sharded reader uses the same selection, dtype, placement, and rollback
rules as [loading module weights from one archive](model-state.md#select-and-load-module-weights).
It verifies each required shard's file digest once and waits for all checks
before updating the model. Tied keys can require additional shards even when
only one key was selected. Encrypted checkpoints protect the temporary files
used to prepare and roll back in-place updates.

Pass `prefetch_workers=3` to `ShardedArchiveReader` to check several local shard
files concurrently during model loading. The reader still parses one shard
index at a time and streams tensor ranges into the existing transactional
loader. The default uses one worker. Measure the effect on your filesystem,
since hashing in parallel uses more CPU and may slow down already-cached reads.

### Map selected local shard tensors

Use `ShardedArchiveReader.map_numpy_many` with raw, unencrypted local shards.
The reader verifies each selected shard before mapping it and checks the
selected tensor digests. Arrays within a shard share one mapping. Unselected
shard files stay unopened. The returned arrays retain their read-only
mappings after the reader closes.

```python
from torcharchive import ShardedArchiveReader

with ShardedArchiveReader("model.tzm") as checkpoint:
    parameters = checkpoint.map_numpy_many(
        ["weight", "bias"], max_shard_mapping_bytes=8 << 20
    )
```

Use `max_total_mapping_bytes` to cap the combined spans from their aligned
starts in one mapping call. Keep mapped shard files stable throughout the
lifetime of their views.

### Hydrate a CPU model from mapped local shards

Call `ShardedArchiveReader.hydrate_mapped_module` to fill a meta model from
raw, unencrypted local shards on a little-endian CPU. The checkpoint verifies
each admitted shard and selected tensor before publishing model slots. Tied
parameters remain tied across shard files. Each admitted shard has its own
copy-on-write mapping. Use `max_shard_mapping_bytes` for its individual span
and `max_total_mapping_bytes` for the sum of all spans for one model. Set
`expected_manifest_sha256` to check a trusted manifest digest.

```python
import torch
from torcharchive import ShardedArchiveReader

sharded_model = torch.nn.Linear(4, 2, device="meta")
with ShardedArchiveReader("model.tzm") as checkpoint:
    checkpoint.hydrate_mapped_module(sharded_model, max_shard_mapping_bytes=8 << 20)
```

Use `map_state_dict(names)` on the sharded reader to work with individual
CPU tensors. Keep shard files stable through the lifetime of your mappings.

### Open a sharded checkpoint over HTTP or S3

```python
from torcharchive import RemoteShardedArchiveReader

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
torcharchive verify-shards https://storage.example/model.tzm encoder.weight --http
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
torcharchive verify-shards https://storage.example/model.tzm encoder.weight \
  --http --range-only --manifest-sha256 "$MANIFEST_SHA256"
torcharchive merge-shards https://storage.example/model.tzm encoder.tza encoder.weight \
  --http --range-only --manifest-sha256 "$MANIFEST_SHA256"
```

Use `max_range_retries` on `RemoteShardedArchiveReader` or `--max-range-retries`
with `verify-shards`, `merge-shards`, or `split-archive` for an interrupted
remote request. A retry uses the same pinned manifest or shard revision. A
whole-shard download retains the earlier downloaded ranges and verifies the
complete shard before exposing any values.

Distribute the manifest SHA-256 separately from the download URL. For versioned
S3 publications, use the exact manifest version and its SHA-256 from the
publication receipt. `merge_sharded_archive` accepts an open remote shard reader
and publishes the local archive only after its selected tensors verify.

### Assemble shards into one archive

```sh
torcharchive merge-shards model.tzm selected.tza weight bias --compression zlib
torcharchive verify selected.tza
```

`merge_sharded_archive` and `merge-shards` stream selected tensors in the
requested order. Omit the names to assemble the entire checkpoint in manifest
order. The output retains module metadata. The staged archive is verified before
it replaces the destination, so a failed merge preserves an existing output.

Use `--key-file` for protected inputs. The source key is reused by default.
Use `--output-key-file` to set a new key or `--plaintext-output` to explicitly
remove encryption from the new archive.
