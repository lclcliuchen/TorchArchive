# Work with Safetensors checkpoints

Convert local files and Hugging Face shard indexes, fetch selected remote
weights, or publish and restore exact S3 versions through a receipt.

## Convert local Safetensors files

```sh
torcharchive import-safetensors model.safetensors model.tza --compression zlib
torcharchive export-safetensors model.tza selected.safetensors layer.weight layer.bias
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
torcharchive import-safetensors-index model.safetensors.index.json model.tza --compression zlib
torcharchive export-safetensors-index model.tza model.safetensors.index.json \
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

The exporter accepts an open `ArchiveReader` for a native archive or an
open native shard reader. It streams selected tensors directly into
Safetensors files and verifies the completed generation before publishing its
index. Consecutive tensors from one source shard share the same open reader,
even when they go to different output files.

```python
from torcharchive import ShardedArchiveReader, export_safetensors_index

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
torcharchive export-safetensors-index model.tzm encoder.safetensors.index.json \
  encoder.weight encoder.bias --sharded-source --max-shard-bytes 67108864
torcharchive export-safetensors-index https://storage.example/model.tzm encoder.safetensors.index.json \
  encoder.weight encoder.bias --sharded-source --http --range-only \
  --manifest-sha256 "$TRUSTED_MANIFEST_SHA256" --max-shard-bytes 67108864
```

Use `--s3` for an S3 manifest. An encrypted native source requires its key
and the same explicit plaintext-output option as a single native archive.

For a single remote native archive, use `--http` or `--s3` with
`--expected-index-sha256` to check the exact native index. Only selected
payload ranges are fetched. The exporter keeps the existing index in place if
a selected member fails verification.

```sh
torcharchive export-safetensors-index https://storage.example/model.tza encoder.safetensors.index.json \
  encoder.weight encoder.bias --http --expected-index-sha256 "$TRUSTED_INDEX_SHA256" \
  --max-shard-bytes 67108864
```

Both Safetensors exporters accept a native archive on standard input. The
default reader spools one bounded native frame. Use `--stream-bytes` for an
exact frame or `--max-stream-bytes` for input ending at EOF. A
[trusted index snapshot](#convert-a-pinned-native-pipe-without-staging)
lets the single-file exporter stream directly from native input.

#### Map verified local Safetensors for CPU inference

Use `map_safetensors_state_dict` for one file or
`map_safetensors_index_state_dict` for a local Hugging Face checkpoint. A
copy-on-write file mapping backs the CPU tensors. Changes to the tensor use
private pages while the file retains the original weights. Keep the
underlying files stable while views are in use.

Supply a trusted SHA-256 of each selected tensor's logical wire bytes.
For a single file, also supply the digest of the 8-byte header length and
JSON header together. For a sharded checkpoint, supply the exact index
digest and the wire-header digests of each selected shard by relative
filename. Shards outside the selection stay unopened, so they may be absent
from the cache. Set `max_shard_mapping_bytes` for each mapped span and
`max_total_mapping_bytes` for their sum in one call, including each span's
leading alignment. Receipt-backed mappings use the same limits.

```python
from torcharchive import map_safetensors_index_state_dict

weights = map_safetensors_index_state_dict(
    "model.safetensors.index.json",
    names=["encoder.weight", "encoder.bias"],
    expected_index_sha256=trusted_index_digest,
    shard_header_sha256=trusted_header_by_file,
    tensor_sha256=trusted_digest_by_name,
    max_shard_mapping_bytes=64 << 20, max_total_mapping_bytes=256 << 20,
)
```

The [local Safetensors mapping example](../examples/mapped_safetensors_checkpoint.py)
maps official Safetensors files and checks inference and private writes.

Generate the digest inputs from a trusted checkpoint with
`fingerprint_safetensors` or `fingerprint_safetensors_index`. The returned
dictionary is accepted by the corresponding mapping function. Index
fingerprinting checks all headers needed by the selection and hashes only the
selected payloads. Keep the resulting report with the independently trusted
checkpoint revision.

```sh
torcharchive fingerprint-safetensors model.safetensors.index.json --sharded \
  encoder.weight encoder.bias > selected.fingerprint.json
torcharchive import-safetensors-index model.safetensors.index.json encoder.tza \
  encoder.weight encoder.bias --fingerprint-file selected.fingerprint.json
```

Use `--fingerprint-file` with `import-safetensors` for a single file or
stream. For `import-safetensors-index`, the report can also anchor an HTTP or
S3 source. The importer checks the selected file headers and tensor digests
before it publishes the native archive. Fingerprint reports describe the bytes
you provide. Create them from a checkpoint whose source you already trust.

#### Import a partially downloaded local checkpoint

Pass `selected_shards_only=True` to `import_safetensors_index` or
`--selected-shards-only` to its CLI to open only the local shards containing
the selected tensors. The reader checks the selected shard headers against
the index and verifies any supplied tensor digests. It checks the full
checkpoint byte count once all shards are opened. Use this option when only
part of a Hugging Face checkpoint is present in the local cache.

```sh
torcharchive import-safetensors-index model.safetensors.index.json encoder.tza \
  encoder.weight --selected-shards-only --tensor-sha256 encoder.weight "$WEIGHT_SHA256"
```

#### Import a Safetensors file from a pipe

The Safetensors header precedes its payload, so `import_safetensors_stream`
can convert selected tensors during one forward pass. The output follows
the physical tensor order and is published only after the complete source
frame is checked. Give `length` for one exact frame or `max_archive_bytes`
for an input ending at EOF. Supply trusted header and selected tensor hashes
when available. A stream with `readinto` lets the importer reuse its
bounded payload buffer across tensors. The
[pipe example](../examples/streamed_safetensors_input.py)
checks a file written by the official Safetensors library.

```sh
cat model.safetensors | torcharchive import-safetensors - model.tza encoder.weight \
  --max-stream-bytes 67108864 --header-sha256 "$HEADER_SHA256" \
  --tensor-sha256 encoder.weight "$WEIGHT_SHA256"
```

`import-safetensors` accepts `--header-sha256` for both local and standard
input. Repeat `--tensor-sha256 NAME SHA256` for each selected tensor with
either `import-safetensors` or `import-safetensors-index`.

#### Export Safetensors to a writable stream

Use `export_safetensors_stream` with a native archive path or an open
`ArchiveReader` and a blocking binary output. HTTP and S3 readers fetch
ranges from the pinned source revision. The exporter verifies the selected
payloads before writing the Safetensors header, then reads them again to
transfer them. Adjacent ranges share requests when they fit the read bound.
The call returns the number of bytes written and keeps a borrowed reader
and output stream open. Standard output uses the same path when the
destination is `-`. Use file export to stage and verify the output in a
single source pass before replacing the destination.

```sh
torcharchive export-safetensors model.tza - encoder.weight \
  | torcharchive import-safetensors - encoder.tza encoder.weight --max-stream-bytes 67108864
```

```sh
torcharchive pack model.pt - | torcharchive export-safetensors - encoder.safetensors \
  encoder.weight --max-stream-bytes 67108864
```

Use `--max-range-retries` to retry interrupted HTTP or S3 reads against the
same pinned representation. A payload digest mismatch or source revision
change fails the export.

A consumer that checks the complete binary frame can opt into one-pass
streaming with `preverify=False` or `--single-pass`. The exporter checks
empty tensors before it emits the header and holds the last block of each
data-bearing tensor until its digest verifies. A failed digest leaves an
incomplete Safetensors frame. Use the default preflight to withhold all
output when the source fails its initial verification.

```sh
torcharchive export-safetensors model.tza - encoder.weight --single-pass \
  | torcharchive import-safetensors - encoder.tza encoder.weight --max-stream-bytes 67108864
```

Supply `expected_index_sha256` or `--expected-index-sha256` to select a
trusted native archive revision. An encrypted native input requires explicit
permission to emit plaintext through `plaintext_output=True` or
`--plaintext-output`.

#### Convert a pinned native pipe without staging

Create an index snapshot from a trusted plaintext native archive. Retain its
SHA-256 separately from the incoming data, then verify one native frame
directly from the pipe.

```sh
INDEX_SHA256="$(torcharchive export-archive-index model.tza model.index)"
cat model.tza | torcharchive export-safetensors - encoder.safetensors encoder.weight \
  --index-file model.index --expected-index-sha256 "$INDEX_SHA256"
```

The reader consumes the physical frame in order, checks selected payloads,
and compares the live trailer against the snapshot. Use `--stream-sha256`
if an independent digest for all native bytes is available. The file
destination is replaced after verification succeeds. With `-` as output,
the exporter emits Safetensors as it reads and withholds the final data block
until the source trailer verifies. Consumers can check the producer's success
and parse the complete frame before using its values. For a selection whose
tensors all have zero bytes, the header is held until verification succeeds.

For an encrypted source, use an
[encrypted snapshot](archive-operations.md#verify-and-rekey-an-encrypted-checkpoint-from-a-pipe)
and explicitly allow plaintext output.

```sh
SNAPSHOT_SHA256="$(torcharchive export-archive-index model.tze model.index.tze --key-file model.key)"
cat model.tze | torcharchive export-safetensors - encoder.safetensors encoder.weight \
  --index-file model.index.tze --expected-index-sha256 "$SNAPSHOT_SHA256" \
  --key-file model.key --plaintext-output
```

Pass `source_encryption_key` and `plaintext_output=True` for the same
behavior in Python. The encrypted footer must authenticate before the
complete Safetensors frame is emitted.

The Python function is `export_safetensors_from_archive_stream`. The
[pipe export example](../examples/streamed_safetensors_export.py) compares the
wire bytes with file export, loads through the official Safetensors library,
and checks that a bad native footer preserves the published file.

#### Read selected remote Safetensors shards

```sh
torcharchive import-safetensors-index https://host.example/model.safetensors.index.json \
  selected.tza encoder.weight encoder.bias --http --index-sha256 "$TRUSTED_INDEX_SHA256"
```

Use `--s3` for an `s3://` index. The reader opens only shards that own the
requested tensors. It validates each chosen shard's complete header against
the weight map, then reads only the requested payload ranges. HTTP members
are fetched from the same origin and index directory with the index query
omitted. S3 members remain in the index bucket and key prefix. A version ID
on the index applies to the index alone. Each selected shard gets its own
pinned ETag and, when available, S3 version ID.

Set `max_range_retries=1` on the remote reader or `--max-range-retries 1` on
`import-safetensors-index` for one additional attempt at an interrupted
request. Each attempt uses the admitted revision. A different revision or a
failed tensor digest is terminal.

```python
from torcharchive import RemoteSafetensorsIndexReader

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

#### Map a cached S3 publication offline

Load a publication receipt with its trusted SHA-256 and use
`receipt.map_local_state_dict` with the matching local index file. Keep cached
members in their original relative paths. The receipt supplies the index,
header, and tensor digests. The reader accesses local files and can map a
selection even when other shards have not been downloaded.

```python
from torcharchive import load_s3_safetensors_receipt

receipt = load_s3_safetensors_receipt(
    "checkpoint.receipt.json", expected_sha256=trusted_receipt_digest
)
weights = receipt.map_local_state_dict(
    "cache/model.safetensors.index.json", names=["encoder.weight"]
)
```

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
torcharchive publish-s3-safetensors model.tza \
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
from torcharchive import load_s3_safetensors_receipt, publish_s3_safetensors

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
torcharchive inspect-s3-safetensors-receipt model.receipt.json \
  --receipt-sha256 "$TRUSTED_RECEIPT_SHA256"
torcharchive restore-s3-safetensors model.receipt.json encoder.tza \
  encoder.weight encoder.bias --receipt-sha256 "$TRUSTED_RECEIPT_SHA256" \
  --max-range-retries 1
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
Pass `max_range_retries` to `saved.open_reader()` or to
`restore_s3_safetensors` for the same per-request budget as the CLI.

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
torcharchive build-safetensors-row-catalog model.receipt.json model.rows \
  embedding.weight --block-bytes 65536 --receipt-sha256 "$TRUSTED_RECEIPT_SHA256"
torcharchive read-safetensors-rows model.receipt.json model.rows embedding.tza \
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

For sparse lookups, use `SafetensorsRowReader.gather_rows(name, indices)`.
This keeps requested row order, including duplicates, and fetches each
required digest block once from the version pinned by the receipt or reader.
Adjacent covered blocks share HTTP or S3 requests of up to 1 MiB.
It returns the selected rows as a contiguous CPU tensor, subject to the
reader's materialization and selection byte limits.

#### Build a catalog for an HTTP checkpoint and save a NumPy slice

Fingerprint a trusted local copy of the Safetensors checkpoint, then use
the resulting index, header, and tensor digests to build a catalog from its
HTTP mirror. Keep the printed catalog SHA-256.

```sh
torcharchive fingerprint-safetensors model.safetensors.index.json embedding.weight \
  --sharded > model-fingerprints.json
ROW_SHA256="$(torcharchive build-safetensors-row-catalog "$INDEX_URL" model.rows embedding.weight \
  --http --fingerprint-file model-fingerprints.json --block-bytes 4096)"
torcharchive read-safetensors-rows "$INDEX_URL" model.rows selected.npy embedding.weight 128 256 \
  --http --catalog-sha256 "$ROW_SHA256" --numpy
```

If the checkpoint is already cached, create the same catalog directly from
its trusted local shards. Include `--fingerprint-file` to check existing
trusted index, header, and tensor digests while building the catalog.

```sh
ROW_SHA256="$(torcharchive build-safetensors-row-catalog model.safetensors.index.json model.rows embedding.weight \
  --local --block-bytes 4096)"
```

NumPy output streams selected rows into a standard little-endian `.npy`
file. The command publishes it after every required block verifies.
Use `numpy.load("selected.npy", mmap_mode="r", allow_pickle=False)` for a
read-only mapping. With `--allow-opaque`, dtype formats without a
compatible NumPy type retain their exact raw bits.

#### Read into a reusable NumPy row buffer

For a float32 embedding, allocate the destination once and reuse it for
contiguous ranges or arbitrary IDs. A gather preserves order and duplicate
rows. Both operations check the destination shape and dtype before fetching
payload bytes and verify every fetched digest block.

```python
import numpy as np
from torcharchive import RemoteSafetensorsIndexReader, SafetensorsRowReader

def read_embeddings(index_url, catalog_sha256):
    name = "embedding.weight"
    with RemoteSafetensorsIndexReader(index_url, http=True) as checkpoint:
        rows = SafetensorsRowReader(
            checkpoint, "model.rows", expected_sha256=catalog_sha256
        )
        width = checkpoint.info(name).shape[1:]
        buffer = np.empty((4, *width), dtype=np.float32)
        rows.read_numpy_rows_into(name, 120, 124, buffer)
        rows.gather_numpy_rows_into(name, [4, 7, 7, 8], buffer)
    return buffer
```

The caller owns the writable C-contiguous destination. Discard or refill its
contents when a payload read fails. Adjacent verified digest blocks share
HTTP or S3 requests of up to 1 MiB for both contiguous and sparse reads.

#### Save sparse row IDs in request order

Use the same trusted catalog for an arbitrary row list. The command stages
the NumPy file, verifies each required block once, and keeps duplicate
indices in the result. It supports a local index, an HTTP index, and a
version-pinned S3 receipt.

```sh
torcharchive gather-safetensors-rows model.safetensors.index.json model.rows selected.npy \
  embedding.weight 128 5 128 --local --catalog-sha256 "$ROW_SHA256"
```

In Python, `export_safetensors_numpy_rows` writes a local selection into a
NumPy file. Use `SafetensorsRowReader.export_numpy_rows` for an HTTP
checkpoint or receipt. To fill an existing local NumPy buffer instead,
call `gather_safetensors_numpy_rows_into` with the index, catalog, tensor
name, row IDs, and destination.

#### Map checked local Safetensors rows

A catalog built from a cached checkpoint or a byte-identical mirror can
also authenticate a read-only NumPy mapping of consecutive local rows.

```python
from torcharchive import map_safetensors_numpy_rows

def map_embeddings(catalog_sha256):
    return map_safetensors_numpy_rows(
        "model.safetensors.index.json", "model.rows", "embedding.weight",
        128, 256, expected_sha256=catalog_sha256, max_mapping_bytes=1 << 20,
    )
```

The reader checks the trusted index, the member header, and every digest
block that intersects the slice. The budget includes the operating system's
leading alignment. Keep the local checkpoint files immutable throughout the
view's lifetime.

Use `map_safetensors_tensor_rows` with the same index, catalog, and bounds
for a PyTorch CPU tensor on a little-endian machine. The tensor uses a
private copy-on-write mapping, so changes to its values stay in the
process. The [row-view example](../examples/local_safetensors_row_views.py)
runs embedding lookup with the mapped rows and checks that private writes
leave the source and its read-only NumPy view intact.
