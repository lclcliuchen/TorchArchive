# Resume, repack, and compose archives

Use these workflows to resume an interrupted transfer, reuse unchanged
archive blocks, or assemble a new checkpoint from verified inputs.

## Resume an archive copy

Build a replica manifest from a trusted local `.tza` or `.tze` file. Distribute
the printed manifest SHA-256 through a trusted channel. The manifest contains a
digest for each physical block and for the complete archive.

```sh
torcharchive build-replica-manifest model.tza model.replica
torcharchive replicate-archive https://mirror.example/model.tza model-copy.tza \
  model.replica --http --manifest-sha256 "$REPLICA_MANIFEST_SHA256"
```

The source can be a local file, HTTP(S) endpoint, or S3 object. Replica
publication requires POSIX file locking. Each destination has one adjacent
private `.torcharchive-replica-*.part` file. Run the same command after an
interruption to revalidate retained blocks and fetch missing or damaged ones.
Valid blocks after a damaged block are reused as well. Adjacent missing
HTTP or S3 blocks share a range of up to 1 MiB. Each block must match its
catalog digest before it is written, so an error on a later block keeps
earlier verified progress. The command reports reused bytes and source bytes
that were successfully read and retained in the replica.
Use `--max-retries` to retry an interrupted HTTP or S3 request within the
same copy command. Retries of an opened source keep its recorded object
identity. The retry budget applies to each request. Digest mismatches and
generation changes end the operation, and completed staged blocks remain
available on the next run.

The staging file becomes the destination once a complete readback matches
the trusted SHA-256. Earlier failures keep the previous destination in place.

When updating a published replica, pass `--reuse-destination` to copy blocks
from the existing destination if their bytes match the new catalog. The
remaining blocks come from the source. TorchArchive verifies the staged archive
and checks that the original destination has stayed unchanged before replacing
it.

Before resuming a transfer, inspect the saved progress with
`plan-archive-replica`. It verifies the local blocks and reports what remains
without opening a network connection or creating staging files. The payload
request count reflects the HTTP or S3 batching limit. Pass the same
`--reuse-destination` setting when planning and resuming.

```sh
torcharchive plan-archive-replica model-copy.tza model.replica \
  --manifest-sha256 "$REPLICA_MANIFEST_SHA256" --reuse-destination
```

Keep the previous destination catalog when tensor reordering can shift
unchanged payloads to different offsets. Give its trusted digest and path to
the planner and copier. Each reused byte range is still checked against the
new catalog before writing. Changed, unaligned, or incomplete ranges are
fetched from the source as needed.

```sh
torcharchive plan-archive-replica model-copy.tza new.replica \
  --manifest-sha256 "$NEW_MANIFEST_SHA256" \
  --destination-manifest prior.replica --destination-manifest-sha256 "$PRIOR_MANIFEST_SHA256"
torcharchive replicate-archive https://mirror.example/model.tza model-copy.tza new.replica \
  --http --manifest-sha256 "$NEW_MANIFEST_SHA256" \
  --destination-manifest prior.replica --destination-manifest-sha256 "$PRIOR_MANIFEST_SHA256"
```

The catalog uses 1 MiB blocks by default. `--chunk-bytes` accepts 4096 through
1048576 bytes. `.tze` replicas preserve the exact authenticated ciphertext and
can be copied without the encryption key. Use the key with `ArchiveReader`
to load or verify the replicated tensor payloads.

### Replicate into a versioned S3 bucket

```sh
torcharchive replicate-archive-to-s3 https://mirror.example/model.tze \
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
from torcharchive import repack_archive

repack_archive("model.tza", "weights.tza", names=["weight"], compression="zlib")
```

Omit `names` to copy every tensor in index order. An explicit selection determines
the output order and verifies only selected payloads. The destination must be
separate from the source.

For a remote repack, supply a digest obtained from a trusted local copy.
The reader checks the source index and streams selected payloads through
bounded ranges into the destination archive.

```sh
torcharchive repack https://storage.example/model.tza selected.tza weight bias \
  --http --expected-index-sha256 "$INDEX_SHA256" --compression zlib
```

### Preserve per-tensor compression

Use `compression="preserve"` or `--compression preserve` to copy a tensor's
existing raw or zlib bytes. This keeps raw weights eligible for file mapping
and avoids a new compression pass for compressed state. The copier still
decodes compressed tensors in bounded blocks to verify their logical
digests. The destination gets a new index and file framing.

```python
import torch

from torcharchive import ArchiveReader, ArchiveWriter, repack_archive

with ArchiveWriter("mixed.tza", compression="zlib") as writer:
    writer.add("weight", torch.arange(64, dtype=torch.float32), compression="raw")
    writer.add("optimizer.accumulator", torch.zeros(4096))

repack_archive("mixed.tza", "weights.tza", compression="preserve")
with ArchiveReader("weights.tza") as checkpoint:
    mapped_weight = checkpoint.map_numpy("weight")
    checkpoint.verify()
```

Pass the same option to `repack-stream`. `ArchiveWriter.add_numpy` and
`add_bytes` also accept a codec override for one tensor. The
[mixed-checkpoint example](../examples/mixed_codec_checkpoint.py) checks
both file and stream output against re-encoding with the same codec per
tensor, and records storage bytes against an all-raw copy.

### Repack a native checkpoint from a pipe

Create a snapshot of the exact index and footer from a trusted plaintext
archive. Keep the printed index SHA-256 with the checkpoint revision.

```sh
INDEX_SHA256="$(torcharchive export-archive-index model.tza model.index)"
cat model.tza | torcharchive repack-stream model.index selected.tza weight bias \
  --expected-index-sha256 "$INDEX_SHA256"
```

The index gives the size and layout of one complete frame. The reader
consumes the frame in bounded blocks, verifies every selected tensor's
digest, and compares the incoming trailer with the snapshot before
completing the new archive. It preserves module metadata and emits selected
tensors in their original wire order. Unselected bytes pass through the input
and need no scratch file. Use `--stream-sha256` to check all physical bytes,
`--stream-bytes` to require the exact frame length, and `--max-stream-bytes`
to set an upper bound.

Use the same index snapshot to verify a pipe without writing an archive.

```sh
cat model.tza | torcharchive verify - weight bias --index-file model.index \
  --expected-index-sha256 "$INDEX_SHA256"
```

`export-archive-index` accepts `--http` or `--s3` and reads the pinned
index directly from an archive endpoint. Python callers can pass an open
`ArchiveReader` to `export_archive_index` and a binary stream to
`repack_archive_stream` or `verify_archive_stream`. Use `-` as the repack
destination to write binary output to another pipe. A downstream consumer
can check an independently
trusted output digest or wait for a successful producer status before
accepting the frame. With a file destination, failed verification preserves
the previous archive.

The [forward selection example](../examples/streamed_checkpoint_selection.py)
writes a selected frame and checks that the next application record is
still readable on the original pipe.

### Verify and rekey an encrypted checkpoint from a pipe

Export a snapshot with the archive's key. TorchArchive encrypts the snapshot
with that key and binds it to the source archive's authenticated framing.
Keep the printed digest of the exact snapshot bytes. Re-exporting the same
snapshot generates fresh encryption framing and a fresh digest.

```sh
SNAPSHOT_SHA256="$(torcharchive export-archive-index model.tze model.index.tze --key-file model.key)"
cat model.tze | torcharchive verify - weight --index-file model.index.tze \
  --expected-index-sha256 "$SNAPSHOT_SHA256" --key-file model.key
cat model.tze | torcharchive repack-stream model.index.tze selected.tze weight \
  --expected-index-sha256 "$SNAPSHOT_SHA256" --key-file model.key \
  --output-key-file selected.key --compression preserve
```

The reader hashes and opens the snapshot, checks that the source framing
matches its pin, then authenticates the full encrypted frame block by block.
It also verifies the selected logical tensors and the final encrypted footer.
The optional exact length and archive SHA-256 apply to the ciphertext.
The input requires no scratch file and remains positioned at the next record.
Repacking preserves encryption with the source key by default. A new output
key rotates it. Use `--plaintext-output` for an authorized plaintext archive.

In Python, pass `source_encryption_key` to `export_archive_index`,
`verify_archive_stream`, or `repack_archive_stream`. Set
`repack_archive_stream(..., encryption_key=...)` to rotate the output key.
Run the [encrypted pipe example](../examples/encrypted_pipe_exchange.py)
to check key rotation, verified Safetensors export, and rollback on a damaged
footer.

### Compose a checkpoint and rename tensor keys

Use `compose_archive` to copy selected tensors from open native archives or
shard readers. Each selection names an input and an output key. The selection
order determines the output index order. Specify `state_metadata` for the
target model when it needs module version metadata.

```python
from torcharchive import ArchiveReader, ShardedArchiveReader, TensorSelection, compose_archive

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
Source paths are relative to the plan directory. Use `index_sha256` on a
native archive source to pin its serialized index, or `manifest_sha256` on a
sharded source to pin its manifest. All configured source pins are checked
before composition reads tensor payloads or publishes an output.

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
torcharchive compose-archive compose.json model.tza --compression zlib
```

An encrypted source uses `--source-key SOURCE KEY_FILE`, where `SOURCE` is
its label in the plan. Use `--output-key-file` to encrypt the result or
`--plaintext-output` to explicitly authorize a plaintext result.

Python compositions also accept a pinned `RemoteSafetensorsIndexReader`.
An S3 publication receipt supplies the trusted index, shard header, and
tensor digests. A manually configured reader needs the same pins. A selection
can supply its own payload SHA-256 when the reader lacks that tensor digest.

```python
from torcharchive import TensorSelection, compose_archive, load_s3_safetensors_receipt

receipt = load_s3_safetensors_receipt("published.receipt.json", expected_sha256=trusted_receipt_sha256)
with receipt.open_reader() as published:
    compose_archive(
        "encoder.tza", {"published": published},
        [TensorSelection("published", "model.encoder.weight", "encoder.weight")],
    )
```
