# Read and publish archives on remote storage

Choose HTTP or S3 when readers need indexed range access. Use Redis for
generation-based caching, and use a digest catalog to authenticate partial
tensor rows when the application cannot read the complete payload.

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
from torcharchive import ArchiveReader

with ArchiveReader("https://storage.example/model.tza", http=True, timeout=10) as archive:
    weight = archive["weight"]
```

```sh
torcharchive list https://storage.example/model.tza --http
torcharchive verify https://storage.example/model.tza weight --http --timeout 10
torcharchive repack https://storage.example/model.tza weights.tza weight --http
```

`list`, `verify`, `unpack`, and `repack` accept `--http`. The timeout
applies to individual socket operations and defaults to 30 seconds. Writes
remain local.

### Verify a tensor row selection

Build a page index from a trusted local checkpoint and keep the SHA-256 value
printed by the command. Use that value when opening the same archive locally
or over HTTP/S3.

```sh
torcharchive build-row-index model.tza model.rows encoder.weight --page-bytes 65536
torcharchive read-rows https://storage.example/model.tza model.rows encoder.weight \
  127 130 selected.tza --http --index-sha256 "$EXPECTED_ROW_INDEX_SHA256"
```

The reader uses the half-open first-axis range `[127, 130)` and checks the
index digest, its binding to the exact archive layout, and every page needed
for the selected rows. It allocates the selected tensor, and `read-rows` saves
it under the original name. The page reader supports raw entries with a row
axis in plaintext and AES-GCM archives. The
[HTTP page-size benchmark](../examples/benchmark_row_page_sizes.py) measures
how the page size changes sidecar size, sparse and contiguous transfer bytes,
and request count on loopback.

```sh
torcharchive build-row-index model.tze model.rows encoder.weight \
  --page-bytes 65536 --key-file model.key
torcharchive read-rows https://storage.example/model.tze model.rows encoder.weight \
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

### Map contiguous local row ranges

Use `TensorRowReader.map_numpy_rows` to expose a read-only NumPy view of
contiguous rows in a raw, unencrypted local archive. The reader checks the
trusted digests of every index page intersecting the selection. It maps the
byte range containing those pages, beginning at the operating system's
aligned offset, and returns only the requested rows. Use `max_mapping_bytes`
to cap the span. The returned view stays valid after the reader closes while
the backing file stays unchanged.

```python
from torcharchive import ArchiveReader, TensorRowReader, build_row_index

index_sha256 = build_row_index("model.tza", "model.tzr", names=["embedding.weight"])
with ArchiveReader("model.tza") as archive:
    rows = TensorRowReader(archive, "model.tzr", expected_sha256=index_sha256)
    subset = rows.map_numpy_rows("embedding.weight", 127, 130, max_mapping_bytes=65536)
```

Distribute a trusted index digest separately for an existing checkpoint. The
[gathered embedding example](../examples/gather_embedding_rows.py) maps
local rows and also checks sparse reads over HTTP.

### Read sparse rows for embedding lookups

`TensorRowReader.gather_rows(name, indices)` accepts a sized collection of
integer indices, such as a list or a one-dimensional PyTorch integer tensor.
It returns the rows in request order, including repeated indices. Each
required page is read and authenticated once. For HTTP and S3 archives,
adjacent covered pages share requests of up to 1 MiB. Encrypted reads batch
adjacent ciphertext frames and authenticate each frame and selected page.
The existing tensor
materialization limit applies to the decoded result. The selection also uses
two compact integer index arrays to preserve output order.

```python
from torcharchive import ArchiveReader, TensorRowReader

with ArchiveReader("model.tza") as archive:
    rows = TensorRowReader(archive, "model.tzr", expected_sha256=index_sha256)
    embeddings = rows.gather_rows("embedding.weight", [2051, 9, 2051, 256])
```

Use the same trusted sidecar to write the selection to a standalone archive.

```sh
torcharchive gather-rows model.tza model.tzr embedding.weight chosen.tza 2051 9 2051 256 \
  --index-sha256 "$INDEX_SHA256"
```

The CLI keeps encrypted input encrypted using the supplied `--key-file`.
A bad selected page prevents the output archive from being published.

The runnable example measures ranged reads and checks recovery after page
corruption. [Gather remote embedding rows](../examples/gather_embedding_rows.py)

### Reuse a NumPy buffer for row reads

Use `read_numpy_rows_into` for contiguous rows and
`gather_numpy_rows_into` for an indexed selection. The destination is a
writable, C-contiguous array with the matching shape and dtype. Both
methods validate tensor pages as they fill the caller's existing buffer.
Adjacent pages share bounded HTTP or S3 requests. For encrypted archives,
adjacent ciphertext frames share requests and are authenticated before the
selected page digests are checked.

```python
import numpy as np
from torcharchive import ArchiveReader, TensorRowReader

with ArchiveReader("model.tza") as archive:
    rows = TensorRowReader(archive, "model.tzr", expected_sha256=index_sha256)
    name = "embedding.weight"
    take = [2051, 9, 2051, 256]
    info = archive.info(name)
    batch = np.empty((len(take), *info.shape[1:]), dtype=info.dtype)
    rows.gather_numpy_rows_into(name, take, batch)
    rows.read_numpy_rows_into(name, 30, 34, batch)
```

Repeated indices retain their request order. Both methods accept a
C-contiguous slice of a larger array or memory map. For types such as
bfloat16, use a fixed-width NumPy void dtype with `allow_opaque=True`.
If a read raises, discard or refill the buffer because some verified pages
may already have been copied.

### Prefetch ranges in parallel

Bulk loading, verification, and meta model hydration support opt-in range
prefetch for local, HTTP(S), S3, and Redis archives. Redis workers inherit the
reader's checked generation and have independent cursors. Pass `prefetch_workers` to
`ArchiveReader` or `load_state_dict`, or use `--prefetch-workers` with
`verify` and `unpack`. The default of one uses sequential reads.

```python
with ArchiveReader("https://storage.example/model.tza", http=True, prefetch_workers=3) as archive:
    state = archive.load_state_dict(["weight", "bias"])
```

```sh
torcharchive verify model.tza --prefetch-workers 3
```

The reader keeps requested order and at most one 1 MiB range per worker,
with a limit of eight workers. For encrypted remote archives, workers fetch
ciphertext ranges and the consuming reader authenticates frames with one
block cache. It verifies tensor digests after decoding. Worker connections
stay pinned to the original object ETag and, for S3, any known version ID.
Supplied S3 clients must be safe to use from multiple threads.
Local workers use POSIX positional reads on the original open file. Use atomic
replacement to publish a new local archive while other readers are active.

#### Stream one verified tensor at a time

Sequential streams over encrypted HTTP, S3, and Redis archives group adjacent
ciphertext frames into bounded requests. Each frame is authenticated and each
tensor digest is checked before the tensor is yielded. Iteration follows the
requested tensor order.

The same bounded ciphertext windows apply to full state dictionary reads,
archive verification, and model hydration with one decode worker.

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
worker limits as bulk loading. With one worker, unencrypted HTTP, S3, and Redis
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

Use `read_numpy_into` to reuse a writable C-contiguous array or memory map.
It requires the indexed shape and dtype, accepts either byte order for
numeric arrays, and fills existing storage even when the tensor exceeds
the reader's materialization limit. The call verifies the payload before
returning. On a read failure, discard or refill the output because writes
may have started. Keep the destination separate from the source archive and
reserve exclusive access to its storage while the read runs.

```python
import numpy as np
from torcharchive import ArchiveReader

with ArchiveReader("model.tza") as archive:
    info = archive.info("encoder.weight")
    target = np.lib.format.open_memmap(
        "scratch.npy", mode="w+", dtype=info.dtype, shape=info.shape
    )
    archive.read_numpy_into("encoder.weight", target)
    target.flush()
```

Pass a mapping of tensor names to existing arrays with `read_numpy_into_many`.
The batch checks each destination before reading payloads and combines adjacent
ranges when possible. Destination views must use disjoint storage. Discard or
refill every destination after a payload failure. Local and remote native shard
readers group a batch by shard and delta readers group it by source layer.
`RemoteSafetensorsIndexReader` pins the selected object revisions and checks
per-tensor digests when supplied. Native range-only shard readers can read the
selected tensors without downloading entire shards.

For a file that readers can open only after verification, use
`archive.export_numpy_array("encoder.weight", "weight.npy")`. It streams the
data into a staged file and atomically replaces the destination after the
selected SHA-256 check. `np.load("weight.npy", mmap_mode="r", allow_pickle=False)`
then opens the array. Encrypted inputs require `plaintext_output=True` to
write a decrypted file. The [mapped NumPy example](../examples/mapped_numpy_export.py)
shows when to refill a scratch map and when to publish an array atomically.

To import an array back into an archive, call `import_numpy_array` with the
file path, archive path and destination tensor name. It reads `.npy` format
1.0 and 2.0 with C-order layout and plain numeric dtypes. Use `opaque_dtype`
for void items whose original native dtype is known. `expected_sha256`
checks a trusted digest of the normalized little-endian payload.

```python
from torcharchive import import_numpy_array

import_numpy_array("weight.npy", "restored.tza", "encoder.weight")
```

## Read an archive directly from S3

Install `torcharchive[s3]` and configure credentials and a region for the AWS
SDK. Supply an S3 URI with a bucket and a percent-encoded object key. An
optional `versionId` selects a specific version. Python callers can use
`s3_client` to supply their own SDK client. The caller retains ownership of
that client.

When opening an S3 object without a `versionId` query, the reader pins the
version returned by HEAD and uses it for index and payload requests. The
configured identity needs permission to read that object version. On services
that return only an ETag, the reader pins the ETag for subsequent requests.

```python
from torcharchive import ArchiveReader

with ArchiveReader("s3://example-models/checkpoints/model.tza", s3=True) as archive:
    weight = archive["weight"]
```

Set `max_range_retries=1` on `ArchiveReader` to give each interrupted HTTP or
S3 range one additional attempt. Temporary 502, 503, and 504 responses and
incomplete bodies qualify. Retries stay on the original ETag and S3 version
once the reader establishes them. A changed object or failed digest is a
terminal error. The default application retry budget is zero. An S3 client can
also have its own SDK retry settings.

```sh
torcharchive list s3://example-models/checkpoints/model.tza --s3
torcharchive verify s3://example-models/checkpoints/model.tze --s3 --key-file model.key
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
torcharchive publish-s3 model.tza s3://example-models/checkpoints/model.tza
torcharchive publish-s3 model.tza s3://example-models/checkpoints/model.tza --if-match '"current-etag"'
```

```python
from torcharchive import publish_s3_archive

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
torcharchive publish-s3-shards model.tzm s3://example-models/checkpoints/model.tzm
torcharchive verify-shards s3://example-models/checkpoints/model.tzm weight --s3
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

Install `torcharchive[redis]` and use a URI of the form
`redis://host:port/database/archive`. Percent-encode non-ASCII characters and
reserved URI characters in the archive name. Use `rediss` for a TLS connection.
Python callers can pass their own binary-response Redis client as
`redis_client` for connection configuration and credentials.

```sh
torcharchive publish-redis model.tza redis://localhost:6379/0/model
torcharchive verify redis://localhost:6379/0/model --redis
```

```python
from torcharchive import ArchiveReader, publish_redis_archive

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

Each read checks the generation and the lengths of all referenced blocks in
one Lua call. The reply contains only the requested subrange bytes. For
larger reads, pass `--prefetch-workers 2` or use `prefetch_workers=2` with
`ArchiveReader` to read bounded ranges on independent cursors.
Sequential verification and tensor streams also group adjacent ranges while
respecting the selected tensors and the reader's generation.
