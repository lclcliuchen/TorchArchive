# Use the command line

Verify, inspect, and convert archives from a shell. Inspect the options for
an individual command with `torcharchive COMMAND --help`.

## Command line

```sh
torcharchive pack model.pt model.tza --compression zlib
torcharchive list model.tza --json
torcharchive verify model.tza
torcharchive repack model.tza weights.tza weight --compression zlib
torcharchive unpack model.tza weights.pt weight bias
```

`pack` reads a tensor state dictionary produced by `torch.save` using
PyTorch's weights-only loader. Pass `--encode-workers 2` to enable parallel
CPU encoding. Use `--tensor-compression NAME raw` to keep a named tensor
mappable in an otherwise compressed checkpoint.
[`pack-shards`](sharded-checkpoints.md#save-a-state-dictionary-directly-as-shards)
writes selected state directly to independent shard files.
`unpack` can accept tensor names to export a subset. The same
commands are available through `python -m torcharchive`. Pass
`--compression preserve` to `repack`, `repack-stream`, `split-archive`, or
`merge-shards` to keep each selected tensor's verified raw or zlib bytes.
Use [`split-stream`](sharded-checkpoints.md#publish-shards-from-a-native-pipe)
to publish verified shards from one native frame on standard input.

### Estimate tensor storage

```sh
torcharchive list model.tza --summary
torcharchive list https://storage.example/model.tza --http --summary
```

The JSON report lists the tensor count, decoded bytes (`nbytes`), stored
payload bytes (`stored_nbytes`), and totals by dtype and codec. The five
largest tensors appear in descending decoded size, with ties sorted by
name. Call `reader.index_summary(largest=0)` to skip that list in Python.

These totals exclude container framing, the index, encryption overhead and
runtime buffers. The summary uses only the open index. Opening a native
HTTP archive reads its framing and index through range requests. Standard
input still spools the archive. Use `verify` to check payload integrity.

### Compare two archives

```sh
torcharchive diff baseline.tza candidate.tza
```

The `diff` command compares two native archive indexes without reading tensor
payloads. Its JSON report gives index totals for both archives, added and
removed tensor records, and changed tensors grouped by name. A tensor changes
when its dtype, shape, decoded size, stored size, codec or logical SHA-256
differs. State metadata changes are reported as a boolean. Pass `--key-file`
when both archives share an encryption key. In Python call
`torcharchive.compare_archives(baseline, candidate)`; it accepts archive paths
or open `ArchiveReader` objects.

Use `--max-selection-bytes` with `unpack` to bound the combined decoded
tensor sizes. The command checks the index before reading selected payloads or
replacing the output file.

```sh
torcharchive unpack model.tza weights.pt weight bias --max-selection-bytes 25165824
```

Use `-` as the source for `list`, `verify`, `unpack`, or `export-numpy` to
read from standard input into private scratch. Set `--max-stream-bytes` for
an input ending at EOF or `--stream-bytes` to consume one exact frame. Set
`--stream-sha256` to check the physical input and `--spool-dir` to choose a
scratch directory.

```sh
cat model.tza | torcharchive verify - weight --max-stream-bytes 10485760
```

Pass `-` as the destination for `pack` to write only archive bytes to
standard output. The sender writes directly to the pipe and the receiver
spools within its configured limit. An interrupted sender can leave an
incomplete frame. Prefer a file destination when publishing a local archive
with atomic replacement.

```sh
torcharchive pack model.pt - --compression zlib | \
  torcharchive verify - weight --max-stream-bytes 10485760
```

Use `export-numpy` to write a single named tensor to a standard `.npy` file.
The command verifies the selected data in bounded chunks and replaces the
destination only after the payload passes verification. It accepts a trusted
index hash and the same remote source options as `list`. Add `--allow-opaque`
to store NumPy void items for formats such as bfloat16. For an encrypted
source, provide `--key-file` and explicitly request `--plaintext-output`.

```sh
torcharchive export-numpy model.tza weight.npy weight
```

Set `--max-range-retries` with `list`, `verify`, `unpack`, `export-numpy`,
or `repack` to retry interrupted HTTP or S3 requests within the original
archive revision.
This budget is per request. Digest and version failures remain terminal.

```sh
torcharchive verify https://example.com/model.tza weight --http --max-range-retries 1
```

Use `import-numpy` to bring a C-order `.npy` file back into a native archive.
The importer normalizes numeric byte order, validates the file size against
its header, and reads the payload in bounded blocks. It accepts NumPy 1.0 and
2.0 file headers with plain numeric dtypes.
Use [`import-numpy-shards`](sharded-checkpoints.md#import-numpy-files-directly-into-shards)
to pack a JSON list of C-order or Fortran-order source files into native
shards. To recover an exported array of
void items, specify its native dtype, such as `--opaque-dtype bfloat16`.
Use `--expected-sha256` with a trusted digest of the canonical little-endian
tensor bytes, or `--key-file` to encrypt the new archive.

```sh
torcharchive import-numpy weight.npy restored.tza weight --compression zlib
```

When writing PyTorch CPU tensors, TorchArchive reads strided views in logical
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
from torcharchive import ArchiveWriter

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
torcharchive pack-raw weights.json weights.tza --compression zlib
```

`--key-file` encrypts the output. A size mismatch, digest mismatch, or source
read failure aborts publication and preserves an existing destination.

## Verify payload bytes

From a source checkout, run `python -m pytest -q tests/test_payload_vectors.py`.
Use `-k "negative-zero or transposed"` to focus on sign bits and strided
inputs. The tests build two small CPU archives and check the same cases
under both raw and zlib encoding. Empty tensors always use the raw codec.

Each row of `tests/payload_vectors.jsonl` records a dtype, logical shape,
source values and expected little-endian bytes in hex. A transposed row
starts with the reversed shape and swaps its axes before writing. Complex
values use real and imaginary pairs, in that order. The reference bytes
come from packing the individual lanes with Python's `struct` module.

The checks compare the indexed payload span, decoded digest and restored
tensor against each row, including signed zeros and subnormals. They also
cross-check the totals shown by `list --summary` against the byte counts
in the reference file.
