# Runnable examples

Install the package in the Python environment used to run these examples. Each
example creates its files in a private temporary directory and checks its own
result before printing measurements.

## Restore a saved model

```sh
python examples/model_round_trip.py
```

The example saves a small PyTorch model with tied weights, restores an already
initialized model, and hydrates a separate model on the meta device. It
compares both forward passes exactly. It then changes a tensor byte in a copy,
checks that the failed selective restore leaves the target intact, and retries
with the verified archive. The printed sizes are file and payload bytes. The
timings describe one CPU run.

## Protect existing weights and rotate a key

Install the package's `encryption` extra, then run this example.

```sh
python examples/encrypted_checkpoint.py
```

Two fresh ephemeral keys protect and rotate an archive. The wrong-key attempt
must preserve the previous output. The script checks both protected copies
against the original tensor digests and values and reports the actual framing
overhead in bytes.

## Resume a training run

```sh
python examples/resume_training.py
```

This example trains a model with dropout, AdamW, and a step scheduler. It saves
the model, optimizer, scheduler, progress, and PyTorch random number generator
state after two batches. Fresh model, optimizer, and scheduler instances
resume from that checkpoint and produce the same next losses, learning rates,
model values, and optimizer state as the uninterrupted path. It discovers the
optimizer parameter IDs from the index and reads just the model under a byte
budget that rejects the full training state.

## Measure lazy training-state loading

```sh
python examples/measure_lazy_checkpoint.py
```

The script serves a generated checkpoint through a loopback HTTP range server.
It compares index traffic, a plan that fetches zero additional bytes, a model
selection whose related view shares its backing storage, and complete
streaming verification. The model runs under a byte budget that excludes the
larger optimizer buffer. The script also publishes an inference-only native
archive from the same remote source, verifies the selected view's alias, and
compares the model's forward pass. It counts response bodies, including the
index ranges needed to open the source.

## Exchange a model with Safetensors

Install `safetensors` and run the example.

```sh
python examples/safetensors_model_exchange.py
```

The script writes a local model configuration, exports directly from native
shards to a Hugging Face-style Safetensors index, and reads the result with
the official Safetensors library. It also imports the index back to a native
archive, compares both forward passes, and checks that an invalid index leaves
the existing destination intact.

## Keep raw weights beside compressed training state

```sh
python examples/mixed_codec_checkpoint.py
```

The example leaves the frequently read weights raw for file mapping and
compresses the optimizer accumulator. It compares verified archive sizes
with an all-raw export, and verifies exact bytes after both file and stream
repacking. It also times a re-encoding run with the same per-tensor codecs.

## Reopen an offline Transformers model and tokenizer

Install `transformers`, `tokenizers`, and `safetensors`. The example has been
run with Transformers 4.57.6 and Tokenizers 0.22.2.

```sh
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 \
  python examples/local_transformers_exchange.py
```

The script trains a small Llama decoder and builds a local vocabulary. It
imports the sharded weights into a compressed native archive, exports a new
Safetensors shard layout, and reopens the model and tokenizer after removing
the temporary source tree. It checks tensor digests, shared embedding
identity, predictions, and masked incremental decoding with a KV cache.

## Measure HTTP row page sizes

```sh
python examples/benchmark_row_page_sizes.py --page-bytes 4096 16384 65536 262144
```

The example serves the same raw embedding over loopback HTTP and checks each
contiguous or sparse read against its original NumPy values, including
duplicate rows. It reports snapshot size, exact verified response bytes,
actual requests, and a complete verification for comparison. The timing
samples describe the loopback run.

## Comparison with the pinned upstream examples

The [upstream examples at the reference revision](https://github.com/coreweave/tensorizer/tree/27ecd6d44e7cad112070ce8ab2660a48213a63f0/examples) cover cloud-hosted models, encryption, interoperability, and benchmarking. The examples here use generated CPU data for direct execution.

| Upstream entry | Purpose | Local example |
| --- | --- | --- |
| `serialize.py` | Send a transformers model to an object store | `model_round_trip.py` creates the native archive and checks it against the original model |
| `deserialize-simple.py` | Restore a configured model and run inference | `model_round_trip.py` checks forward outputs from initialized and meta targets |
| `deserialize.py` | Configure loading, integrity checks, and inference timing | `model_round_trip.py` checks rollback and reports CPU save and restore time, and `measure_lazy_checkpoint.py` measures selected HTTP reads |
| `encryption.py` | Round-trip protected model weights | `encrypted_checkpoint.py` checks the protected weights against the original |
| `encrypt_existing.py` | Change encryption of existing checkpoints | `encrypted_checkpoint.py` rotates the key and checks wrong-key recovery |
| `hf_serialization.py` | Move model, configuration, and tokenizer components between formats | `local_transformers_exchange.py` reopens the model and a local tokenizer across two shard layouts |
| `benchmark` | Compare serialization and deserialization of model formats in Kubernetes | `safetensors_model_exchange.py` records matched-model file sizes and `model_round_trip.py` measures a small CPU run |
| `benchmark_buffer_size` | Measure transport behavior under different buffer sizes | `benchmark_row_page_sizes.py` compares verified page sizes over actual HTTP ranges |

`resume_training.py` covers training recovery with optimizer, scheduler, and
random state. Timing results describe the local fixture. Cloud transport, large
model throughput, and accelerator performance need measurements in their
deployment environments.

## Load into a reusable CPU buffer

```sh
python examples/preallocated_cpu_load.py
```

The script fills a 4 MiB slice of a larger CPU allocation. It checks that a
transactional read rejects an undersized journal budget before changing the
destination. It also attempts a direct read of a damaged copy, catches the
checksum error, refills the same storage from the healthy archive, and checks
the neighboring values. It also converts the same float32 payload into a
preallocated float16 tensor under the smaller destination-based budget.
Reported journal budgets and timings describe the local fixture.

## Resume a replica and refresh a matched archive

```sh
python examples/resume_replica.py
```

This example requires POSIX file locking. It interrupts an actual local
replication after writing a verified prefix, checks that the existing
destination remains available, and resumes by reusing the prefix. It then
changes one tensor value, builds the new catalog, and refreshes the same
destination by reusing matching blocks from the previous archive. A read-only
plan reports the reusable and missing bytes before each transfer. The example
checks both predictions against the final results.

## Restore a preallocated channels-last module

```sh
python examples/streaming_module_restore.py
```

The script restores weights larger than its whole-tensor materialization limit
into an initialized CPU module. A verified streaming load preserves its
channels-last layout, storage pointer, and tied buffers. A selective update
then updates the same allocation under an explicit journal limit. A separate
meta module uses the same archive and hydrates tied channels-last CPU
allocations under a zero-byte journal budget.

## Restore a batch into one CPU arena

```sh
python examples/batch_buffer_restore.py
```

The example restores two tensors from separate shards into disjoint slices of
a single float16 allocation. It caps journal space using the destination
sizes, checks that a damaged later shard leaves both slices unchanged, and
retries with the verified original archive using one undo journal. It
also fills disposable buffers in a single pass with a zero journal budget.

## Gather remote embedding rows

```sh
python examples/gather_embedding_rows.py
```

This example uses a trusted row index to fetch requested embedding rows over
loopback HTTP, including repeated indices. It measures the bounded range
requests, checks exact PyTorch results, and retries after a deliberately
changed page fails its digest check.

## Fill and publish memory-mapped NumPy arrays

```sh
python examples/mapped_numpy_export.py
```

The script fills a 2 MiB slice of a NumPy memory map with the reader's
whole-tensor limit set to 1 MiB. It refills the same slice and a separate array
as a batch after a digest failure and checks the surrounding rows.
It also exports a standalone `.npy` file, attempts to replace it with a
damaged input, and opens the preserved array with NumPy's standard reader.
The exported array is imported into a new archive using the original tensor
digest, and its values are compared exactly.

## Append and restore independent archives in one file

```sh
python examples/embedded_archive.py
```

The script appends two model states to one container and retains their offsets
and lengths. A failed third append preserves both archives. It restores each
model from its recorded region, compares forward outputs and checks that the
borrowed file remains open at its original cursor position.

## Write an archive from a strided NumPy memory map

```sh
python examples/strided_numpy_checkpoint.py
```

The script saves a transposed, reversed view of a big-endian memory map in
logical row-major order. It checks that a wrong payload digest leaves the
prior archive intact, then restores the original values into a second map.

## Exchange archives through a pipe

```sh
python examples/streamed_archive_input.py
```

The example writes two complete frames directly to an OS pipe with
`save_state_dict_to_stream`. The receiver checks trusted lengths and digests
against the bytes it spools to private scratch for indexed reading. It
confirms both sets of tensor values and reads an application trailer from
the same pipe after closing both archive readers.

## Convert selected Safetensors values from a pipe

Install `safetensors` and run the example.

```sh
python examples/streamed_safetensors_input.py
```

The official library writes a Safetensors file with one selected tensor and
a larger unused tensor. The example reads the file through an OS pipe,
verifies the selected wire header and tensor digest, and restores the
selected values from the new native archive. It then exports those values
over a second pipe and checks them with the official Safetensors loader.

## Export selected native pipe values to Safetensors

```sh
python examples/streamed_safetensors_export.py
```

Run this example with `safetensors` installed. It converts one native input
frame to selected Safetensors over two pipes and compares the result with
ordinary file export. It verifies that the next input record is readable and
that a damaged footer yields a short stream and preserves an existing file.

## Map verified rows from an offline Safetensors checkpoint

```sh
python examples/local_safetensors_row_views.py
```

Install `safetensors` and run the script on a little-endian CPU. It writes
an official Safetensors member, builds its row catalog locally, and maps a
small embedding range into NumPy and PyTorch. It compares the lookups against
the original model, checks the mapping budget, and then verifies that a
private edit leaves the source bytes and NumPy view intact.

## Save a model directly into native shards

```sh
python examples/save_sharded_state.py
```

The script writes a mixed-codec state dictionary directly into independent
shards and checks each member digest against a write-then-split run. It maps
the raw embedding, restores tied weights into a fresh meta module, and
compares the exact model outputs. The printed times describe the local run.

## Write native shards from NumPy files

```sh
python examples/shard_numpy_files.py
```

The example imports Fortran-order and C-order NumPy files with different
codecs, checks the exact canonical tensor bytes, and opens the raw weights
as a read-only array. A failed digest check removes the unpublished
generation.

## Pipe a native model into independent shards

```sh
python examples/shard_from_pipe.py
```

The example selects model weights from a native checkpoint supplied over a
pipe and verifies the same member digests as file-based sharding. It restores
a fresh meta module and checks the shared parameter across two shard files
and the exact model output. A damaged source footer leaves no published
manifest or staged generation behind.

## Verify and rekey an encrypted pipe

Install the `encryption` extra and `safetensors` to run this example.

```sh
python examples/encrypted_pipe_exchange.py
```

The script verifies a native ciphertext frame from a real pipe using an
encrypted index snapshot, then writes a selected archive under a fresh key.
It exports the same checked values over a second pipe as plaintext
Safetensors and opens them with the official library. It checks that a wrong
key fails, that plaintext output requires permission, and that a damaged
authentication tag leaves the existing destination intact.

## Run inference with read-only mapped NumPy weights

```sh
python examples/mapped_numpy_archive.py
```

The example checks inference from verified array views of a native archive
and a two-shard checkpoint. It uses the views after closing their readers
and checks that a changed payload fails verification.

## Hydrate a model with private file mappings

```sh
python examples/mapped_torch_checkpoint.py
```

The same tied meta model is hydrated from a native archive and from local
shards. The example runs both models after closing their readers and
checks that mutating their mapped weights leaves checkpoint bytes intact.

## Map weights from a partial local Safetensors cache

```sh
python examples/mapped_safetensors_checkpoint.py
```

The example builds official Safetensors files, fingerprints the known
checkpoint, and maps selected values from a one-file
checkpoint and a partial Hugging Face cache. It compares CPU predictions
and checks that mapped writes leave the original checkpoint bytes intact.

## Select weights from a native checkpoint pipe

```sh
python examples/streamed_checkpoint_selection.py
```

The example anchors an index snapshot and uses it to repack one verified
tensor directly from a binary pipe. It checks the output tensor and reads
the next application record from the same input.
