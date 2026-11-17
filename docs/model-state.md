# Save, verify, and restore model state

Use these workflows for flat PyTorch state dictionaries and initialized or
fresh models. Choose preallocated buffers when working memory is limited.

## Save and restore a model

The [verified restore guide](verified-restore.md) covers tied weights,
integrity failure checks, and comparisons between local and remote loading.

```python
import torch
from torcharchive import ArchiveReader, load_state_dict, save_state_dict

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

### Write an archive to a binary stream

Use `save_state_dict_to_stream(state, sink)` to send a flat state dictionary
to a blocking binary writer, such as a pipe. Use
`ArchiveWriter.to_stream(sink)` when appending individual tensors or logical
byte blocks. Both write directly and keep the sink open after finishing and
flushing one complete archive. The sink starts at the beginning of the new
frame, and the caller controls any surrounding framing. If writing fails
after transfer starts, discard the incomplete frame.

The [pipe example](../examples/streamed_archive_input.py) writes two frames
and reads them back using exact lengths and SHA-256 digests. The reader
spools each input frame because the native index is at the end of the frame.

### Save NumPy arrays directly

Use `ArchiveWriter.add_numpy` with an existing NumPy array or memory map.
It stores tensor values in logical row-major order and converts byte order
in bounded blocks. A reversed or transposed view can be written directly.
Keep the input array and its backing storage stable for the duration of the
write. For fixed-width void arrays, specify `opaque_dtype` and supply the
canonical little-endian bytes of the named dtype.

```python
import numpy as np
from torcharchive import ArchiveWriter

weights = np.load("weights.npy", mmap_mode="r", allow_pickle=False)
with ArchiveWriter("weights.tza") as archive:
    archive.add_numpy("weight", weights.T)
```

The [strided NumPy example](../examples/strided_numpy_checkpoint.py) writes a
big-endian map, retries after a digest failure, and checks the restored values.

### Map verified local tensors as NumPy views

Use `map_numpy` or `map_numpy_many` to check raw tensor SHA-256 digests
and expose their existing bytes as read-only NumPy arrays. The views also
work with archives opened in a regular file region with
`ArchiveReader.from_file`. They keep the OS mapping alive after the archive
reader closes.

```python
from torcharchive import ArchiveReader

with ArchiveReader("model.tza") as checkpoint:
    parameters = checkpoint.map_numpy_many(
        ["weight", "bias"], max_mapping_bytes=8 << 20
    )
```

The batch reserves one file span from an aligned offset, including gaps
between selected tensors, and checks only the selected payload digests. The mapping
limit bounds that span. Keep the underlying checkpoint file stable while
verifying or accessing any returned view. Read-only access controls writes
through the array. External modification or truncation of the file still
affects its backing pages. Choose `read_numpy_into` when you need separate
storage, writable arrays, or remote, encrypted, or compressed inputs.
Set `allow_opaque=True` to view fixed-width little-endian bytes of types
such as bfloat16.

The [mapped NumPy example](../examples/mapped_numpy_archive.py) checks
inference over local archive and shard views and verifies that altered
payloads are rejected.

### Limit state dictionary allocations

Pass `max_selection_bytes` to `ArchiveReader.load_state_dict` to cap the
combined decoded size of selected tensors. The reader checks the index before
reading any of their payloads. It counts each requested name once and includes
all of each tensor's logical bytes. Python objects, state metadata, and
transport buffers are outside this limit. A separate `max_tensor_bytes` limit
applies to each whole tensor.

```python
with ArchiveReader("model.tza", max_tensor_bytes=16 << 20) as archive:
    weights = archive.load_state_dict(("weight", "bias"), max_selection_bytes=24 << 20)
```

The same selection cap works with local and remote sharded readers and delta
overlays. Use the [buffer API](#read-a-batch-into-existing-cpu-storage) to
reuse memory that is already allocated.

### Read into an existing CPU tensor

Use `read_into` to reuse caller-allocated storage. The CPU destination must
match the archived shape and dtype and use a contiguous, channels-last, or
channels-last-3D memory format. Views with those layouts can use separate
slices of a larger allocation. The dtype matches by default. Set
`dtype_policy="floating"` to convert supported real floating-point dtypes
in bounded blocks. The journal budget uses the destination tensor's size.

```python
import torch
from torcharchive import ArchiveReader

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
Run [the CPU arena example](../examples/batch_buffer_restore.py) to see a
two-shard restore and recovery from a damaged second shard.

Set `stage_payloads=False` to keep only the undo journal. The reader first
checks all selected payloads, then reads and verifies them again while filling
the target buffers. A source change or copy failure during the second pass
triggers rollback. This reduces journal space to the total destination bytes
plus any encrypted framing. It requires two passes over selected payloads,
which is most practical when local scratch space is scarce or the source is
nearby.

For a batch you can discard or refill if loading fails, pass
`transactional=False`. This sends each selected payload straight to its
destination buffer in one pass and uses no batch journals. Each payload is
still checked as it is read. If the operation raises, treat all the destination
buffers as invalid. With this option, `stage_payloads` has no effect. A remote
shard reader configured to spool whole shards still uses its configured spool.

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

### Hydrate CPU models from private mapped weights

Use `ArchiveReader.hydrate_mapped_module` with a meta model and a local
raw, unencrypted checkpoint on a little-endian CPU. The reader checks the
registered state, the archive metadata, and every tensor payload before
replacing the model slots. It preserves tied parameters and registered
buffers. One copy-on-write mapping backs the state, so writes made by the
model become private pages. A model or tensor retains the mapping after
the reader closes.

```python
import torch
from torcharchive import ArchiveReader

mapped_model = torch.nn.Linear(4, 2, device="meta")
with ArchiveReader("model.tza") as checkpoint:
    checkpoint.hydrate_mapped_module(mapped_model, max_mapping_bytes=8 << 20)
```

For direct access to mapped tensors, call `map_tensor(name)` or
`map_state_dict(names)`. The dictionary preserves the selected name order and
module version metadata. Set `max_mapping_bytes` to bound the mapped file
span, including gaps and leading alignment. Keep backing files stable while
mapped tensors or models are in use. Use `hydrate_module` for device
placement or decoded storage.

The [mapped model example](../examples/mapped_torch_checkpoint.py) verifies
inference, tied identity, and private writes for standalone and sharded
checkpoints.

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
