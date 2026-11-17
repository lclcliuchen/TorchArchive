# Select state from a structured checkpoint

Training checkpoints often contain a module state dictionary, optimizer state,
and scalar progress together. A native structured checkpoint stores that data
graph and its tensor storages. Use a path to extract the model state for
inference or select several related values for training recovery.

## Convert a local PyTorch checkpoint

The input is a regular local ZIP-format file written by `torch.save`. The
converter uses the CPU weights-only loader on supported PyTorch versions and
checks its ZIP layout. Its native output contains data nodes and typed tensor
storages. Store architecture configuration and initialization code alongside the
checkpoint used to restore a model.

This example writes one shared view and an optimizer-sized buffer. It uses a
small deterministic model so its identity can be checked after conversion.

```python
from pathlib import Path

import torch

from torcharchive import import_torch_checkpoint

directory = Path("scratch/structured")
directory.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
model = torch.nn.Linear(4, 3, bias=False)
state = model.state_dict()
source = directory / "training.pt"
torch.save(
    {
        "model": state,
        "optimizer": {
            "weight_view": state["weight"][:, :2],
            "momentum": torch.zeros(1 << 20, dtype=torch.float32),
        },
        "step": 12,
    },
    source,
)
import_torch_checkpoint(source, directory / "training.tza")
```

For existing checkpoints, the equivalent command uses the local source and a
separate destination. Select raw storage for a direct comparison of stored
bytes, or request `--compression zlib` when checking whether disk size warrants
the extra compression work.

```sh
torcharchive import-torch-checkpoint scratch/structured/training.pt scratch/structured/training-copy.tza
```

For direct native writing, call `save_torch_checkpoint` with the assembled state
instead of saving a PyTorch file first. Use the conversion path when the
training job already produces a compatible PyTorch checkpoint.

## Supported PyTorch files and graph values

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
limitations. Use a current patched release.
[PyTorch serialization documentation](https://docs.pytorch.org/docs/2.15/notes/serialization.html#weights-only-security) · [PyTorch 2.6 security fix](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)

Cyclic graphs, arbitrary Python objects, tensor subclasses, mixed-dtype
shared storage, and non-strided layouts are unsupported. Export writes a
standard unencrypted PyTorch file. If the native input uses `--key-file`, add
`--plaintext-output` to explicitly authorize that conversion.

## Select branches by typed path

A path is an ordered sequence of keys and indices. The empty path selects the
root. Each mapping component uses the exact key type. A path through a list or
tuple uses a nonnegative index. Use a JSON array with the CLI so that an
integer dictionary key remains distinct from its string spelling.

| Target | Python path | CLI path |
| --- | --- | --- |
| Entire checkpoint | `()` | `[]` |
| Model state | `("model",)` | `["model"]` |
| Model weight | `("model", "weight")` | `["model", "weight"]` |
| Scalar step | `("step",)` | `["step"]` |
| Parameter zero's optimizer statistics | `("optimizer", "state", 0)` | `["optimizer", "state", 0]` |

This path reader opens and validates the native archive index. It resolves the
selected graph closure to find the required backing storages. In the example,
the model weight and its optimizer view can be read together using one shared
allocation, while the unrelated momentum tensor stays outside that selection.

```python
from pathlib import Path

import torch

from torcharchive import ArchiveError, TorchCheckpointReader

checkpoint = Path("scratch/structured/training.tza")
with TorchCheckpointReader(checkpoint, max_storage_bytes=1024) as reader:
    model_state, weight_view, step = reader.read_many(
        [("model",), ("optimizer", "weight_view"), ("step",)]
    )
    assert step == 12
    assert model_state["weight"].untyped_storage().data_ptr() == weight_view.untyped_storage().data_ptr()
    torch.testing.assert_close(model_state["weight"][:, :2], weight_view, rtol=0, atol=0)

    try:
        reader.read()
    except ArchiveError:
        pass
    else:
        raise AssertionError("expected the complete checkpoint to exceed the storage budget")

restored = torch.nn.Linear(4, 3, bias=False)
restored.load_state_dict(model_state)
torch.testing.assert_close(restored.weight, model_state["weight"], rtol=0, atol=0)
```

`read_many` returns the requested values in the supplied order. It preserves
repeated objects, shared storage, offsets, and strides within that combined
result. A subsequent read gets its own materialization. Use one joint read for
branches that must stay tied to each other in memory.

The storage budget counts the full backing storage required by the selected
views. A view on a small portion of a large storage still requires that
storage. Shape, stride, and offsets follow the typed graph and the original
tensor layout. Use `max_index_bytes` to bound the index independently of
`max_storage_bytes`. A reader checks both limits before the corresponding
index body or selected backing storages are read or allocated.

## Discover paths from the index

`describe(path)` lists a mapping's typed keys or a sequence's length. For a
tensor it reports dtype, shape, strides, storage offset, and backing storage
size. These descriptors help discover optimizer parameter IDs or inspect
shared views before selecting tensors. Looking up a descriptor uses only the
validated index.

```python
with TorchCheckpointReader(checkpoint) as reader:
    optimizer_keys = reader.describe(("optimizer",)).keys
    weight = reader.describe(("model", "weight")).tensor
```

```sh
torcharchive inspect-torch-checkpoint scratch/structured/training.tza \
  --path '["optimizer"]'
```

For mappings, check the value and type of each key when constructing paths.
Omitting the path describes the root object.

## Plan storage before reading

Use `TorchCheckpointReader.plan(paths)` after opening the checkpoint to count
the unique objects and backing storages required by typed paths. Shared views
charge their backing storage once. The plan reports logical storage bytes,
encoded payload bytes, and whether the configured allocation budget is
sufficient. It uses the validated index without fetching tensor payloads. Encoded
payload bytes exclude the index and transport framing or encryption blocks.

```python
with TorchCheckpointReader(checkpoint, max_storage_bytes=1024) as reader:
    paths = [("model",), ("optimizer", "weight_view")]
    plan = reader.plan(paths)
    if plan.fits_storage_limit:
        model_state, weight_view = reader.read_many(paths)
```

```sh
torcharchive plan-torch-checkpoint scratch/structured/training.tza \
  --path '["model"]' --max-storage-bytes 1024
```

Omit the paths to plan the entire checkpoint. The CLI emits JSON and accepts
the same source, encryption, timeout, and index limit options as structured
checkpoint export.

## Verify selected training state without allocating tensors

`verify(path)` or `verify_many(paths)` streams and checks the selected backing
storages against their indexed digests. Shared storage is checked once.
Verification works even when a subsequent read would exceed the configured
allocation budget. The returned plan reports that budget comparison.

```sh
torcharchive verify-torch-checkpoint scratch/structured/training.tza \
  --path '["optimizer"]' --max-storage-bytes 1024
```

Omit the paths to check all backing storages. The verification command exits
with a nonzero status if a selected payload fails verification.

## Extract a smaller native checkpoint

Use `extract_torch_checkpoint` or the corresponding CLI to copy only
selected storages into a new native structured archive. The output root
is the one selected subtree, or a tuple in selection order when selecting
several subtrees. It retains aliases, strides, offsets, and the metadata
of selected state dictionaries.

```sh
torcharchive extract-torch-checkpoint scratch/structured/training.tza \
  scratch/structured/native-model.tza --path '["model"]'
```

The source can be a local file, HTTPS endpoint, or S3 URI. Each selected
backing storage streams once and must match its indexed checksum before
the output can replace an existing file. A selected tensor view still
carries its complete backing storage, including bytes outside that view.
For encrypted input, `--key-file` supplies the source key. The destination
reuses that key unless you pass an `--output-key-file` or
`--plaintext-output`.

## Export the result for PyTorch

The export command writes an ordinary `torch.save` ZIP. One `--path` exports
the selected object. Several `--path` values export a tuple of the jointly
selected objects in argument order. Invoke the source model's normal
state-dictionary loader with the resulting model dictionary.

```sh
torcharchive export-torch-checkpoint scratch/structured/training.tza \
  scratch/structured/model.pt --path '["model"]' --max-storage-bytes 1024

torcharchive export-torch-checkpoint scratch/structured/training.tza \
  scratch/structured/tied-pair.pt --path '["model"]' --path '["optimizer", "weight_view"]'
```

```python
from pathlib import Path

import torch

source = Path("scratch/structured/training.pt")
state = torch.load(source, weights_only=True, map_location="cpu")
pair = torch.load(source.with_name("tied-pair.pt"), weights_only=True, map_location="cpu")
torch.testing.assert_close(pair[0]["weight"], state["model"]["weight"], rtol=0, atol=0)
assert pair[0]["weight"].untyped_storage().data_ptr() == pair[1].untyped_storage().data_ptr()
```

If the source uses AES-GCM framing, open it with the source key. Exporting it
to a regular PyTorch checkpoint requires `--plaintext-output` with the CLI or
`plaintext_output=True` from Python. Keep the selection in native format when
its consuming deployment uses the native reader and encrypted storage.

## Measure a remote selection

The structured reader can open the same native object using `http=True` or
`s3=True`. Its archive reader uses the remote object's identity and verifies
the selected storage payloads. Start with a local copy and a pinned remote
test object containing the same archive. Use the same path and storage limit
in both runs.

```python
import os
from pathlib import Path

import torch

from torcharchive import TorchCheckpointReader

source_url = os.environ["TORCHARCHIVE_STRUCTURED_TEST_OBJECT"]
local_path = Path("scratch/structured/training.tza")
with TorchCheckpointReader(local_path) as local:
    expected = local.read(("model",))
with TorchCheckpointReader(source_url, http=True, max_storage_bytes=1024, timeout=5) as remote:
    actual = remote.read(("model",))
torch.testing.assert_close(actual["weight"], expected["weight"], rtol=0, atol=0)
```

Record the bytes used to open the archive and its index alongside the bytes
read for the selected storages. With encrypted framing, the reader fetches
and verifies the full authenticated blocks intersecting the selection.
Compression and prefetch can also affect actual body bytes. Keep transport
settings and cache conditions fixed when comparing against a complete read.

For a whole-checkpoint integrity assertion, perform a whole verified read.
A selected read authenticates and verifies the selected storages under the
validated structural manifest. Use those verified values for the selected
module state or the requested checkpoint fields.
