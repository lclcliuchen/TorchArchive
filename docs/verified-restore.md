# Verify and restore model weights

A model restore has three inputs. The archive supplies indexed values and
metadata. The model supplies its architecture and registered state. The
deployment supplies device and memory limits. These examples show how to
verify the archive, preserve tied weights, and exercise the restored model on
a known input before use.

## Choose a loading path

| Goal | Entry point | State created during load |
| --- | --- | --- |
| Run PyTorch state-dictionary hooks | `load_state_dict` followed by the model's `load_state_dict` | A CPU state dictionary with every selected tensor |
| Fill a fully initialized CPU module | `ArchiveReader.restore_module` | At most one full tensor read at a time, with existing parameter identity |
| Fill a large preallocated CPU module | `restore_module(streaming=True)` on an archive, shard reader, or delta overlay | Bounded conversion blocks, with existing parameters and channels-last layout |
| Allocate a complete model from meta state | `ArchiveReader.hydrate_module` | Final CPU or CUDA allocations for registered state |
| Load named regions or apply a dtype policy | `ArchiveReader.load_into_module` | Final allocations and, for in-place writes, temporary rollback data |
| Read a verified subset of one tensor | `TensorRowReader.read_rows` | The requested rows and a bounded page or authenticated-block cache |

Use the model's state-dictionary loader when the architecture relies on hooks
to translate keys or migrate weights. After hydration or device-changing
selective loading, initialize the optimizer from the resulting module's current
parameters. A complete CPU restore uses the initialized module's existing
parameters and checks that all archive aliases for a tied parameter agree.

For staging a complete model from a remote archive, construct a fresh module,
restore and evaluate it, and then publish the new module to the serving process.
For updating a subset of an existing module, use selective loading with the
target model and archive pinned for the duration of the operation.

## Check a CPU model and its tied weights

Run this example from a directory where TorchArchive and PyTorch are installed.
It uses a fixed CPU model, an exact equality check, and a scratch archive.

```python
from pathlib import Path

import torch

from torcharchive import ArchiveReader, save_state_dict


class TiedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(4, 4, bias=False)
        self.head = torch.nn.Linear(4, 4, bias=False)
        self.head.weight = self.encoder.weight
        self.register_buffer("offset", torch.zeros(4))

    def forward(self, inputs):
        return self.head(self.encoder(inputs)) + self.offset


scratch = Path("scratch")
scratch.mkdir(exist_ok=True)
source = scratch / "tied.tza"
torch.manual_seed(42)
trained = TiedModel().eval()
save_state_dict(trained.state_dict(), source)

initialized = TiedModel().eval()
original_parameter = initialized.encoder.weight
with ArchiveReader(source, max_tensor_bytes=1 << 20) as archive:
    archive.verify()
    archive.restore_module(initialized)

assert initialized.encoder.weight is original_parameter
assert initialized.head.weight is original_parameter

with torch.device("meta"):
    deferred = TiedModel().eval()

with ArchiveReader(source) as archive:
    archive.hydrate_module(deferred, device="cpu")

assert deferred.head.weight is deferred.encoder.weight
probe = torch.arange(8, dtype=torch.float32).reshape(2, 4)
with torch.inference_mode():
    expect = trained(probe)
    torch.testing.assert_close(initialized(probe), expect, rtol=0, atol=0)
    torch.testing.assert_close(deferred(probe), expect, rtol=0, atol=0)
```

Use `verify` to check payloads by streaming their bytes. A successful `list`
or iteration over names shows that the index can be read. Selective `verify`
and `repack` read only the selected payloads. A complete verification reads
every indexed payload.

```sh
torcharchive list scratch/tied.tza
torcharchive verify scratch/tied.tza
torcharchive verify scratch/tied.tza encoder.weight head.weight
torcharchive repack scratch/tied.tza scratch/encoder.tza encoder.weight
torcharchive verify scratch/encoder.tza
```

## Exercise an integrity failure before copying values

This local check makes a new damaged copy of the scratch archive. The altered
byte is inside the selected raw tensor, outside the index. Opening the reader
can still read the unchanged index. Full verification detects the payload
digest mismatch.

```python
from pathlib import Path

from torcharchive import ArchiveReader, IntegrityError

source = Path("scratch/tied.tza")
damaged = source.with_name("tied-damaged.tza")
with ArchiveReader(source) as archive:
    position = archive.info("encoder.weight").offset

data = bytearray(source.read_bytes())
data[position] ^= 1
damaged.write_bytes(data)

with ArchiveReader(damaged) as archive:
    assert "encoder.weight" in list(archive)
    try:
        archive.verify()
    except IntegrityError:
        pass
    else:
        raise AssertionError("expected a payload digest failure")
```

Choose `restore_module` when a mutable CPU model can be discarded following an
exception during copying. This path checks structure and verifies payloads
before mutation, then reads the weights for copying. A later read error can
follow a successful preflight. `load_into_module` stages prepared replacements
and the previous values of in-place targets for rollback. Keep the module
exclusive during preparation and publication. A fresh module lets the caller
perform a forward pass and promote the result only after the restore succeeds.

## Plan I/O and allocation

Use `ArchiveReader.info(name)` to inspect logical bytes, stored bytes, dtype,
shape, codec, and digest. The stored size is the length of a tensor's encoded
payload. Logical bytes are the amount needed for its decoded value. Include
model allocations, archive indexes, transport buffers, and temporary staging
when estimating total memory and disk use.

```python
from pathlib import Path

from torcharchive import ArchiveReader

with ArchiveReader(Path("scratch/tied.tza")) as archive:
    for name in archive:
        entry = archive.info(name)
        print(entry.name, entry.shape, entry.dtype, entry.stored_nbytes, entry.nbytes)
```

Use a flat archive when the loader reads a few named tensors repeatedly. Use
shards when independent pieces should upload separately or a deployment should
open only the shards containing its model region. Use raw storage for selective
row reads. Row indexes bind the page checksums to the same archive bytes and
layout. Regenerate the index after repacking. Keep the reference index digest
with the configuration that names the pinned archive revision.

## Check a remote checkpoint on a controlled endpoint

Supply a URL for one stable object. The HTTP reader uses range requests and
pins a strong ETag and the object length. A changed object identity fails the
read. For S3, the reader also pins a version ID when the service returns one.
Prefer a bounded subset of predictable payloads for the first transport check.
Run the same check against a local copy and compare shape, dtype, and exact
values before testing larger transfers.

```python
import os

import torch

from torcharchive import ArchiveReader

url = os.environ["TORCHARCHIVE_TEST_OBJECT"]
with ArchiveReader("scratch/tied.tza") as local:
    expected = local["encoder.weight"]
with ArchiveReader(url, http=True, timeout=5, max_tensor_bytes=1 << 20) as remote:
    remote.verify(["encoder.weight"])
    actual = remote["encoder.weight"]

assert actual.shape == expected.shape and actual.dtype == expected.dtype
torch.testing.assert_close(actual, expected, rtol=0, atol=0)
```

The controlled endpoint should serve the scratch file exactly. Record response
bytes separately for opening the index and for reading payload ranges. Compare
cold reads with cold reads and warmed ranges with warmed ranges. When reporting
prefetch effects, record both throughput and peak resources against the default
one-worker path. A remote range benchmark depends on the object layout and the
transport's cache and latency.

Encrypted range reads verify authenticated blocks before releasing their logical
content. The encrypted row selection path verifies the caller's reference
index digest as well as the source archive binding. For exporting a normal
PyTorch checkpoint, select the plaintext output deliberately and verify it in a
scratch location before promoting it.
