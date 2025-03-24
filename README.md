# Tensorizer

Tensorizer stores PyTorch checkpoints in indexed archives. Read individual
tensors from local files, HTTP, S3, or Redis, and verify payloads with bounded
I/O. Tensorizer 3.0 uses the native v2 archive format (`.tza`) with optional
authenticated encryption (`.tze`).

## Install

From this checkout, use Python 3.10 or newer.

```sh
python -m pip install .
```

## Save and verify a model

```python
import torch
from tensorizer import ArchiveReader, save_state_dict

model = torch.nn.Linear(4, 2)
save_state_dict(model.state_dict(), "model.tza")

restored = torch.nn.Linear(4, 2)
with ArchiveReader("model.tza") as archive:
    archive.verify()
    restored.load_state_dict(archive.load_state_dict())
    torch.testing.assert_close(archive.read("weight"), model.weight, rtol=0, atol=0)

probe = torch.ones(1, 4)
torch.testing.assert_close(restored(probe), model(probe), rtol=0, atol=0)
```

Inspect the generated archive or verify one tensor from the shell.

```sh
tensorizer list model.tza --json
tensorizer list model.tza --summary
tensorizer verify model.tza weight
```

Use [the index summary](docs/command-line.md#estimate-tensor-storage) to
estimate decoded tensor sizes before loading a remote checkpoint.

## Guides

| Task | Guide |
| --- | --- |
| Save, verify, and restore model weights | [PyTorch model state](docs/model-state.md) |
| Load into existing buffers or retry a failed batch | [Preallocated CPU buffers](docs/model-state.md#read-a-batch-into-existing-cpu-storage) |
| Split a checkpoint and restore selected shards | [Native shards](docs/sharded-checkpoints.md) |
| Read or publish through HTTP, S3, or Redis | [Remote archives](docs/remote-storage.md) |
| Inspect, select, merge, or resume a copy | [Archive operations](docs/archive-operations.md) |
| Resume training with shared tensor views and optimizer state | [Structured PyTorch checkpoints](docs/structured-checkpoints.md) |
| Exchange files with Hugging Face or Tensorizer 2.x | [Safetensors](docs/safetensors.md), [Tensorizer wire checkpoints](docs/tensorizer-wire-checkpoints.md) |
| Read or reconstruct an incremental checkpoint | [Delta chains](docs/checkpoint-deltas.md) |
| Read the wire format, embed a checkpoint, or encrypt an archive | [Native layout and encryption](docs/archive-format.md) |
| Run commands from a shell | [Command-line workflows](docs/command-line.md) |

Run the [standalone examples](examples/README.md) to exercise CPU restores,
training recovery, corruption handling, and measured range reads.

## Tests

```sh
python -m pip install -e '.[test,encryption,legacy-encryption,s3,redis]'
python -m pytest -q
```

Redis tests use a disposable server with a Unix socket and persistence
disabled. Install `redis-server` to run those tests locally.

Originally developed by [CoreWeave and contributors](https://github.com/coreweave/tensorizer).
[MIT license](LICENSE)
