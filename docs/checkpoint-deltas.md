# Read and verify a chain of checkpoint deltas

A delta records the final logical checkpoint and carries the payloads that
changed from its base. Use an overlay when a deployment reads only part of a
recent checkpoint. Use reconstruction when a consumer needs one complete
archive or when consolidating an old chain.

## Create a chain and pin the desired target

Write the base and each intended target before generating its delta. Each
delta binds to the checkpoint immediately before it. Preserve the chain order
when passing it to the reader. `target_sha256` identifies the final logical
checkpoint, including tensor order, shapes, dtypes, digests, and state
metadata. The target identity is independent of raw or compressed physical
storage and AES-GCM framing.

```python
from pathlib import Path

import torch

from torcharchive import DeltaArchiveReader, create_delta, save_state_dict

work = Path("scratch/deltas")
work.mkdir(parents=True, exist_ok=True)
base = work / "base.tza"
middle = work / "middle.tza"
target = work / "target.tza"
first = work / "first.tza"
second = work / "second.tza"

weight = torch.tensor([[2.0, 3.0]])
history = torch.arange(128, dtype=torch.int64)
save_state_dict({"weight": weight, "history": history}, base)
save_state_dict({"weight": weight + 1, "history": history}, middle)
save_state_dict({"weight": weight + 2}, target)
create_delta(base, middle, first)
create_delta(middle, target, second)

with DeltaArchiveReader(base, [first, second]) as view:
    logical_sha = view.target_sha256
    assert list(view) == ["weight"]
    view.verify()

(work / "target.sha256").write_text(logical_sha + "\n", encoding="ascii")
```

For publishing, calculate the fingerprint in the environment building the
verified target. Carry it through the release configuration independently of
the URLs from which a consumer reads the base and deltas. The next example
uses the locally generated anchor to demonstrate the same reader contract.

## Load an inference module from selected final weights

This path keeps inheritance as a logical overlay. The reader checks the
complete chain of structural manifests and fetches the payload supplying
each selected final tensor. A tensor removed from the final target is absent
from the view. A tensor replaced more than once comes from the last matching
delta. The reader preserves the target's index order and metadata.

```python
from pathlib import Path

import torch

from torcharchive import DeltaArchiveReader

work = Path("scratch/deltas")
target_sha = (work / "target.sha256").read_text(encoding="ascii").strip()
model = torch.nn.Linear(2, 1, bias=False)
with DeltaArchiveReader(
    work / "base.tza",
    [work / "first.tza", work / "second.tza"],
    expected_target_sha256=target_sha,
) as view:
    view.load_into_module(model, names=["weight"])

with torch.inference_mode():
    torch.testing.assert_close(model(torch.ones(1, 2)), torch.tensor([[9.0]]), rtol=0, atol=0)
```

For a regular intermediate archive containing selected final tensors, use
`extract-delta`. The CLI accepts the base and first delta as positional
arguments and additional deltas in order through `--next-delta`. It writes a
new destination only after the complete selection verifies.

```sh
torcharchive extract-delta scratch/deltas/base.tza scratch/deltas/first.tza \
  scratch/deltas/selected.tza weight --next-delta scratch/deltas/second.tza \
  --target-sha256 "$(cat scratch/deltas/target.sha256)"
torcharchive verify scratch/deltas/selected.tza
```

Use a complete `verify()` when the consumer needs evidence of every final
payload. Use `verify` with explicit names to audit only the selected tensors.
In either case, retain the chain manifest checks and the expected target
fingerprint. These checks allow a deployment to explain both the requested
scope and the exact data revision it read.

## Pin each remote input

Each source accepts a local path, an HTTP(S) URL, or an S3 URI. For remote
inputs, keep an immutable URL or versioned object for the base and each delta.
The archive readers validate the recorded remote identity on their subsequent
requests. The final logical fingerprint covers the target shape and content
description across all layers. Use a scratch destination to validate the
newly prepared archive before promoting it into a deployment.

Encrypted inputs use separate base and delta keys when their storage requires
them. When the input keys agree, the CLI carries their key to the output.
For different keys, provide the selected output key file. A regular plaintext
export requires an explicit option. Store key files next to the deployment's
private configuration and keep raw key material outside the report of results.

## Verify a rollout or consolidate a chain

Start with a control run that reconstructs a known final target. Compare the
overlay's selected tensors with that target by name, dtype, shape, and exact
values. When measuring a transport improvement, count the body bytes required
to open all the manifests as well as the encoded payloads read for the
selection. Include a wrong order or wrong target identity in rollout checks.
The reader rejects inconsistent lineage before publishing selected values.

The overlay reader accepts up to eight ordered deltas. Consolidate a growing
chain into a complete verified archive, then build the next delta against
that new base. Use [`apply-delta`](#reconstruct-a-complete-archive)
for each complete reconstruction, or extract all final names with the
anchored overlay when the final ordered chain is already available.

## Reconstruct a complete archive

```sh
torcharchive create-delta base.tza target.tza update.tza
torcharchive apply-delta base.tza update.tza restored.tza
```

The delta carries added or changed payloads and describes the target order,
metadata, shapes, dtypes, and digests. Reconstruction removes any tensor
omitted by the target. It checks the exact base and each staged output tensor
before replacing the destination. A complete `apply-delta` also verifies base
tensors removed or replaced by the delta. In Python, use `create_delta` and
`apply_delta`.

Set `--base-key-file` and `--target-key-file` when creating a delta from
encrypted inputs, or `--base-key-file` and `--delta-key-file` when applying
one. Matching keys or one input key carry to the output by default. When the
keys differ, set `--output-key-file` or explicitly allow `--plaintext-output`.
Use `delta_encryption_keys` in Python for a chain with distinct keys.

## Iterate over final-state tensors

`DeltaArchiveReader.iter_tensors` and `iter_numpy_arrays` yield selected
final-state values in order, one tensor or array at a time. Each value comes
from its supplying base or delta and verifies before it is yielded.
Consecutive selections from the same source share its ordered range reader.
Open the overlay with `expected_target_sha256` in Python or supply
`--target-sha256` on the CLI when a trusted channel provides the expected final
fingerprint.

```sh
torcharchive extract-delta https://storage.example/base.tza \
  s3://example-models/checkpoints/update.tza weights.tza encoder.weight \
  --next-delta latest.tza --target-sha256 "$EXPECTED_CHECKPOINT_SHA256"
```
