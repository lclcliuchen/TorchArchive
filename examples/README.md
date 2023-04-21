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
model values, and optimizer state as the uninterrupted path. It also reads the model alone
under a byte budget that rejects the full training state.

## Measure lazy training-state loading

```sh
python examples/measure_lazy_checkpoint.py
```

The script serves a generated checkpoint through a loopback HTTP range server.
It compares index traffic, a plan that fetches zero additional bytes, a model
selection whose related view shares its backing storage, and complete
streaming verification. The model runs under a byte budget that excludes the
larger optimizer buffer. The script counts response bodies, including any
opened index ranges, and compares an actual forward pass after the selected
load.
