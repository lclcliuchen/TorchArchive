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
