"""Resume actual CPU training from model, optimizer, scheduler, and RNG state."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from torcharchive import (
    ArchiveError,
    TorchCheckpointReader,
    save_torch_checkpoint,
)


def _training_objects():
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 64),
        torch.nn.GELU(),
        torch.nn.Dropout(0.25),
        torch.nn.Linear(64, 8),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=0.875
    )
    return model, optimizer, scheduler


def _step(model, optimizer, scheduler, batch):
    inputs, labels = batch
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(inputs), labels)
    loss.backward()
    optimizer.step()
    scheduler.step()
    return loss.item(), optimizer.param_groups[0]["lr"]


def _assert_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_equal(actual[key], value)
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_equal(actual_item, expected_item)
    else:
        assert actual == expected


def main():
    torch.set_num_threads(1)
    torch.manual_seed(118)
    batch_rng = torch.Generator().manual_seed(607)
    batches = [
        (
            torch.randn((5, 64), generator=batch_rng),
            torch.randn((5, 8), generator=batch_rng),
        )
        for _ in range(5)
    ]
    model, optimizer, scheduler = _training_objects()
    checkpoint_step = 2
    for batch in batches[:checkpoint_step]:
        _step(model, optimizer, scheduler, batch)

    with TemporaryDirectory(prefix="torcharchive-training-") as directory:
        checkpoint = Path(directory) / "training.tza"
        model_state = model.state_dict()
        model_bytes = sum(
            value.numel() * value.element_size()
            for value in model_state.values()
        )
        start = perf_counter()
        save_torch_checkpoint(
            {
                "model": model_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": torch.get_rng_state(),
                "step": checkpoint_step,
            },
            checkpoint,
        )
        checkpoint_ms = (perf_counter() - start) * 1000

        with TorchCheckpointReader(
            checkpoint, max_storage_bytes=model_bytes
        ) as reader:
            optimizer_slots = reader.describe(("optimizer", "state")).keys
            assert optimizer_slots == tuple(optimizer.state_dict()["state"])
            model_plan = reader.plan([("model",)])
            assert (
                model_plan.fits_storage_limit
                and model_plan.storage_bytes == model_bytes
            )
            assert not reader.plan().fits_storage_limit
            inference_state = reader.read(("model",))
            _assert_equal(inference_state, model_state)
            try:
                reader.read()
            except ArchiveError as error:
                assert "combined storage byte limit" in str(error)
            else:
                raise AssertionError(
                    "the model-only budget must reject all training state"
                )

        remaining = batches[checkpoint_step:]
        reference = [
            _step(model, optimizer, scheduler, batch) for batch in remaining
        ]
        expected_rng = torch.get_rng_state()
        resumed_model, resumed_optimizer, resumed_scheduler = (
            _training_objects()
        )
        start = perf_counter()
        with TorchCheckpointReader(checkpoint) as reader:
            restored = reader.read()
        restore_ms = (perf_counter() - start) * 1000
        resumed_model.load_state_dict(restored["model"])
        resumed_optimizer.load_state_dict(restored["optimizer"])
        resumed_scheduler.load_state_dict(restored["scheduler"])
        torch.set_rng_state(restored["rng"])
        assert restored["step"] == checkpoint_step
        resumed = [
            _step(resumed_model, resumed_optimizer, resumed_scheduler, batch)
            for batch in batches[restored["step"] :]
        ]
        assert resumed == reference
        assert torch.equal(torch.get_rng_state(), expected_rng)
        _assert_equal(resumed_model.state_dict(), model.state_dict())
        _assert_equal(resumed_optimizer.state_dict(), optimizer.state_dict())
        _assert_equal(resumed_scheduler.state_dict(), scheduler.state_dict())

        print(
            json.dumps(
                {
                    "archive_bytes": checkpoint.stat().st_size,
                    "model_tensor_bytes": model_bytes,
                    "optimizer_state_parameter_ids": optimizer_slots,
                    "save_ms": round(checkpoint_ms, 3),
                    "restore_ms": round(restore_ms, 3),
                    "math_threads": torch.get_num_threads(),
                    "step_at_save": checkpoint_step,
                    "resumed_losses": [loss for loss, _ in resumed],
                    "resumed_learning_rates": [lr for _, lr in resumed],
                    "optimizer_scheduler_model_and_next_loss_match": True,
                    "model_only_read_succeeds_with_tighter_budget": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
