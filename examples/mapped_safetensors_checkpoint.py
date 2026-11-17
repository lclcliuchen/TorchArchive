"""Map verified weights directly from a partial Safetensors cache."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from torcharchive import (
    fingerprint_safetensors,
    fingerprint_safetensors_index,
    map_safetensors_index_state_dict,
    map_safetensors_state_dict,
)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(38)
    model = torch.nn.Linear(12, 4)
    expected = model.state_dict()
    weights = {
        name: value.detach().contiguous() for name, value in expected.items()
    }
    batch = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    prediction = model(batch).detach()

    with TemporaryDirectory(
        prefix="torcharchive-mapped-safetensors-"
    ) as directory:
        directory = Path(directory)
        single = directory / "model.safetensors"
        save_file(weights, single, metadata={"format": "pt"})
        known_file = fingerprint_safetensors(single, names=("weight", "bias"))
        ordinary = map_safetensors_state_dict(
            single, names=("weight", "bias"), **known_file
        )
        assert all(
            ordinary[name].equal(value) for name, value in expected.items()
        )

        members = {name: f"{name}.safetensors" for name in weights}
        for name, member in members.items():
            save_file(
                {name: weights[name]},
                directory / member,
                metadata={"format": "pt"},
            )
        index = directory / "model.safetensors.index.json"
        index.write_text(
            json.dumps(
                {
                    "weight_map": {
                        **members,
                        "unavailable": "uncached.safetensors",
                    },
                    "metadata": {
                        "total_size": sum(
                            tensor.nbytes for tensor in weights.values()
                        )
                        + 4096
                    },
                }
            ),
            encoding="utf-8",
        )
        known_index = fingerprint_safetensors_index(
            index, names=("bias", "weight")
        )
        mapped = map_safetensors_index_state_dict(
            index,
            names=("bias", "weight"),
            max_shard_mapping_bytes=65536,
            **known_index,
        )
        restored = torch.nn.Linear(12, 4, device="meta")
        restored.load_state_dict(mapped, assign=True)
        assert restored(batch).detach().equal(prediction)
        assert restored.weight.data_ptr() == mapped["weight"].data_ptr()

        pristine = (directory / members["weight"]).read_bytes()
        mapped["weight"].fill_(3)
        assert (directory / members["weight"]).read_bytes() == pristine
        del restored, mapped, ordinary
        print(
            json.dumps(
                {
                    "selected_shards": len(members),
                    "uncached_shards_opened": 0,
                    "single_file_values_equal": True,
                    "mapped_cpu_predictions_equal": True,
                    "private_updates_leave_file_unchanged": True,
                    "math_threads": torch.get_num_threads(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
