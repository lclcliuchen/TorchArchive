"""Map verified weights directly from a partial Safetensors cache."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from tensorizer import (
    map_safetensors_index_state_dict,
    map_safetensors_state_dict,
)


def wire_header_sha256(path):
    with path.open("rb") as source:
        prefix = source.read(8)
        size = int.from_bytes(prefix, "little")
        return hashlib.sha256(prefix + source.read(size)).hexdigest()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(38)
    model = torch.nn.Linear(12, 4)
    expected = model.state_dict()
    weights = {
        name: value.detach().contiguous() for name, value in expected.items()
    }
    digests = {
        name: hashlib.sha256(
            tensor.reshape(-1).view(torch.uint8).numpy()
        ).hexdigest()
        for name, tensor in weights.items()
    }
    batch = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    prediction = model(batch).detach()

    with TemporaryDirectory(
        prefix="tensorizer-mapped-safetensors-"
    ) as directory:
        directory = Path(directory)
        single = directory / "model.safetensors"
        save_file(weights, single, metadata={"format": "pt"})
        ordinary = map_safetensors_state_dict(
            single,
            expected_header_sha256=wire_header_sha256(single),
            tensor_sha256=digests,
            names=("weight", "bias"),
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
        headers = {
            member: wire_header_sha256(directory / member)
            for member in members.values()
        }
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
        mapped = map_safetensors_index_state_dict(
            index,
            expected_index_sha256=hashlib.sha256(
                index.read_bytes()
            ).hexdigest(),
            shard_header_sha256=headers,
            tensor_sha256=digests,
            names=("bias", "weight"),
            max_shard_mapping_bytes=65536,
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
