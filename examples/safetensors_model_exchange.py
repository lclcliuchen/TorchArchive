"""Exchange a local model's configuration and weights through Safetensors."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    ShardedArchiveReader,
    export_safetensors_index,
    import_safetensors_index,
    save_state_dict,
    split_archive,
)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(173)
    config = {"in_features": 16, "out_features": 8}
    source_model = torch.nn.Linear(**config).eval()
    with TemporaryDirectory(prefix="torcharchive-exchange-") as directory:
        package = Path(directory)
        (package / "config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        source, restored, shards, external = (
            package / name
            for name in (
                "model.tza",
                "restored.tza",
                "model.tzm",
                "model.safetensors.index.json",
            )
        )
        save_state_dict(source_model.state_dict(), source)
        split_archive(source, shards, max_shard_bytes=512)
        with ShardedArchiveReader(shards) as reader:
            export_safetensors_index(
                reader,
                external,
                max_shard_bytes=512,
                metadata={"architecture": "torch.nn.Linear"},
            )

        document = json.loads(external.read_text(encoding="utf-8"))
        weights = {}
        shard_paths = {
            package / name for name in document["weight_map"].values()
        }
        for shard_path in shard_paths:
            with safe_open(shard_path, framework="pt", device="cpu") as reader:
                assert reader.metadata() == {
                    "format": "pt",
                    "architecture": "torch.nn.Linear",
                }
                weights.update(
                    {name: reader.get_tensor(name) for name in reader.keys()}
                )
        assert weights.keys() == source_model.state_dict().keys()
        assert len(shard_paths) == 2
        official = torch.nn.Linear(
            **json.loads((package / "config.json").read_text())
        )
        official.load_state_dict(weights)

        fingerprint = hashlib.sha256(external.read_bytes()).hexdigest()
        import_safetensors_index(
            external, restored, expected_index_sha256=fingerprint
        )
        with ArchiveReader(restored) as archive:
            state = archive.load_state_dict()
        restored_model = torch.nn.Linear(**config).eval()
        restored_model.load_state_dict(state)

        probe = torch.linspace(-1, 1, 32).reshape(2, 16)
        with torch.inference_mode():
            expected = source_model(probe)
            torch.testing.assert_close(
                official(probe), expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                restored_model(probe), expected, rtol=0, atol=0
            )

        bad_index = package / "bad.safetensors.index.json"
        bad_index.write_text(
            json.dumps(
                {
                    **document,
                    "metadata": {**document["metadata"], "total_size": 1},
                }
            ),
            encoding="utf-8",
        )
        incumbent = restored.read_bytes()
        try:
            import_safetensors_index(bad_index, restored)
        except ArchiveError as error:
            assert "total_size disagrees" in str(error)
        else:
            raise AssertionError("an incorrect declared payload size must fail")
        assert restored.read_bytes() == incumbent

        print(
            json.dumps(
                {
                    "tensor_count": len(weights),
                    "safetensors_shard_count": len(shard_paths),
                    "safetensors_payload_bytes": document["metadata"][
                        "total_size"
                    ],
                    "safetensors_index_and_shard_bytes": external.stat().st_size
                    + sum(path.stat().st_size for path in shard_paths),
                    "native_archive_bytes": source.stat().st_size,
                    "official_reader_and_native_reimport_match": True,
                    "invalid_index_preserves_native_destination": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
