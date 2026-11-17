import hashlib
from contextlib import contextmanager

import pytest
import torch

from torcharchive import (
    ArchiveReader,
    IntegrityError,
    ShardedArchiveReader,
    TensorSelection,
    compose_archive,
    save_state_dict,
    split_archive,
)


def _fixtures(folder):
    reference = torch.nn.Linear(4, 2)
    with torch.no_grad():
        reference.weight.copy_(torch.arange(8).reshape(2, 4) / 3)
        reference.bias.copy_(torch.tensor([-2.0, 1.25]))
    first, second, manifest = [
        folder / name for name in ("first.tza", "second.tza", "second.tzm")
    ]
    save_state_dict(
        {
            "old.weight": reference.weight,
            "unused": torch.ones(96, dtype=torch.uint8),
        },
        first,
    )
    save_state_dict(
        {"old.bias": reference.bias, "tag": torch.arange(2)}, second
    )
    split_archive(second, manifest, max_shard_bytes=24)
    return reference, first, second, manifest


def test_composition_renames_from_separate_sources_and_is_reproducible(
    tmp_path, monkeypatch
):
    reference, first, _, manifest = _fixtures(tmp_path)
    # A deliberately damaged unused payload must not be checked by selective composition.
    with ArchiveReader(first) as source:
        unused_offset = source.info("unused").offset
    with first.open("r+b") as source:
        source.seek(unused_offset)
        source.write(b"\x00")
    targets = [tmp_path / "model-a.tza", tmp_path / "model-b.tza"]
    with (
        ArchiveReader(first, max_tensor_bytes=1) as base,
        ShardedArchiveReader(manifest) as heads,
    ):
        opened = []
        original = heads._open

        @contextmanager
        def tracked(filename):
            opened.append(filename)
            with original(filename) as reader:
                yield reader

        monkeypatch.setattr(heads, "_open", tracked)
        expected_sha = hashlib.sha256(
            reference.bias.detach().numpy().tobytes()
        ).hexdigest()
        selections = [
            TensorSelection("heads", "old.bias", "bias", expected_sha.upper()),
            TensorSelection("heads", "tag", "ignored-by-model"),
            TensorSelection("base", "old.weight", "weight"),
        ]
        for target in targets:
            assert (
                compose_archive(
                    target,
                    {"base": base, "heads": heads},
                    selections,
                    state_metadata={"": {"version": 1, "shape": (4, 2)}},
                    compression="zlib",
                )
                == target
            )
        assert opened == [heads.info("old.bias").shard] * 2
        assert base.info("old.weight").shape == (2, 4)
    assert targets[0].read_bytes() == targets[1].read_bytes()
    with ArchiveReader(targets[0]) as output:
        assert list(output) == ["bias", "ignored-by-model", "weight"]
        assert output.state_metadata == {"": {"version": 1, "shape": [4, 2]}}
        model = torch.nn.Linear(4, 2)
        model.load_state_dict(output.load_state_dict(["weight", "bias"]))
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 7
    assert torch.equal(model(x), reference(x))


@pytest.mark.parametrize(
    "problem", ["duplicate", "fingerprint", "source-alias"]
)
def test_composition_rejects_bad_plans_before_reading_payloads(
    tmp_path, monkeypatch, problem
):
    _, first, _, _ = _fixtures(tmp_path)
    output = tmp_path / "prior.tza"
    output.write_bytes(b"prior")
    select = TensorSelection("base", "old.weight", "new.weight")
    with ArchiveReader(first) as base:
        sizes = sum(base.info(name).nbytes for name in base)

        def unexpected(*args, **kwargs):
            raise AssertionError(
                f"unexpected I/O with {sizes} bytes of input data"
            )

        monkeypatch.setattr(base, "iter_bytes", unexpected)
        options = {
            "duplicate": (
                output,
                [select, select],
                "Duplicate composed tensor",
            ),
            "fingerprint": (
                output,
                [TensorSelection("base", "old.weight", "new.weight", "0" * 64)],
                "trusted SHA-256",
            ),
            "source-alias": (first, [select], "separate files"),
        }
        destination, selections, message = options[problem]
        with pytest.raises(ValueError, match=message):
            compose_archive(destination, {"base": base}, selections)
    assert output.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".torcharchive-compose-*"))


def test_late_source_corruption_keeps_previous_composition(tmp_path):
    _, first, _, manifest = _fixtures(tmp_path)
    output = tmp_path / "model.tza"
    output.write_bytes(b"prior")
    with ShardedArchiveReader(manifest) as heads:
        file = heads.shard_files[0]
        contents = file.read_bytes()
        file.write_bytes(contents[:-1] + bytes((contents[-1] ^ 1,)))
        with (
            ArchiveReader(first) as base,
            pytest.raises(IntegrityError, match="SHA-256"),
        ):
            compose_archive(
                output,
                {"base": base, "heads": heads},
                [
                    TensorSelection("base", "old.weight", "weight"),
                    TensorSelection("heads", "old.bias", "bias"),
                ],
            )
    assert output.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".torcharchive-compose-*"))


def test_composition_reads_back_output_before_publication(
    tmp_path, monkeypatch
):
    from torcharchive import compose

    _, first, _, _ = _fixtures(tmp_path)
    output = tmp_path / "model.tza"
    output.write_bytes(b"prior")
    prior_check = compose._verify_merge

    def corrupt(staged, *args, **kwargs):
        with staged.open("r+b") as stream:
            stream.seek(12)
            byte = stream.read(1)
            stream.seek(12)
            stream.write(bytes((byte[0] ^ 1,)))
        return prior_check(staged, *args, **kwargs)

    monkeypatch.setattr(compose, "_verify_merge", corrupt)
    with (
        ArchiveReader(first) as base,
        pytest.raises(IntegrityError, match="SHA-256"),
    ):
        compose_archive(
            output,
            {"base": base},
            [TensorSelection("base", "old.weight", "weight")],
        )
    assert output.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".torcharchive-compose-*"))


def test_encrypted_composition_needs_deliberate_output_policy(tmp_path):
    pytest.importorskip("cryptography")
    source, output = tmp_path / "protected.tze", tmp_path / "output.tze"
    old_key, new_key = bytes(range(32)), bytes(range(1, 33))
    expected = torch.tensor([3.0, -9.0])
    save_state_dict({"secret": expected}, source, encryption_key=old_key)
    selections = [TensorSelection("a", "secret", "value")]
    with ArchiveReader(source, encryption_key=old_key) as reader:
        with pytest.raises(ValueError, match="output encryption key"):
            compose_archive(output, {"a": reader}, selections)
        assert not output.exists()
        compose_archive(
            output, {"a": reader}, selections, encryption_key=new_key
        )
    with ArchiveReader(output, encryption_key=new_key) as reader:
        assert torch.equal(reader.read("value"), expected)
