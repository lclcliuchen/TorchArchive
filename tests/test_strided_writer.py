from collections import OrderedDict

import pytest
import torch

from torcharchive import ArchiveReader, save_state_dict
from torcharchive.archive import CHUNK_BYTES


@pytest.mark.parametrize("compression", ["raw", "zlib"])
@pytest.mark.parametrize("workers", [1, 2])
def test_writes_strided_cpu_tensors_without_whole_contiguous_conversion(
    tmp_path, monkeypatch, compression, workers
):
    width = CHUNK_BYTES // 4 + 5
    state = OrderedDict(
        wide=torch.arange(width * 2, dtype=torch.float32).reshape(width, 2).T,
        repeated=torch.tensor([1, 2], dtype=torch.int16).expand(7, 2),
        conjugate=torch.tensor([1 + 2j, -3j]).conj(),
        channels_last=torch.arange(120, dtype=torch.float32)
        .reshape(2, 3, 4, 5)
        .contiguous(memory_format=torch.channels_last),
        empty=torch.empty(3, 0).T,
    )
    explicit = OrderedDict(
        (name, tensor.resolve_conj().contiguous())
        for name, tensor in state.items()
    )
    reference, output = (tmp_path / name for name in ("reference", "bounded"))
    save_state_dict(explicit, reference, compression=compression)
    original = torch.Tensor.contiguous
    requested = []

    def watched(tensor, *args, **kwargs):
        requested.append(tensor.numel() * tensor.element_size())
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", watched)
    save_state_dict(
        state, output, compression=compression, encode_workers=workers
    )
    assert requested and max(requested) == CHUNK_BYTES
    assert output.read_bytes() == reference.read_bytes()
    with ArchiveReader(output) as reader:
        assert all(
            tensor.equal(reader[name]) for name, tensor in explicit.items()
        )


def test_failed_block_conversion_preserves_previous_archive(
    tmp_path, monkeypatch
):
    count = CHUNK_BYTES // 4 + 7
    state = {
        "view": torch.arange(count * 2, dtype=torch.float32).reshape(count, 2).T
    }
    destination = tmp_path / "output"
    destination.write_bytes(b"incumbent")
    contiguous = torch.Tensor.contiguous
    calls = 0

    def failing(tensor, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("later block could not convert")
        return contiguous(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", failing)
    with pytest.raises(RuntimeError, match="later block"):
        save_state_dict(state, destination)
    assert destination.read_bytes() == b"incumbent"
    assert list(tmp_path.iterdir()) == [destination]


def test_mutation_during_strided_copy_aborts_single_writer(
    tmp_path, monkeypatch
):
    from torcharchive import IntegrityError

    width = CHUNK_BYTES // 4 + 7
    view = torch.arange(width * 2, dtype=torch.float32).reshape(width, 2).T
    destination = tmp_path / "output"
    destination.write_bytes(b"incumbent")
    make_contiguous = torch.Tensor.contiguous
    calls = 0

    def change_source(block, *args, **kwargs):
        nonlocal calls
        dense = make_contiguous(block, *args, **kwargs)
        calls += 1
        if calls == 1:
            view[-1, -1] += 1
        return dense

    monkeypatch.setattr(torch.Tensor, "contiguous", change_source)
    with pytest.raises(IntegrityError, match="view.*changed"):
        save_state_dict({"view": view}, destination)
    assert calls > 1
    assert destination.read_bytes() == b"incumbent"
    assert list(tmp_path.iterdir()) == [destination]
