"""Save a tied CPU model, restore it, and recover from a damaged copy."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from torcharchive import ArchiveReader, IntegrityError, save_state_dict


class TiedProjection(torch.nn.Module):
    def __init__(self, *, device="cpu"):
        super().__init__()
        self.encoder = torch.nn.Linear(96, 96, bias=False, device=device)
        self.head = torch.nn.Linear(96, 96, bias=False, device=device)
        self.head.weight = self.encoder.weight
        self.register_buffer("offset", torch.zeros(96, device=device))

    def forward(self, inputs):
        return self.head(torch.tanh(self.encoder(inputs))) + self.offset


def _damage_payload(source, damaged, offset):
    shutil.copyfile(source, damaged)
    with damaged.open("r+b") as output:
        output.seek(offset)
        value = output.read(1)
        assert len(value) == 1
        output.seek(offset)
        output.write(bytes((value[0] ^ 1,)))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(471)
    model = TiedProjection().eval()
    probe = torch.linspace(-1, 1, 3 * 96).reshape(3, 96)
    initialized = TiedProjection().eval()
    original_parameter = initialized.encoder.weight
    deferred = TiedProjection(device="meta").eval()

    with TemporaryDirectory(prefix="torcharchive-model-") as directory:
        source = Path(directory) / "model.tza"
        damaged = source.with_name("damaged.tza")
        started = perf_counter()
        save_state_dict(model.state_dict(), source)
        saved_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        with ArchiveReader(source, max_tensor_bytes=1 << 20) as archive:
            archive.restore_module(initialized)
            payload_bytes = sum(
                archive.info(name).stored_nbytes for name in archive
            )
            damaged_offset = archive.info("head.weight").offset
        restore_ms = (perf_counter() - started) * 1000
        assert (
            initialized.encoder.weight
            is initialized.head.weight
            is original_parameter
        )

        with ArchiveReader(source) as archive:
            archive.hydrate_module(deferred, device="cpu")
            assert archive.verify_module(deferred).matches
        assert deferred.encoder.weight is deferred.head.weight

        with torch.inference_mode():
            expected = model(probe)
            torch.testing.assert_close(
                initialized(probe), expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                deferred(probe), expected, rtol=0, atol=0
            )

        _damage_payload(source, damaged, damaged_offset)
        recovered = TiedProjection().eval()
        preserved = {
            name: value.clone()
            for name, value in recovered.state_dict().items()
        }
        before = recovered.encoder.weight
        with ArchiveReader(damaged) as archive:
            try:
                archive.load_into_module(recovered)
            except IntegrityError as error:
                assert "head.weight" in str(error)
            else:
                raise AssertionError(
                    "a changed tensor byte must fail checksum verification"
                )
        assert recovered.encoder.weight is recovered.head.weight is before
        for name, value in recovered.state_dict().items():
            torch.testing.assert_close(value, preserved[name], rtol=0, atol=0)
        with ArchiveReader(source) as archive:
            archive.load_into_module(recovered)
        with torch.inference_mode():
            torch.testing.assert_close(
                recovered(probe), expected, rtol=0, atol=0
            )

        print(
            json.dumps(
                {
                    "archive_bytes": source.stat().st_size,
                    "stored_payload_bytes": payload_bytes,
                    "save_ms": round(saved_ms, 3),
                    "cpu_restore_ms": round(restore_ms, 3),
                    "math_threads": torch.get_num_threads(),
                    "tied_parameters_preserved": True,
                    "inference_matches": True,
                    "failed_restore_preserves_state_and_healthy_retry_succeeds": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
