"""Copy verified byte streams through a bounded ring of pinned CUDA buffers."""

from contextlib import suppress
from dataclasses import dataclass
from operator import index

import torch

from ._ranges import MAX_RANGE_BYTES
from .format import ArchiveError

_MAX_STAGING_BUFFERS = 8


class _TorchCudaCopies:
    def __init__(self):
        self.streams = {}

    @staticmethod
    def allocate():
        return torch.empty(
            MAX_RANGE_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True
        )

    def prepare(self, destination):
        device = destination.device
        stream = self.streams.get(device)
        if stream is None:
            stream = self.streams[device] = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        destination.record_stream(stream)
        return stream

    @staticmethod
    def submit(stream, destination, source):
        with torch.cuda.stream(stream):
            event = torch.cuda.Event()
            destination.copy_(source, non_blocking=True)
            event.record(stream)
        return event

    def finish(self):
        failure = None
        for stream in self.streams.values():
            try:
                stream.synchronize()
            except BaseException as error:
                if failure is None:
                    failure = error
                if isinstance(error, KeyboardInterrupt):
                    with suppress(BaseException):
                        stream.synchronize()
        if failure is not None:
            raise failure


@dataclass(slots=True)
class _Slot:
    tensor: torch.Tensor
    data: memoryview
    event: torch.cuda.Event | None = None


class _CudaStaging:
    def __init__(self, buffers):
        message = f"cuda_staging_buffers must be an integer from 0 to {_MAX_STAGING_BUFFERS}"
        try:
            if isinstance(buffers, bool):
                raise TypeError
            self.limit = index(buffers)
        except TypeError as error:
            raise ValueError(message) from error
        if not 0 <= self.limit <= _MAX_STAGING_BUFFERS:
            raise ValueError(message)
        self._copies = None
        self._slots = []
        self._next_slot = 0

    def enabled_for(self, device):
        return bool(self.limit) and device.type == "cuda"

    def _acquire(self):
        if len(self._slots) < self.limit:
            tensor = self._copies.allocate()
            slot = _Slot(tensor, memoryview(tensor.numpy()))
            self._slots.append(slot)
            return slot
        slot = self._slots[self._next_slot]
        self._next_slot = (self._next_slot + 1) % self.limit
        slot.event.synchronize()
        return slot

    def copy(self, destination, chunks):
        size = destination.numel()
        offset = 0
        stream = None
        for data in chunks:
            end = offset + len(data)
            if end > size or len(data) > MAX_RANGE_BYTES:
                raise ArchiveError("Invalid CUDA staging chunk length")
            if not data:
                continue
            if self._copies is None:
                self._copies = _TorchCudaCopies()
            slot = self._acquire()
            if stream is None:
                stream = self._copies.prepare(destination)
            slot.data[: len(data)] = data
            slot.event = self._copies.submit(
                stream, destination[offset:end], slot.tensor[: len(data)]
            )
            offset = end
        if offset != size:
            raise ArchiveError(
                "CUDA staging bytes do not match the target size"
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self._copies is None:
            return
        try:
            # Synchronize streams even if event recording failed after a copy.
            if exc_type is None:
                self._copies.finish()
            else:
                with suppress(BaseException):
                    self._copies.finish()
        finally:
            self._slots.clear()
