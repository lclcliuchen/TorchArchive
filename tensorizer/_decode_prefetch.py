"""Stage independent verified tensor streams in model load order."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from operator import index
from threading import Condition

from ._ranges import MAX_RANGE_BYTES
from .format import ArchiveError

_MAX_DECODE_WORKERS = 4


def check_decode_workers(workers):
    message = (
        f"decode_workers must be an integer from 1 to {_MAX_DECODE_WORKERS}"
    )
    try:
        if isinstance(workers, bool):
            raise TypeError
        workers = index(workers)
    except TypeError as error:
        raise ValueError(message) from error
    if not 1 <= workers <= _MAX_DECODE_WORKERS:
        raise ValueError(message)
    return workers


@dataclass(slots=True)
class _TensorDecode:
    name: str
    chunk: bytes | None = None
    done: bool = False
    future: Future | None = None


def visit_decoded_payloads(names, open_chunks, visit, workers):
    names = iter(names)
    available = Condition()
    cancelled = False

    def decode(task):
        try:
            with closing(open_chunks(task.name)) as chunks:
                while True:
                    with available:
                        available.wait_for(
                            lambda: cancelled or task.chunk is None
                        )
                        if cancelled:
                            return
                    chunk = next(chunks, None)
                    if chunk is None:
                        return
                    if not 0 < len(chunk) <= MAX_RANGE_BYTES:
                        raise ArchiveError(
                            "Invalid decoded prefetch chunk length"
                        )
                    with available:
                        if cancelled:
                            return
                        task.chunk = chunk
                        available.notify_all()
        finally:
            with available:
                task.done = True
                available.notify_all()

    def payload(task):
        while True:
            with available:
                available.wait_for(lambda: task.done or task.chunk is not None)
                chunk, task.chunk = task.chunk, None
                available.notify_all()
            if chunk is None:
                task.future.result()
                return
            yield chunk

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="tensorizer-decode"
    ) as executor:

        def submit(name):
            task = _TensorDecode(name)
            task.future = executor.submit(decode, task)
            return task

        try:
            pending = deque(submit(name) for name in islice(names, workers))
            while pending:
                task = pending.popleft()
                with closing(payload(task)) as chunks:
                    visit(task.name, chunks)
                    # Complete verification even when the consumer needs no value.
                    for _ in chunks:
                        pass
                name = next(names, None)
                if name is not None:
                    pending.append(submit(name))
        finally:
            with available:
                cancelled = True
                available.notify_all()
