"""Hand bounded payload chunks from worker threads to an ordered consumer."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from operator import index
from threading import Condition

from ._ranges import MAX_RANGE_BYTES
from .format import ArchiveError

_MAX_WORKERS = 4


def check_worker_count(workers, option):
    message = f"{option} must be an integer from 1 to {_MAX_WORKERS}"
    try:
        if isinstance(workers, bool):
            raise TypeError
        workers = index(workers)
    except TypeError as error:
        raise ValueError(message) from error
    if not 1 <= workers <= _MAX_WORKERS:
        raise ValueError(message)
    return workers


@dataclass(slots=True)
class _PayloadTask:
    item: object
    chunk: bytes | None = None
    done: bool = False
    future: Future | None = None


def visit_ordered_payloads(
    items, open_chunks, visit, workers, *, thread_prefix
):
    items = iter(items)
    available = Condition()
    cancelled = False

    def produce(task):
        try:
            with closing(open_chunks(task.item)) as chunks:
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
                            "Invalid parallel payload chunk length"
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
                future, task.future = task.future, None
                future.result()
                return
            yield chunk

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix=thread_prefix
    ) as executor:

        def submit(item):
            task = _PayloadTask(item)
            task.future = executor.submit(produce, task)
            return task

        try:
            pending = deque(submit(item) for item in islice(items, workers))
            while pending:
                task = pending.popleft()
                with closing(payload(task)) as chunks:
                    visit(task.item, chunks)
                    # Observe the producer's final verification or error.
                    for _ in chunks:
                        pass
                item = next(items, None)
                if item is not None:
                    pending.append(submit(item))
        finally:
            with available:
                cancelled = True
                available.notify_all()
