"""Admit a bounded window of independent shards concurrently."""

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, suppress


def visit_prefetched_shards(groups, open_shard, consume, workers):
    """Open and verify shards ahead of the ordered payload consumer."""
    with closing(
        iter_prefetched_shards(groups, open_shard, workers)
    ) as admitted:
        for filename, source, names in admitted:
            consume(filename, source, names)


def iter_prefetched_shards(groups, open_shard, workers):
    """Yield admitted shards in order while retaining a bounded window."""
    groups = iter(groups)
    pending = deque()
    stacks = set()
    cancel = threading.Event()
    pool = ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="torcharchive-shard"
    )

    def admit(stack, filename):
        return stack.enter_context(open_shard(filename, cancel=cancel))

    def fill():
        while len(pending) < workers:
            item = next(groups, None)
            if item is None:
                break
            filename, names = item
            # groupby names are valid only until the iterator advances.
            names = tuple(names)
            stack = ExitStack()
            stacks.add(stack)
            pending.append(
                (filename, names, stack, pool.submit(admit, stack, filename))
            )

    try:
        fill()
        while pending:
            filename, names, stack, ready = pending[0]
            source = ready.result()
            with stack:
                yield filename, source, names
            pending.popleft()
            stacks.remove(stack)
            fill()
    finally:
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)
        # Workers may have finished opening shards that the consumer never used.
        # Close them only after their stack cannot be modified by a worker.
        for stack in stacks:
            with suppress(Exception):
                stack.close()
