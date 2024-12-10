"""Send one checkpoint followed by an application record over an OS pipe."""

import os
import shutil
from contextlib import contextmanager, suppress

FOLLOWING_RECORD = b"next application record"


@contextmanager
def source_pipe(pool, source):
    reader, writer = os.pipe()

    def send():
        with os.fdopen(writer, "wb") as sink, source.open("rb") as file:
            shutil.copyfileobj(file, sink, 1 << 16)
            sink.write(FOLLOWING_RECORD)

    producer = pool.submit(send)
    try:
        with os.fdopen(reader, "rb") as stream:
            yield stream
            assert stream.read(len(FOLLOWING_RECORD)) == FOLLOWING_RECORD
    except BaseException:
        with suppress(BrokenPipeError):
            producer.result()
        raise
    else:
        producer.result()
