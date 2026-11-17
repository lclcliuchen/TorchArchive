"""Stage independent verified tensor streams in model load order."""

from ._ordered_payloads import check_worker_count, visit_ordered_payloads


def check_decode_workers(workers):
    return check_worker_count(workers, "decode_workers")


def visit_decoded_payloads(names, open_chunks, visit, workers):
    visit_ordered_payloads(
        names, open_chunks, visit, workers, thread_prefix="torcharchive-decode"
    )
