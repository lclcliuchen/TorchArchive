"""Measure a selective training-checkpoint read over real local HTTP ranges."""

import hashlib
import json
import re
import threading
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from torcharchive import (
    TorchCheckpointReader,
    extract_torch_checkpoint,
    save_torch_checkpoint,
)

MAX_RANGE_BYTES = 1 << 20


@contextmanager
def _serve_archive(path):
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    etag = f'"{digest.hexdigest()}"'
    body_sizes = []
    lock = threading.Lock()

    class RangeHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            span = re.fullmatch(
                r"bytes=([0-9]{1,19})-([0-9]{1,19})",
                self.headers.get("Range", ""),
            )
            if self.path != "/training.tza":
                self.send_error(404)
                return
            if self.headers.get("If-Match") not in (None, etag):
                self.send_error(412)
                return
            if span is None:
                self.send_error(416)
                return
            start, end = map(int, span.groups())
            length = end - start + 1
            if not (0 <= start <= end < size and length <= MAX_RANGE_BYTES):
                self.send_error(416)
                return
            with path.open("rb") as file:
                file.seek(start)
                data = file.read(length)
            if len(data) != length:
                self.send_error(500)
                return
            with lock:
                body_sizes.append(length)
            self.send_response(206)
            self.send_header("ETag", etag)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/training.tza", body_sizes
        finally:
            server.shutdown()
            thread.join()


def _traffic(body_sizes, starting_at=0):
    ranges = body_sizes[starting_at:]
    return {"requests": len(ranges), "body_bytes": sum(ranges)}


def main():
    torch.set_num_threads(1)
    torch.manual_seed(922)
    model = torch.nn.Linear(32, 16)
    model_state = model.state_dict()
    selected = [("model",), ("weight_view",)]
    budget = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model_state.values()
    )

    with TemporaryDirectory(prefix="torcharchive-http-") as directory:
        path = Path(directory) / "training.tza"
        save_torch_checkpoint(
            {
                "model": model_state,
                "weight_view": model_state["weight"][:, ::2],
                "optimizer": {"history": torch.zeros(262144)},
            },
            path,
        )
        with _serve_archive(path) as (url, body_sizes):
            with TorchCheckpointReader(
                url, http=True, max_storage_bytes=budget
            ) as reader:
                open_traffic = _traffic(body_sizes)
                start = len(body_sizes)
                plan = reader.plan(selected)
                planned_traffic = _traffic(body_sizes, start)
                assert planned_traffic == {"requests": 0, "body_bytes": 0}
                assert plan.fits_storage_limit and plan.storage_bytes == budget

                selected_state, view = reader.read_many(selected)
                selected_traffic = _traffic(body_sizes, start)
                assert (
                    selected_traffic["body_bytes"] == plan.stored_payload_bytes
                )
                assert (
                    view.untyped_storage().data_ptr()
                    == selected_state["weight"].untyped_storage().data_ptr()
                )
                torch.testing.assert_close(
                    view, model_state["weight"][:, ::2], rtol=0, atol=0
                )

                start = len(body_sizes)
                checked = reader.verify()
                full_traffic = _traffic(body_sizes, start)
                assert not checked.fits_storage_limit
                assert (
                    full_traffic["body_bytes"] == checked.stored_payload_bytes
                )
                assert (
                    selected_traffic["body_bytes"] < full_traffic["body_bytes"]
                )
            projection = path.with_name("inference.tza")
            start = len(body_sizes)
            extract_torch_checkpoint(url, projection, http=True, paths=selected)
            projection_traffic = _traffic(body_sizes, start)
            assert projection_traffic == {
                "requests": open_traffic["requests"]
                + selected_traffic["requests"],
                "body_bytes": open_traffic["body_bytes"]
                + plan.stored_payload_bytes,
            }
            assert max(body_sizes) <= MAX_RANGE_BYTES

        with TorchCheckpointReader(
            projection, max_storage_bytes=budget
        ) as reader:
            projected_state, projected_view = reader.read()
            assert (
                projected_view.untyped_storage().data_ptr()
                == projected_state["weight"].untyped_storage().data_ptr()
            )
            torch.testing.assert_close(projected_view, view, rtol=0, atol=0)

        decoded = torch.nn.Linear(32, 16)
        decoded.load_state_dict(projected_state)
        probe = torch.arange(32, dtype=torch.float32).reshape(1, 32) / 31
        with torch.inference_mode():
            torch.testing.assert_close(
                decoded(probe), model(probe), rtol=0, atol=0
            )

        print(
            json.dumps(
                {
                    "archive_bytes": path.stat().st_size,
                    "index_open": open_traffic,
                    "selection_plan": asdict(plan),
                    "plan_traffic": planned_traffic,
                    "selection_read": selected_traffic,
                    "full_verification": full_traffic,
                    "native_projection": projection_traffic,
                    "native_projected_archive_bytes": projection.stat().st_size,
                    "largest_response_body_bytes": max(body_sizes),
                    "math_threads": torch.get_num_threads(),
                    "shared_view_and_model_output_match": True,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
