"""Publish independent shards from a single pinned native stream."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path

from .archive import (
    ArchiveWriter,
    _check_output_file,
    _repack_output_key,
    _separate_paths,
)
from .archive_index import _open_archive_frame, _select_index_entries
from .format import MAX_INDEX_BYTES
from .shards import (
    _cancel_if_requested,
    _check_split_options,
    _filename,
    _pack,
    _publish_shard_generation,
    _verify_written_shard,
)


def _write_forward_shards(directory, frame, groups, compression, key, cancel):
    preserve = compression == "preserve"
    selected = {info.name for group in groups for info in group}
    pending = iter(enumerate(groups, start=1))
    verified = []
    check_cancel = partial(_cancel_if_requested, cancel)
    writer = path = group = None

    def checked(chunks):
        for chunk in chunks:
            check_cancel()
            yield chunk

    with ExitStack() as output:

        def copy(info, chunks):
            nonlocal writer, path, group
            check_cancel()
            if writer is None:
                number, group = next(pending)
                path = directory / _filename(number, key is not None)
                writer = output.enter_context(
                    ArchiveWriter(
                        path,
                        compression="raw" if preserve else compression,
                        encryption_key=key,
                    )
                )
            if preserve:
                writer._copy_stored_encoding(
                    info, chunks, check_cancel=check_cancel
                )
            else:
                writer.add_bytes(
                    info.name,
                    info.dtype,
                    info.shape,
                    checked(chunks),
                    expected_sha256=info.sha256,
                )
            if info.name == group[-1].name:
                output.close()
                verified.append(_verify_written_shard(path, group, key, cancel))
                writer = None

        visit = frame.visit_stored_tensors if preserve else frame.visit_tensors
        visit(selected, copy, check_cancel=check_cancel)
    return verified


def split_archive_stream(
    stream,
    index,
    manifest,
    *,
    max_shard_bytes,
    expected_index_sha256,
    names=None,
    compression="raw",
    source_encryption_key=None,
    destination_encryption_key=None,
    plaintext_output=False,
    length=None,
    max_archive_bytes=None,
    max_index_bytes=MAX_INDEX_BYTES,
    expected_archive_sha256=None,
    close_stream=False,
    cancel=None,
):
    """Publish verified native shards from one plaintext or encrypted pipe frame.

    The trusted index defines the layout and selected tensors retain source
    wire order. The byte budget counts uncompressed tensor bytes per shard.
    The manifest is published after the complete source frame and all staged
    shards are verified. Encrypted input retains its source key by default.
    """
    manifest, budget = _check_split_options(
        manifest,
        max_shard_bytes,
        compression,
        destination_encryption_key,
        plaintext_output,
        cancel,
    )
    key = _repack_output_key(
        source_encryption_key, destination_encryption_key, plaintext_output
    )
    index = Path(index)
    _separate_paths(index, manifest)
    _check_output_file(stream, manifest)
    with ExitStack() as inputs:
        frame = inputs.enter_context(
            _open_archive_frame(
                stream,
                index,
                expected_index_sha256=expected_index_sha256,
                length=length,
                max_archive_bytes=max_archive_bytes,
                max_index_bytes=max_index_bytes,
                expected_archive_sha256=expected_archive_sha256,
                close_stream=close_stream,
                source_encryption_key=source_encryption_key,
            )
        )
        selected = _select_index_entries(frame._entries, names)
        source_order = (name for name in frame if name in selected)
        groups = _pack(frame, source_order, budget, cancel)

        def write_shards(directory):
            return _write_forward_shards(
                directory, frame, groups, compression, key, cancel
            )

        return _publish_shard_generation(
            manifest,
            budget,
            frame.state_metadata,
            key,
            write_shards,
            inputs.close,
            cancel,
        )
