import hashlib
import json
import os
from collections import OrderedDict
from contextlib import closing, nullcontext

import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    save_state_dict,
)
from torcharchive._ranges import MAX_RANGE_BYTES
from torcharchive.cli import main
from torcharchive.format import ENCRYPTED_MAGIC
from torcharchive.rows import TensorRowReader, build_row_index
from test_remote_shards import _endpoint

_aead = pytest.importorskip("torcharchive._aead")
_KEY = bytes(range(32))
_OTHER_KEY = bytes(reversed(_KEY))
_NAME = "sensitive-block-row-table.weight"
_NOTE = "internal numerical fixture metadata"
_COLS = 129
_ROWS = 8421
_RANGE = (3555, 3561)
_PAGE = 4096


def _fixture(folder, *, dtype=torch.int32):
    source, index = folder / "source.tze", folder / "source.rows"
    raw = torch.arange(_ROWS * _COLS, dtype=torch.int32).reshape(_ROWS, _COLS)
    values = (raw % 2).to(torch.bool) if dtype is torch.bool else raw.to(dtype)
    state = OrderedDict([(_NAME, values), ("other", torch.arange(10))])
    state._metadata = {"": {"private_note": _NOTE}}
    save_state_dict(state, source, encryption_key=_KEY)
    anchor = build_row_index(
        source, index, names=_NAME, page_bytes=_PAGE, encryption_key=_KEY
    )
    return source, index, anchor, state


def _bytes(value):
    return value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _changed(data, position):
    return data[:position] + bytes((data[position] ^ 1,)) + data[position + 1 :]


def _flip(path, address):
    with path.open("r+b") as payload:
        payload.seek(address)
        changed = payload.read(1)[0] ^ 1
        payload.seek(address)
        payload.write(bytes((changed,)))


def _physical_block_position(logical, inner=0):
    block = logical // _aead.BLOCK_BYTES
    return (
        _aead.HEADER.size
        + block * (_aead.BLOCK_BYTES + _aead.TAG_BYTES)
        + inner
    )


@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.bfloat16, torch.complex64, torch.bool]
)
def test_bit_exact_encrypted_rows_respect_selection_budget(tmp_path, dtype):
    source, index, anchor, state = _fixture(tmp_path, dtype=dtype)
    expected = state[_NAME][slice(*_RANGE)]
    assert index.read_bytes().startswith(ENCRYPTED_MAGIC)
    assert anchor == hashlib.sha256(index.read_bytes()).hexdigest()
    with ArchiveReader(
        source, encryption_key=_KEY, max_tensor_bytes=expected.nbytes
    ) as archive:
        rows = TensorRowReader(
            archive, index, expected_sha256=anchor, encryption_key=_KEY
        )
        result = rows.read_rows(_NAME, *_RANGE)
        assert (result.shape, result.dtype, _bytes(result)) == (
            expected.shape,
            expected.dtype,
            _bytes(expected),
        )
        assert tuple(rows.read_rows(_NAME, _ROWS, _ROWS).shape) == (0, _COLS)
        with pytest.raises(ArchiveError, match="row selection exceeds"):
            rows.read_rows(_NAME, _RANGE[0], _RANGE[1] + 1)
        with pytest.raises(ArchiveError, match="materialization limit"):
            archive.read(_NAME)
    with ArchiveReader(source, encryption_key=_KEY) as archive:
        assert _bytes(archive.read(_NAME)) == _bytes(state[_NAME])
        assert archive.state_metadata == state._metadata


def test_sidecar_ciphertext_keeps_names_metadata_and_digests_private(tmp_path):
    source, index, anchor, state = _fixture(tmp_path)
    ciphertext = index.read_bytes()
    rows = state[_NAME]
    expected_page = hashlib.sha256(_bytes(rows)[:_PAGE]).digest()
    for needle in (
        _NAME.encode(),
        _NOTE.encode(),
        b"archive_framing_sha256",
        expected_page,
    ):
        assert needle not in ciphertext
        assert needle not in source.read_bytes()
    with (
        index.open("rb") as file,
        closing(_aead.EncryptedReader(file, _KEY)) as decrypted,
    ):
        logical = decrypted.read(1 << 20)
    assert _NAME.encode() in logical and expected_page in logical
    assert b"archive_framing_sha256" in logical
    assert anchor == hashlib.sha256(ciphertext).hexdigest()

    independent = tmp_path / "rebuild.rows"
    other = build_row_index(
        source, independent, names=_NAME, page_bytes=_PAGE, encryption_key=_KEY
    )
    assert other != anchor
    with (
        independent.open("rb") as file,
        closing(_aead.EncryptedReader(file, _KEY)) as reader,
    ):
        assert reader.read(1 << 20) == logical


def test_wrong_source_key_wrong_index_key_and_plaintext_substitution(tmp_path):
    source, index, anchor, state = _fixture(tmp_path)
    previous = index.read_bytes()
    with pytest.raises(IntegrityError, match="authentication failed"):
        build_row_index(source, index, encryption_key=_OTHER_KEY)
    with pytest.raises(ArchiveError, match="matching key"):
        build_row_index(source, index)
    assert index.read_bytes() == previous
    with pytest.raises(IntegrityError, match="authentication failed"):
        ArchiveReader(source, encryption_key=_OTHER_KEY)

    alt_source, alt_index = tmp_path / "other.tze", tmp_path / "other.rows"
    save_state_dict(state, alt_source, encryption_key=_OTHER_KEY)
    alt_hash = build_row_index(
        alt_source, alt_index, names=_NAME, encryption_key=_OTHER_KEY
    )
    clear, clear_index = tmp_path / "clear.tza", tmp_path / "clear.rows"
    save_state_dict(state, clear)
    clear_hash = build_row_index(clear, clear_index, names=_NAME)

    with ArchiveReader(source, encryption_key=_KEY) as archive:
        with pytest.raises(ArchiveError, match="matching key"):
            TensorRowReader(archive, index, expected_sha256=anchor)
        with pytest.raises(
            IntegrityError, match="does not match the opened archive key"
        ):
            TensorRowReader(
                archive,
                index,
                expected_sha256=anchor,
                encryption_key=_OTHER_KEY,
            )
        with pytest.raises(IntegrityError, match="authentication failed"):
            TensorRowReader(
                archive,
                alt_index,
                expected_sha256=alt_hash,
                encryption_key=_KEY,
            )
        with pytest.raises(
            ArchiveError, match="index encryption does not match"
        ):
            TensorRowReader(
                archive,
                clear_index,
                expected_sha256=clear_hash,
                encryption_key=_KEY,
            )
    with ArchiveReader(clear) as archive:
        with pytest.raises(ArchiveError, match="matching key"):
            TensorRowReader(
                archive,
                clear_index,
                expected_sha256=clear_hash,
                encryption_key=_KEY,
            )


def test_reencrypting_identical_logical_layout_invalidates_sidecar(tmp_path):
    source, index, anchor, state = _fixture(tmp_path)
    replacement = tmp_path / "replacement.tze"
    save_state_dict(state, replacement, encryption_key=_KEY)
    with ArchiveReader(source, encryption_key=_KEY) as old:
        first = old.info(_NAME)
        framing = old._file._framing_sha256
    with ArchiveReader(replacement, encryption_key=_KEY) as archive:
        assert archive.info(_NAME) == first
        assert archive._file._framing_sha256 != framing
        with pytest.raises(
            IntegrityError, match="encrypted archive framing identity"
        ):
            TensorRowReader(
                archive, index, expected_sha256=anchor, encryption_key=_KEY
            )
    copied = tmp_path / "copy.tze"
    copied.write_bytes(source.read_bytes())
    with ArchiveReader(copied, encryption_key=_KEY) as archive:
        selected = TensorRowReader(
            archive, index, expected_sha256=anchor, encryption_key=_KEY
        )
        assert _bytes(selected.read_rows(_NAME, 1, 3)) == _bytes(
            state[_NAME][1:3]
        )


@pytest.mark.parametrize("truncate", [False, True])
def test_ciphertext_sidecar_requires_anchor_and_aead_even_when_reanchored(
    tmp_path, truncate
):
    source, index, anchor, _ = _fixture(tmp_path)
    ciphertext = index.read_bytes()
    newer = (
        ciphertext[:-1]
        if truncate
        else _changed(ciphertext, _aead.HEADER.size + 3)
    )
    index.write_bytes(newer)
    with ArchiveReader(source, encryption_key=_KEY) as archive:
        with pytest.raises(IntegrityError, match="trusted anchor"):
            TensorRowReader(
                archive, index, expected_sha256=anchor, encryption_key=_KEY
            )
        with pytest.raises(IntegrityError, match="authentication failed"):
            TensorRowReader(
                archive,
                index,
                expected_sha256=hashlib.sha256(newer).hexdigest(),
                encryption_key=_KEY,
            )


def test_selected_ciphertext_block_corruption_fails_and_build_preserves_sidecar(
    tmp_path,
):
    source, index, anchor, state = _fixture(tmp_path)
    with ArchiveReader(source, encryption_key=_KEY) as archive:
        logical = (
            archive.info(_NAME).offset + _RANGE[0] * state[_NAME][0].nbytes
        )
    # Change a byte outside the requested rows in their authenticated block.
    _flip(source, _physical_block_position(logical, inner=17))
    before = index.read_bytes()
    with ArchiveReader(source, encryption_key=_KEY) as archive:
        rows = TensorRowReader(
            archive, index, expected_sha256=anchor, encryption_key=_KEY
        )
        assert _bytes(rows.read_rows(_NAME, 2, 4)) == _bytes(state[_NAME][2:4])
        with pytest.raises(IntegrityError, match="block authentication failed"):
            rows.read_rows(_NAME, *_RANGE)
    with pytest.raises(IntegrityError, match="block authentication failed"):
        build_row_index(source, index, encryption_key=_KEY)
    assert index.read_bytes() == before
    assert not list(tmp_path.glob(".torcharchive-*"))


def test_local_ciphertext_mutation_after_binding_and_truncation_are_rejected(
    tmp_path,
):
    source, index, anchor, _ = _fixture(tmp_path)
    with ArchiveReader(source, encryption_key=_KEY) as archive:
        bound = TensorRowReader(
            archive, index, expected_sha256=anchor, encryption_key=_KEY
        )
        metadata = source.stat()
        _flip(source, _aead.HEADER.size + _aead.BLOCK_BYTES + 40)
        os.utime(source, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
        with pytest.raises(IntegrityError, match="source changed"):
            bound.read_rows(_NAME, 0, 1)
    source.write_bytes(source.read_bytes()[:-1])
    with pytest.raises(IntegrityError, match="authentication failed"):
        ArchiveReader(source, encryption_key=_KEY)


def test_authenticated_sidecar_still_checks_the_page_table(tmp_path):
    from torcharchive import rows as row_format

    source, index, _, _ = _fixture(tmp_path)
    with (
        index.open("rb") as file,
        closing(_aead.EncryptedReader(file, _KEY)) as reader,
    ):
        data = reader.read(1 << 20)
    magic, width = row_format._HEADER.unpack_from(data)
    split = row_format._HEADER.size + width
    metadata = json.loads(data[row_format._HEADER.size : split])
    metadata["tensors"][0][1] += 1
    document = json.dumps(metadata).encode()
    with index.open("wb") as file:
        writer = _aead.EncryptedWriter(file, _KEY)
        writer.write(row_format._HEADER.pack(magic, len(document)))
        writer.write(document)
        writer.write(data[split:])
        writer.finish()
    anchor = hashlib.sha256(index.read_bytes()).hexdigest()
    with ArchiveReader(source, encryption_key=_KEY) as archive:
        with pytest.raises(ArchiveError, match="Invalid page count"):
            TensorRowReader(
                archive, index, expected_sha256=anchor, encryption_key=_KEY
            )


def test_loopback_truncated_or_altered_encrypted_block_is_never_returned(
    tmp_path,
):
    source, index, anchor, state = _fixture(tmp_path)
    with _endpoint(source, ()) as (origin, paths, objects, faults, _):
        path = paths[0]
        data = objects[path]
        with ArchiveReader(
            origin + path, http=True, encryption_key=_KEY
        ) as archive:
            rows = TensorRowReader(
                archive, index, expected_sha256=anchor, encryption_key=_KEY
            )
            faults[path] = "truncate"
            with pytest.raises(
                ArchiveError, match="range body length|range request failed"
            ):
                rows.read_rows(_NAME, *_RANGE)
            del faults[path]
            info = archive.info(_NAME)
            offset = info.offset + _RANGE[0] * state[_NAME][0].nbytes
            objects[path] = _changed(data, _physical_block_position(offset, 37))
            with pytest.raises(
                IntegrityError, match="block authentication failed"
            ):
                rows.read_rows(_NAME, *_RANGE)
            objects[path] = data
            assert _bytes(rows.read_rows(_NAME, *_RANGE)) == _bytes(
                state[_NAME][slice(*_RANGE)]
            )


@pytest.mark.parametrize("transport", ["http", "s3"])
def test_real_loopback_encrypted_slice_uses_less_transfer_than_full_read(
    tmp_path, transport
):
    source, index, anchor, state = _fixture(tmp_path)
    s3 = transport == "s3"
    if s3:
        boto3 = pytest.importorskip("boto3")
        from botocore.config import Config
    with _endpoint(source, (), s3=s3) as (origin, paths, objects, _, requests):
        if s3:
            client = boto3.client(
                "s3",
                endpoint_url=origin,
                region_name="us-east-1",
                aws_access_key_id="fixture",
                aws_secret_access_key="synthetic-only",
                config=Config(proxies={}, s3={"addressing_style": "path"}),
            )
            location = (
                "s3://private-bucket/checkpoints/source.tze?versionId=version-0"
            )
            options = {"s3": True, "s3_client": client}
        else:
            client = None
            location = origin + paths[0]
            options = {"http": True}
        with closing(client) if s3 else nullcontext():
            with ArchiveReader(
                location, encryption_key=_KEY, **options
            ) as remote:
                rows = TensorRowReader(
                    remote, index, expected_sha256=anchor, encryption_key=_KEY
                )
                boundary = len(requests)
                info = remote.info(_NAME)
                result = rows.read_rows(_NAME, *_RANGE)
            (payload_request,) = requests[boundary:]
            frame_bytes = _aead.BLOCK_BYTES + _aead.TAG_BYTES
            width = state[_NAME][0].nbytes
            first_page = _RANGE[0] * width // _PAGE
            last_page = (_RANGE[1] * width - 1) // _PAGE
            begin = _physical_block_position(info.offset + first_page * _PAGE)
            end = (
                _physical_block_position(
                    info.offset + (last_page + 1) * _PAGE - 1
                )
                + frame_bytes
            )
            assert payload_request[2] == f"bytes={begin}-{end - 1}"
            assert payload_request[4] == end - begin == 2 * frame_bytes
            selected_bytes = sum(row[4] for row in requests)
            already = len(requests)
            with ArchiveReader(
                location, encryption_key=_KEY, **options
            ) as remote:
                complete = remote.load_state_dict()[_NAME]
            full_bytes = sum(row[4] for row in requests[already:])
            assert (
                _bytes(result)
                == _bytes(complete[slice(*_RANGE)])
                == _bytes(state[_NAME][slice(*_RANGE)])
            )
            assert selected_bytes < len(objects[paths[0]]) // 2
            assert full_bytes >= len(objects[paths[0]])
            assert all(row[4] <= MAX_RANGE_BYTES for row in requests[:already])
            assert any(frame_bytes < row[4] for row in requests[already:])
            assert all(row[4] <= MAX_RANGE_BYTES for row in requests[already:])


def test_cli_encrypted_index_and_output_with_failure_preserving_old_slice(
    tmp_path, capsys
):
    source, index, _, state = _fixture(tmp_path)
    key_path, wrong_key, output = (
        tmp_path / "fixture.key",
        tmp_path / "other.key",
        tmp_path / "slice.tze",
    )
    key_path.write_bytes(_KEY)
    wrong_key.write_bytes(_OTHER_KEY)
    main(
        [
            "build-row-index",
            str(source),
            str(index),
            _NAME,
            "--page-bytes",
            str(_PAGE),
            "--key-file",
            str(key_path),
        ]
    )
    anchor = json.loads(capsys.readouterr().out)["sha256"]
    assert anchor == hashlib.sha256(index.read_bytes()).hexdigest()
    command = [
        "read-rows",
        str(source),
        str(index),
        _NAME,
        "3",
        "5",
        str(output),
        "--index-sha256",
        anchor,
    ]
    main([*command, "--key-file", str(key_path)])
    before = output.read_bytes()
    assert before.startswith(ENCRYPTED_MAGIC) and _NAME.encode() not in before
    with ArchiveReader(output, encryption_key=_KEY) as archive:
        assert _bytes(archive.read(_NAME)) == _bytes(state[_NAME][3:5])
    with pytest.raises(SystemExit) as wrong:
        main([*command, "--key-file", str(wrong_key)])
    assert (
        wrong.value.code == 1
        and "authentication failed" in capsys.readouterr().err
    )
    assert output.read_bytes() == before


@pytest.mark.parametrize("warm", [False, True])
def test_sparse_encrypted_http_coalesces_complete_authentication_frames(
    tmp_path, warm
):
    source, index = tmp_path / "weights.tze", tmp_path / "weights.rows"
    value = torch.arange(5200 * 64).reshape(5200, 64)
    name = "embedding"
    selected = (5199, 3100, 20, 1090, 580, 20)
    save_state_dict({name: value}, source, encryption_key=_KEY)
    anchor = build_row_index(
        source, index, encryption_key=_KEY, page_bytes=4096
    )
    header_size = _aead.HEADER.size
    frame_size = _aead.BLOCK_BYTES + _aead.TAG_BYTES
    with _endpoint(source, ()) as (endpoint, paths, objects, _, requests):
        with ArchiveReader(
            endpoint + paths[0], http=True, encryption_key=_KEY
        ) as reader:
            rows = TensorRowReader(
                reader, index, expected_sha256=anchor, encryption_key=_KEY
            )
            if warm:
                assert rows.read_rows(name, 20, 21).equal(value[20:21])
            requests.clear()
            assert rows.gather_rows(name, selected).equal(value[list(selected)])
            assert [item[2] for item in requests] == [
                f"bytes={header_size + frame_size * int(warm)}-{header_size + 3 * frame_size - 1}",
                f"bytes={header_size + 6 * frame_size}-{header_size + 7 * frame_size - 1}",
                f"bytes={header_size + 10 * frame_size}-{len(objects[paths[0]]) - _aead.FOOTER_BYTES - 1}",
            ]
            assert all(item[3] is not None for item in requests)

            original = objects[paths[0]]
            objects[paths[0]] = _changed(
                original, header_size + 6 * frame_size + 10
            )
            with pytest.raises(IntegrityError, match="block authentication"):
                rows.gather_rows(name, selected)
            objects[paths[0]] = original
            assert rows.gather_rows(name, selected).equal(value[list(selected)])


@pytest.mark.parametrize("stream_name", ["iter_tensors", "iter_numpy_arrays"])
def test_encrypted_remote_stream_batches_frames_and_preserves_requested_order(
    tmp_path, stream_name
):
    from torcharchive.format import HEADER

    source = tmp_path / "batch.tze"
    frame = _aead.BLOCK_BYTES
    values = {
        "first": torch.arange(frame - HEADER.size, dtype=torch.uint8),
        "second": torch.arange(frame * 2, dtype=torch.uint8) + 1,
        "third": torch.arange(frame, dtype=torch.uint8) + 11,
        "unused": torch.zeros(frame, dtype=torch.uint8),
    }
    save_state_dict(values, source, encryption_key=_KEY)
    header_size = _aead.HEADER.size
    frame_size = frame + _aead.TAG_BYTES
    with _endpoint(source, ()) as (origin, paths, _, _, requests):
        with ArchiveReader(
            origin + paths[0], http=True, encryption_key=_KEY
        ) as archive:
            requested = ("third", "first", "second")
            stream = getattr(archive, stream_name)
            requests.clear()
            result = dict(stream(requested, prefetch_workers=1))
            assert list(result) == list(requested)
            for name, data in result.items():
                assert torch.as_tensor(data).equal(values[name])
            assert [item[2] for item in requests] == [
                f"bytes={header_size + 3 * frame_size}-{header_size + 4 * frame_size - 1}",
                f"bytes={header_size}-{header_size + 3 * frame_size - 1}",
            ]
            assert all(item[3] is not None for item in requests)


def test_encrypted_stream_releases_merged_window_after_bad_late_frame(tmp_path):
    from torcharchive.format import HEADER

    source = tmp_path / "checkpoint.tze"
    frame = _aead.BLOCK_BYTES
    values = {
        "first": torch.arange(frame - HEADER.size, dtype=torch.uint8),
        "second": torch.arange(frame * 2, dtype=torch.uint8) + 2,
    }
    save_state_dict(values, source, encryption_key=_KEY)
    with _endpoint(source, ()) as (origin, paths, objects, _, _):
        with ArchiveReader(
            origin + paths[0], http=True, encryption_key=_KEY
        ) as archive:
            previous = objects[paths[0]]
            objects[paths[0]] = _changed(
                previous, _physical_block_position(2 * frame, 11)
            )
            with closing(archive.iter_tensors(prefetch_workers=1)) as stream:
                name, first = next(stream)
                assert name == "first" and first.equal(values[name])
                with pytest.raises(
                    IntegrityError, match="block authentication"
                ):
                    next(stream)
            assert not archive._tensor_streams
            objects[paths[0]] = previous
            result = dict(archive.iter_tensors(prefetch_workers=1))
            assert all(
                value.equal(values[name]) for name, value in result.items()
            )


@pytest.mark.parametrize("operation", ["load", "verify", "hydrate"])
def test_encrypted_remote_model_workflows_coalesce_ciphertext(
    tmp_path, operation
):
    from torcharchive.format import HEADER

    class Checkpoint(torch.nn.Module):
        def __init__(self, *, device="cpu"):
            super().__init__()
            frame = _aead.BLOCK_BYTES
            self.register_buffer(
                "first",
                torch.arange(
                    frame - HEADER.size, dtype=torch.uint8, device=device
                ),
            )
            self.register_buffer(
                "second",
                torch.arange(frame * 2, dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "third", torch.arange(frame, dtype=torch.uint8, device=device)
            )

    source = tmp_path / "model.tze"
    expected = Checkpoint().state_dict()
    save_state_dict(expected, source, encryption_key=_KEY)
    header_size = _aead.HEADER.size
    frame_size = _aead.BLOCK_BYTES + _aead.TAG_BYTES
    with _endpoint(source, ()) as (origin, paths, _, _, requests):
        with ArchiveReader(
            origin + paths[0], http=True, encryption_key=_KEY
        ) as archive:
            requests.clear()
            if operation == "load":
                actual = archive.load_state_dict()
            elif operation == "verify":
                archive.verify()
                actual = None
            else:
                target = Checkpoint(device="meta")
                archive.hydrate_module(target)
                actual = target.state_dict()
            if actual is not None:
                assert actual.keys() == expected.keys()
                assert all(
                    value.equal(expected[name])
                    for name, value in actual.items()
                )
            assert [item[2] for item in requests] == [
                f"bytes={header_size}-{header_size + 3 * frame_size - 1}",
                f"bytes={header_size + 3 * frame_size}-{header_size + 4 * frame_size - 1}",
            ]
            assert archive._active_payload_read is None
