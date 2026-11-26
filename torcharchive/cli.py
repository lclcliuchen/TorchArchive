"""Pack, inspect, and verify tensor archives."""

import argparse
import json
import os
import pickle
import secrets
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch

from ._http import DEFAULT_HTTP_TIMEOUT
from ._ranges import MAX_RANGE_BYTES, _check_range_retries
from ._s3_publish import (
    DEFAULT_MULTIPART_THRESHOLD,
    DEFAULT_PART_SIZE,
    publish_s3_archive,
)
from ._version import __version__
from .archive import (
    CHUNK_BYTES,
    DEFAULT_MAX_TENSOR_BYTES,
    ArchiveReader,
    _AtomicFile,
    _check_output_file,
    _separate_paths,
    _write,
    publish_redis_archive,
    repack_archive,
    save_state_dict,
    save_state_dict_to_stream,
)
from .compare import compare_archives
from .format import CODECS, KEY_BYTES, MAX_INDEX_BYTES, _no_duplicate_fields
from .sharded_compare import compare_sharded_archives
from .rows import TensorRowReader, build_row_index


def _key_file(path, *, output=None):
    if path is None:
        return None
    if output is not None:
        _separate_paths(path, output)
    with path.open("rb") as source:
        key = source.read(KEY_BYTES + 1)
    if len(key) != KEY_BYTES:
        raise ValueError("Key file must contain exactly 32 raw bytes")
    return key


def _keygen(args):
    key = secrets.token_bytes(KEY_BYTES)
    descriptor = os.open(
        args.destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
    )
    try:
        with os.fdopen(descriptor, "wb") as output:
            if output.write(key) != KEY_BYTES:
                raise OSError("Short write while creating encryption key")
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        args.destination.unlink(missing_ok=True)
        raise


def _archive_stream_settings(args):
    return {
        "max_archive_bytes": args.max_stream_bytes,
        "length": args.stream_bytes,
        "spool_dir": args.spool_dir,
        "expected_archive_sha256": args.stream_sha256,
    }


def _reader(args, *, output=None):
    options = {
        "encryption_key": _key_file(args.key_file, output=output),
        "prefetch_workers": getattr(args, "prefetch_workers", 1),
        "expected_index_sha256": args.expected_index_sha256,
    }
    stream_options = _archive_stream_settings(args)
    if args.archive == "-":
        if args.http or args.s3 or args.redis or args.max_range_retries:
            raise ValueError("Standard input is a local archive stream")
        return ArchiveReader.from_stream(
            sys.stdin.buffer, **stream_options, **options
        )
    if any(value is not None for value in stream_options.values()):
        raise ValueError("Stream options require '-' as the archive source")
    return ArchiveReader(
        args.archive,
        http=args.http,
        s3=args.s3,
        redis=args.redis,
        timeout=args.timeout,
        max_range_retries=args.max_range_retries,
        **options,
    )


def _pack_state_options(args, destination):
    codecs = {}
    for name, codec in args.tensor_compression:
        if name in codecs:
            raise ValueError(
                f"Tensor {name!r} has more than one codec override"
            )
        codecs[name] = codec
    return {
        "compression": args.compression,
        "encryption_key": _key_file(args.key_file, output=destination),
        "encode_workers": args.encode_workers,
        "tensor_compression": codecs,
    }


def _pack(args):
    if args.destination == "-":
        archive_file = None
        output = sys.stdout.buffer
        _check_output_file(output, args.source)
        if args.key_file is not None:
            _check_output_file(output, args.key_file)
        save = save_state_dict_to_stream
    else:
        archive_file = Path(args.destination)
        _separate_paths(args.source, archive_file)
        output = archive_file
        save = save_state_dict
    options = _pack_state_options(args, archive_file)
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    save(state, output, **options)


def _pack_shards(args):
    from .shards import save_sharded_state_dict

    _separate_paths(args.source, args.manifest)
    options = _pack_state_options(args, args.manifest)
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    save_sharded_state_dict(
        state,
        args.manifest,
        max_shard_bytes=args.max_shard_bytes,
        names=args.names or None,
        **options,
    )


def _pack_raw(args):
    from .raw import pack_raw_archive

    pack_raw_archive(
        args.manifest,
        args.destination,
        compression=args.compression,
        encryption_key=_key_file(args.key_file, output=args.destination),
    )


def _compose_archive(args):
    from .compose_plan import compose_from_plan

    keys = {}
    for name, filename in args.source_key:
        if name in keys:
            raise ValueError(
                f"More than one key file given for source {name!r}"
            )
        keys[name] = _key_file(Path(filename), output=args.destination)
    compose_from_plan(
        args.plan,
        args.destination,
        compression=args.compression,
        source_keys=keys,
        encryption_key=_key_file(args.output_key_file, output=args.destination),
        plaintext_output=args.plaintext_output,
    )


def _build_replica_manifest(args):
    from .replication import build_replica_manifest

    print(
        build_replica_manifest(
            args.source, args.manifest, chunk_bytes=args.chunk_bytes
        )
    )


def _plan_archive_replica(args):
    from .replication import plan_archive_replica

    result = plan_archive_replica(
        args.destination,
        args.manifest,
        expected_manifest_sha256=args.manifest_sha256,
        reuse_destination=args.reuse_destination,
        destination_manifest=args.destination_manifest,
        expected_destination_manifest_sha256=args.destination_manifest_sha256,
    )
    print(json.dumps(asdict(result)))


def _replicate_archive(args):
    from .replication import replicate_archive

    result = replicate_archive(
        args.source,
        args.destination,
        args.manifest,
        expected_manifest_sha256=args.manifest_sha256,
        http=args.http,
        s3=args.s3,
        timeout=args.timeout,
        max_retries=args.max_retries,
        reuse_destination=args.reuse_destination,
        destination_manifest=args.destination_manifest,
        expected_destination_manifest_sha256=args.destination_manifest_sha256,
    )
    print(json.dumps(asdict(result)))


def _replicate_archive_to_s3(args):
    from .s3_replication import replicate_archive_to_s3

    result = replicate_archive_to_s3(
        args.source,
        args.destination,
        args.manifest,
        expected_manifest_sha256=args.manifest_sha256,
        http=args.http,
        s3=args.s3,
        if_match=args.if_match,
        multipart_threshold=args.multipart_threshold,
        part_size=args.part_size,
        timeout=args.timeout,
    )
    print(json.dumps(asdict(result)))


def _list(args):
    with _reader(args) as reader:
        if args.index_digest:
            print(reader.index_sha256)
            return
        if args.summary:
            print(json.dumps(reader.index_summary()))
            return
        if args.json:
            print(json.dumps([asdict(reader.info(name)) for name in reader]))
            return
        for name in reader:
            info = reader.info(name)
            print(
                f"{name!r}\t{info.dtype}\t{info.shape}\t{info.nbytes}\t{info.codec}"
            )


def _diff(args):
    report = compare_archives(
        args.baseline,
        args.candidate,
        encryption_key=_key_file(args.key_file),
    )
    print(json.dumps(report))


def _diff_shards(args):
    report = compare_sharded_archives(
        args.baseline,
        args.candidate,
        encryption_key=_key_file(args.key_file),
    )
    print(json.dumps(report))


def _forward_input_options(args, *, output=None):
    if (
        args.archive != "-"
        or args.http
        or args.s3
        or args.redis
        or args.max_range_retries
    ):
        raise ValueError(
            "--index-file requires a native archive on standard input"
        )
    if args.spool_dir is not None:
        raise ValueError(
            "--index-file reads directly without using --spool-dir"
        )
    if getattr(args, "prefetch_workers", 1) != 1:
        raise ValueError("Index-guided input uses one sequential reader")
    return {
        "length": args.stream_bytes,
        "max_archive_bytes": args.max_stream_bytes,
        "expected_index_sha256": args.expected_index_sha256,
        "expected_archive_sha256": args.stream_sha256,
        "source_encryption_key": _key_file(args.key_file, output=output),
        "names": args.names or None,
    }


def _verify(args):
    if args.index_file is not None:
        from .archive_index import verify_archive_stream

        count = verify_archive_stream(
            sys.stdin.buffer,
            args.index_file,
            **_forward_input_options(args),
        )
    else:
        with _reader(args) as reader:
            reader.verify(args.names or None)
            count = len(args.names) if args.names else len(reader)
    print(f"Verified {count} tensor(s)")


def _unpack(args):
    if args.archive != "-" and not (args.http or args.s3 or args.redis):
        _separate_paths(Path(args.archive), args.destination)
    with _reader(args, output=args.destination) as reader:
        state = reader.load_state_dict(
            args.names or None, max_selection_bytes=args.max_selection_bytes
        )
    with _AtomicFile(args.destination) as output:
        torch.save(state, output.file)
        output.commit()


def _export_numpy(args):
    if args.archive != "-" and not (args.http or args.s3 or args.redis):
        _separate_paths(Path(args.archive), args.destination)
    with _reader(args, output=args.destination) as reader:
        reader.export_numpy_array(
            args.name,
            args.destination,
            allow_opaque=args.allow_opaque,
            plaintext_output=args.plaintext_output,
        )


def _import_numpy(args):
    from .numpy_io import import_numpy_array

    import_numpy_array(
        args.source,
        args.destination,
        args.name,
        compression=args.compression,
        encryption_key=_key_file(args.key_file, output=args.destination),
        opaque_dtype=args.opaque_dtype,
        expected_sha256=args.expected_sha256,
    )


def _import_numpy_shards(args):
    from .numpy_io import _import_numpy_manifest

    _import_numpy_manifest(
        args.source,
        args.manifest,
        max_shard_bytes=args.max_shard_bytes,
        compression=args.compression,
        encryption_key=_key_file(args.key_file, output=args.manifest),
    )


def _import_torch_checkpoint(args):
    from .torch_checkpoint import import_torch_checkpoint

    import_torch_checkpoint(
        args.source,
        args.destination,
        compression=args.compression,
        encryption_key=_key_file(args.key_file, output=args.destination),
        max_storage_bytes=args.max_storage_bytes,
    )


def _export_torch_checkpoint(args):
    from .torch_checkpoint import export_torch_checkpoint

    export_torch_checkpoint(
        args.source,
        args.destination,
        paths=(
            None
            if args.path is None
            else tuple(json.loads(path) for path in args.path)
        ),
        encryption_key=_key_file(args.key_file, output=args.destination),
        plaintext_output=args.plaintext_output,
        http=args.http,
        s3=args.s3,
        timeout=args.timeout,
        prefetch_workers=args.prefetch_workers,
        max_index_bytes=args.max_index_bytes,
        max_storage_bytes=args.max_storage_bytes,
    )


def _extract_torch_checkpoint(args):
    from .torch_checkpoint import extract_torch_checkpoint

    extract_torch_checkpoint(
        args.source,
        args.destination,
        paths=(
            None
            if args.path is None
            else tuple(json.loads(path) for path in args.path)
        ),
        compression=args.compression,
        source_encryption_key=_key_file(args.key_file, output=args.destination),
        destination_encryption_key=_key_file(
            args.output_key_file, output=args.destination
        ),
        plaintext_output=args.plaintext_output,
        http=args.http,
        s3=args.s3,
        timeout=args.timeout,
        max_index_bytes=args.max_index_bytes,
    )


def _open_torch_checkpoint(args):
    from .torch_checkpoint import TorchCheckpointReader

    return TorchCheckpointReader(
        args.source,
        encryption_key=_key_file(args.key_file),
        http=args.http,
        s3=args.s3,
        timeout=args.timeout,
        max_index_bytes=args.max_index_bytes,
        max_storage_bytes=args.max_storage_bytes,
    )


def _inspect_torch_checkpoint(args):
    from dataclasses import asdict

    path = () if args.path is None else json.loads(args.path)
    with _open_torch_checkpoint(args) as checkpoint:
        print(json.dumps(asdict(checkpoint.describe(path)), sort_keys=True))


def _report_torch_checkpoint(args):
    from dataclasses import asdict

    with _open_torch_checkpoint(args) as checkpoint:
        paths = (
            ((),)
            if args.path is None
            else tuple(json.loads(path) for path in args.path)
        )
        report = (
            checkpoint.verify_many(paths)
            if args.verify_storages
            else checkpoint.plan(paths)
        )
        print(json.dumps(asdict(report), sort_keys=True))


def _build_row_index(args):
    options = (
        {"page_bytes": args.page_bytes} if args.page_bytes is not None else {}
    )
    digest = build_row_index(
        args.source,
        args.index,
        names=args.names or None,
        encryption_key=_key_file(args.key_file, output=args.index),
        **options,
    )
    print(json.dumps({"sha256": digest}))


def _read_rows(args):
    _export_rows(
        args,
        lambda source: source.read_rows(args.tensor, args.start, args.stop),
    )


def _gather_rows(args):
    _export_rows(
        args, lambda source: source.gather_rows(args.tensor, args.indices)
    )


def _export_rows(args, select):
    _separate_paths(args.index, args.destination)
    if not (args.http or args.s3):
        _separate_paths(Path(args.archive), args.destination)
    key = _key_file(args.key_file, output=args.destination)
    with ArchiveReader(
        args.archive,
        http=args.http,
        s3=args.s3,
        timeout=args.timeout,
        encryption_key=key,
    ) as reader:
        rows = TensorRowReader(
            reader,
            args.index,
            expected_sha256=args.index_sha256,
            encryption_key=key,
        )
        tensor = select(rows)
    save_state_dict({args.tensor: tensor}, args.destination, encryption_key=key)


def _export_archive_index(args):
    from .archive_index import export_archive_index

    source = args.source
    key = _key_file(args.key_file, output=args.destination)
    options = {
        "expected_index_sha256": args.expected_index_sha256,
        "max_index_bytes": args.max_index_bytes,
    }
    with ExitStack() as resources:
        if args.http or args.s3 or args.redis:
            source = resources.enter_context(
                ArchiveReader(
                    source,
                    http=args.http,
                    s3=args.s3,
                    redis=args.redis,
                    timeout=args.timeout,
                    max_range_retries=args.max_range_retries,
                    encryption_key=key,
                    **options,
                )
            )
        elif args.max_range_retries:
            raise ValueError("Range retries require an HTTP or S3 archive")
        digest = export_archive_index(
            source, args.destination, source_encryption_key=key, **options
        )
    print(digest)


def _forward_copy_settings(args, destination):
    return {
        "expected_index_sha256": args.expected_index_sha256,
        "expected_archive_sha256": args.stream_sha256,
        "length": args.stream_bytes,
        "max_archive_bytes": args.max_stream_bytes,
        "max_index_bytes": args.max_index_bytes,
        "names": args.names or None,
        "compression": args.compression,
        "source_encryption_key": _key_file(args.key_file, output=destination),
        "plaintext_output": args.plaintext_output,
    }


def _repack_archive_stream(args):
    from .archive_index import repack_archive_stream

    destination = None if args.destination == "-" else Path(args.destination)
    output = sys.stdout.buffer if destination is None else destination
    if destination is None:
        for key_file in (args.key_file, args.output_key_file):
            if key_file is not None:
                _check_output_file(output, key_file)
    repack_archive_stream(
        sys.stdin.buffer,
        args.index,
        output,
        encryption_key=_key_file(args.output_key_file, output=destination),
        **_forward_copy_settings(args, destination),
    )


def _split_archive_stream(args):
    from .stream_shards import split_archive_stream

    split_archive_stream(
        sys.stdin.buffer,
        args.index,
        args.manifest,
        max_shard_bytes=args.max_shard_bytes,
        destination_encryption_key=_key_file(
            args.output_key_file, output=args.manifest
        ),
        **_forward_copy_settings(args, args.manifest),
    )


def _repack(args):
    repack_archive(
        args.source,
        args.destination,
        names=args.names or None,
        compression=args.compression,
        http=args.http,
        s3=args.s3,
        redis=args.redis,
        timeout=args.timeout,
        source_encryption_key=_key_file(args.key_file, output=args.destination),
        destination_encryption_key=_key_file(
            args.output_key_file, output=args.destination
        ),
        plaintext_output=args.plaintext_output,
        expected_index_sha256=args.expected_index_sha256,
        max_range_retries=args.max_range_retries,
    )


def _archive_input(
    parser, name="archive", *, supports_redis=True, supports_key=True
):
    parser.add_argument(name)
    if supports_key:
        _key_option(parser)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument(
        "--http",
        action="store_true",
        help="read the archive from an HTTP(S) URL",
    )
    transport.add_argument(
        "--s3", action="store_true", help="read the archive from an S3 URI"
    )
    if supports_redis:
        transport.add_argument(
            "--redis",
            action="store_true",
            help="read the archive from a Redis URI",
        )
    else:
        parser.set_defaults(redis=False)
    _timeout_option(parser)


def _timeout_option(parser):
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT,
        metavar="SECONDS",
        help="timeout for remote socket operations (default: %(default)s)",
    )


def _range_retry_option(parser):
    parser.add_argument(
        "--max-range-retries",
        type=int,
        default=0,
        metavar="COUNT",
        help="retry interrupted HTTP or S3 requests up to this count",
    )


def _frame_size_options(parser):
    options = parser.add_argument_group(
        "standard input", "Use '-' as the archive source."
    )
    options.add_argument(
        "--max-stream-bytes",
        type=int,
        help="maximum physical bytes read from standard input",
    )
    options.add_argument(
        "--stream-bytes",
        type=int,
        help="exact length of one archive frame on standard input",
    )
    return options


def _archive_stream_options(parser):
    options = _frame_size_options(parser)
    options.add_argument(
        "--spool-dir", type=Path, help="directory for private stream scratch"
    )
    options.add_argument(
        "--stream-sha256", help="trusted SHA-256 of the input archive bytes"
    )


def _forward_copy_arguments(parser):
    parser.add_argument("names", nargs="*")
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--stream-sha256")
    parser.add_argument("--stream-bytes", type=int)
    parser.add_argument("--max-stream-bytes", type=int)
    parser.add_argument("--max-index-bytes", type=int, default=MAX_INDEX_BYTES)
    parser.add_argument(
        "--compression",
        choices=(*CODECS, "preserve"),
        default="raw",
        help="re-encode tensors or preserve their existing stored bytes",
    )
    _key_option(parser)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output-key-file", type=Path)
    output.add_argument("--plaintext-output", action="store_true")


def _tensor_digest_option(parser):
    parser.add_argument(
        "--tensor-sha256",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "SHA256"),
        help="trusted digest of a selected tensor payload (repeat for each selection)",
    )


def _prefetch_option(parser):
    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=1,
        metavar="COUNT",
        help="number of local, HTTP, S3, or Redis range readers (default: %(default)s)",
    )


def _publish_redis(args):
    publish_redis_archive(
        args.source,
        args.destination,
        overwrite=args.overwrite,
        timeout=args.timeout,
        encryption_key=_key_file(args.key_file),
    )
    print("Published verified Redis archive")


def _publish_s3(args):
    result = publish_s3_archive(
        args.source,
        args.destination,
        if_match=args.if_match,
        multipart_threshold=args.multipart_threshold_mib << 20,
        part_size=args.part_size_mib << 20,
        timeout=args.timeout,
        encryption_key=_key_file(args.key_file),
    )
    print(json.dumps(asdict(result)))


def _publish_s3_shards(args):
    from .s3_shards import publish_s3_shards

    result = publish_s3_shards(
        args.manifest,
        args.destination,
        if_match=args.if_match,
        multipart_threshold=args.multipart_threshold_mib << 20,
        part_size=args.part_size_mib << 20,
        timeout=args.timeout,
        encryption_key=_key_file(args.key_file),
    )
    print(
        json.dumps(
            {
                **asdict(result),
                "reused_shards": result.reused_shards,
                "reused_manifest": result.reused_manifest,
            }
        )
    )


def _s3_publication_options(command):
    command.add_argument("destination")
    command.add_argument(
        "--if-match", metavar="ETAG", help="replace only a matching object ETag"
    )
    command.add_argument(
        "--multipart-threshold-mib",
        type=int,
        default=DEFAULT_MULTIPART_THRESHOLD >> 20,
        metavar="MIB",
        help="use multipart above this object size (default: %(default)s MiB)",
    )
    command.add_argument(
        "--part-size-mib",
        type=int,
        default=DEFAULT_PART_SIZE >> 20,
        metavar="MIB",
        help="target multipart part size (default: %(default)s MiB)",
    )
    _timeout_option(command)
    _key_option(command)


def _import_legacy(args):
    from ._legacy_encryption import (
        DEFAULT_MAX_SEQUENTIAL_BYTES,
        MAX_PASSWORD_BYTES,
    )
    from .legacy import migrate_legacy_archive

    password = None
    if args.source_password_file is not None:
        _separate_paths(args.source_password_file, args.destination)
        with args.source_password_file.open("rb") as password_file:
            password = password_file.read(MAX_PASSWORD_BYTES + 1)

    migrate_legacy_archive(
        args.source,
        args.destination,
        names=args.names or None,
        compression=args.compression,
        encryption_key=_key_file(args.key_file, output=args.destination),
        source_encryption_key=_key_file(
            args.source_key_file, output=args.destination
        ),
        source_password=password,
        plaintext_output=args.plaintext_output,
        preserve_metadata=args.preserve_metadata,
        lazy_headers=args.lazy_headers,
        http=args.http,
        s3=args.s3,
        timeout=args.timeout,
        max_sequential_bytes=(
            DEFAULT_MAX_SEQUENTIAL_BYTES
            if args.max_sequential_bytes is None
            else args.max_sequential_bytes
        ),
    )


def _export_legacy(args):
    from .legacy_export import export_legacy_archive

    paths = None
    if args.tensor_paths is not None:
        _separate_paths(args.tensor_paths, args.destination)
        with args.tensor_paths.open("rb") as stream:
            document = stream.read(MAX_INDEX_BYTES + 1)
        if len(document) > MAX_INDEX_BYTES:
            raise ValueError(
                "Tensor path document exceeds the index byte limit"
            )
        paths = json.loads(document)
        if not isinstance(paths, dict):
            raise ValueError(
                "Tensor paths must be an object mapping tensor names to paths"
            )
    export_legacy_archive(
        args.source,
        args.destination,
        names=args.names or None,
        tensor_paths=paths,
        source_encryption_key=_key_file(args.key_file, output=args.destination),
        encryption_key=_key_file(args.output_key_file, output=args.destination),
        plaintext_output=args.plaintext_output,
        preserve_metadata=args.preserve_metadata,
        http=args.http,
        s3=args.s3,
        redis=args.redis,
        timeout=args.timeout,
    )


def _split(args):
    from .shards import split_archive

    source_key = _key_file(args.key_file, output=args.manifest)
    output_key = _key_file(args.output_key_file, output=args.manifest)
    retries = _check_range_retries(args.max_range_retries)
    options = {
        "max_shard_bytes": args.max_shard_bytes,
        "names": args.names or None,
        "compression": args.compression,
        "destination_encryption_key": output_key,
        "plaintext_output": args.plaintext_output,
    }

    if args.source_shards:
        if args.expected_index_sha256 is not None:
            raise ValueError("A source index SHA-256 requires a native archive")
        if args.redis:
            raise ValueError("Redis cannot open a shard manifest")
        reader = _shard_reader(args.source, args, source_key)
    elif args.range_only or args.manifest_sha256:
        raise ValueError(
            "Manifest verification options require --source-shards"
        )
    elif args.http or args.s3 or args.redis:
        reader = ArchiveReader(
            args.source,
            encryption_key=source_key,
            http=args.http,
            s3=args.s3,
            redis=args.redis,
            timeout=args.timeout,
            expected_index_sha256=args.expected_index_sha256,
            max_range_retries=retries,
        )
    else:
        if retries:
            raise ValueError("Range retries require an HTTP or S3 archive")
        split_archive(
            args.source,
            args.manifest,
            source_encryption_key=source_key,
            expected_index_sha256=args.expected_index_sha256,
            **options,
        )
        return

    if output_key is None and not args.plaintext_output:
        options["destination_encryption_key"] = source_key
    with reader:
        split_archive(reader, args.manifest, **options)


def _fingerprint_safetensors(args):
    from .safetensors_index import fingerprint_safetensors_index
    from .safetensors_io import fingerprint_safetensors

    fingerprint = (
        fingerprint_safetensors_index
        if args.sharded
        else fingerprint_safetensors
    )
    result = fingerprint(
        args.source, names=args.names or None, chunk_bytes=args.chunk_bytes
    )
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


def _safetensors_import_pins(args, *, sharded=False):
    primary = "expected_index_sha256" if sharded else "expected_header_sha256"
    expected = args.index_sha256 if sharded else args.header_sha256
    digests = _tensor_digests(args)
    report = args.fingerprint_file
    if report is None:
        return {primary: expected, "tensor_sha256": digests}
    if expected is not None or digests is not None:
        raise ValueError(
            "--fingerprint-file already supplies the expected Safetensors digests"
        )
    return _read_safetensors_fingerprint(
        report, args.destination, sharded=sharded
    )


def _read_safetensors_fingerprint(report, destination, *, sharded):
    from .safetensors_io import _open_local, _read_exact, _verify_source

    primary = "expected_index_sha256" if sharded else "expected_header_sha256"
    _separate_paths(report, destination)
    file, initial = _open_local(report)
    with file:
        if not 2 <= initial.st_size <= MAX_INDEX_BYTES:
            raise ValueError(
                "Safetensors fingerprint report exceeds its size bounds"
            )
        raw = _read_exact(file, initial.st_size, "fingerprint report")
        _verify_source(file, report, initial)
    try:
        fields = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_no_duplicate_fields
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("Invalid Safetensors fingerprint report") from error
    required = {primary, "tensor_sha256"}
    if sharded:
        required.add("shard_header_sha256")
    if (
        not isinstance(fields, dict)
        or fields.keys() != required
        or not isinstance(fields[primary], str)
        or not isinstance(fields["tensor_sha256"], dict)
        or (sharded and not isinstance(fields["shard_header_sha256"], dict))
    ):
        raise ValueError("Invalid Safetensors fingerprint report fields")
    return fields


def _import_safetensors(args):
    from .safetensors_io import import_safetensors, import_safetensors_stream

    options = {
        "names": args.names or None,
        "compression": args.compression,
        "encryption_key": _key_file(args.key_file, output=args.destination),
        **_safetensors_import_pins(args),
    }
    if str(args.source) == "-":
        import_safetensors_stream(
            sys.stdin.buffer,
            args.destination,
            length=args.stream_bytes,
            max_archive_bytes=args.max_stream_bytes,
            **options,
        )
    elif args.stream_bytes is not None or args.max_stream_bytes is not None:
        raise ValueError("Safetensors stream options require '-' as the source")
    else:
        import_safetensors(args.source, args.destination, **options)


def _export_native_safetensors(args, export, output, **options):
    destination = output if isinstance(output, Path) else None
    if destination is None and args.key_file is not None:
        _check_output_file(output, args.key_file)
    if args.archive == "-" or args.http or args.s3 or args.redis:
        with _reader(args, output=destination) as reader:
            export(reader, output, **options)
    else:
        if any(
            value is not None
            for value in _archive_stream_settings(args).values()
        ):
            raise ValueError("Stream options require '-' as the archive source")
        if args.max_range_retries:
            raise ValueError("Range retries require an HTTP or S3 archive")
        export(
            args.archive,
            output,
            source_encryption_key=_key_file(args.key_file, output=destination),
            expected_index_sha256=args.expected_index_sha256,
            **options,
        )


def _export_safetensors(args):
    from .safetensors_io import (
        export_safetensors,
        export_safetensors_from_archive_stream,
        export_safetensors_stream,
    )

    if args.index_file is not None:
        destination = (
            None if args.destination == "-" else Path(args.destination)
        )
        output = sys.stdout.buffer if destination is None else destination
        if destination is None and args.key_file is not None:
            _check_output_file(output, args.key_file)
        export_safetensors_from_archive_stream(
            sys.stdin.buffer,
            args.index_file,
            output,
            plaintext_output=args.plaintext_output,
            **_forward_input_options(args, output=destination),
        )
        return

    options = {}
    if args.single_pass:
        if args.destination != "-":
            raise ValueError(
                "--single-pass requires Safetensors output on stdout"
            )
        options["preverify"] = False
    if args.destination == "-":
        output = sys.stdout.buffer
        export = export_safetensors_stream
    else:
        output = Path(args.destination)
        export = export_safetensors
    _export_native_safetensors(
        args,
        export,
        output,
        names=args.names or None,
        plaintext_output=args.plaintext_output,
        **options,
    )


def _import_safetensors_index(args):
    from .safetensors_index import import_safetensors_index

    import_safetensors_index(
        args.index,
        args.destination,
        names=args.names or None,
        compression=args.compression,
        encryption_key=_key_file(args.key_file, output=args.destination),
        http=args.http,
        s3=args.s3,
        timeout=args.timeout,
        max_range_retries=args.max_range_retries,
        selected_shards_only=args.selected_shards_only
        or args.fingerprint_file is not None,
        **_safetensors_import_pins(args, sharded=True),
    )


def _tensor_digests(args):
    digests = {}
    for name, expected in args.tensor_sha256:
        if name in digests:
            raise ValueError(
                f"Tensor {name!r} has more than one expected SHA-256"
            )
        digests[name] = expected
    return digests or None


def _export_safetensors_index(args):
    from .safetensors_index import export_safetensors_index

    options = {
        "max_shard_bytes": args.max_shard_bytes,
        "names": args.names or None,
        "plaintext_output": args.plaintext_output,
    }
    if args.sharded_source:
        if args.expected_index_sha256 is not None:
            raise ValueError("Use --manifest-sha256 with a sharded source")
        if args.archive == "-" or any(
            value is not None
            for value in _archive_stream_settings(args).values()
        ):
            raise ValueError("Standard input requires a single native archive")
        key = _key_file(args.key_file, output=args.index)
        with _shard_reader(args.archive, args, key) as source:
            export_safetensors_index(source, args.index, **options)
    else:
        if args.range_only or args.manifest_sha256 is not None:
            raise ValueError(
                "Native shard source options require --sharded-source"
            )
        _export_native_safetensors(
            args, export_safetensors_index, args.index, **options
        )


def _publish_s3_safetensors(args):
    from .safetensors_publish import publish_s3_safetensors

    if args.receipt is not None:
        _separate_paths(args.source, args.receipt)
    key = _key_file(args.key_file, output=args.receipt)
    with ExitStack() as stack:
        output = (
            stack.enter_context(_AtomicFile(args.receipt))
            if args.receipt is not None
            else None
        )
        result = publish_s3_safetensors(
            args.source,
            args.destination,
            max_shard_bytes=args.max_shard_bytes,
            names=args.names or None,
            if_match=args.if_match,
            multipart_threshold=args.multipart_threshold_mib << 20,
            part_size=args.part_size_mib << 20,
            timeout=args.timeout,
            source_encryption_key=key,
            plaintext_output=args.plaintext_output,
        )
        document = result.receipt_bytes()
        if output is not None:
            _write(output.file, document)
            output.commit()
    print(document.decode("utf-8"), end="")


def _inspect_s3_safetensors_receipt(args):
    from .safetensors_receipt import _read_receipt

    receipt, digest = _read_receipt(args.receipt, args.receipt_sha256)
    print(
        json.dumps(
            {
                "receipt_sha256": digest,
                "index_version_uri": receipt.index_version_uri,
                "index_sha256": receipt.index.sha256,
                "shard_count": len(receipt.shards),
                "tensor_count": len(receipt.tensor_sha256),
            }
        )
    )


def _restore_s3_safetensors(args):
    from .safetensors_receipt import restore_s3_safetensors

    restore_s3_safetensors(
        args.receipt,
        args.destination,
        names=args.names or None,
        expected_receipt_sha256=args.receipt_sha256,
        timeout=args.timeout,
        compression=args.compression,
        encryption_key=_key_file(args.key_file, output=args.destination),
        max_range_retries=args.max_range_retries,
    )


def _build_safetensors_row_catalog(args):
    from .safetensors_receipt import load_s3_safetensors_receipt
    from .safetensors_remote import RemoteSafetensorsIndexReader
    from .safetensors_rows import (
        build_local_safetensors_row_catalog,
        build_safetensors_row_catalog,
    )

    if (args.http or args.local) and args.receipt_sha256 is not None:
        raise ValueError("A receipt fingerprint requires an S3 receipt source")
    if args.local:
        pins = {}
        if args.fingerprint_file is not None:
            pins = _read_safetensors_fingerprint(
                args.fingerprint_file, args.catalog, sharded=True
            )
        print(
            build_local_safetensors_row_catalog(
                args.source,
                args.catalog,
                names=args.names,
                block_bytes=args.block_bytes,
                **pins,
            )
        )
        return
    if args.http:
        if args.fingerprint_file is None:
            raise ValueError(
                "HTTP catalog construction requires --fingerprint-file"
            )
        pins = _read_safetensors_fingerprint(
            args.fingerprint_file, args.catalog, sharded=True
        )
        source = RemoteSafetensorsIndexReader(
            args.source, http=True, timeout=args.timeout, **pins
        )
    else:
        if args.fingerprint_file is not None:
            raise ValueError(
                "--fingerprint-file requires --http or --local for catalog construction"
            )
        _separate_paths(Path(args.source), args.catalog)
        receipt = load_s3_safetensors_receipt(
            args.source, expected_sha256=args.receipt_sha256
        )
        source = receipt.open_reader(timeout=args.timeout)
    with source as reader:
        checksum = build_safetensors_row_catalog(
            reader, args.catalog, names=args.names, block_bytes=args.block_bytes
        )
    print(checksum)


def _remote_safetensors_rows_source(args):
    from .safetensors_receipt import load_s3_safetensors_receipt
    from .safetensors_remote import RemoteSafetensorsIndexReader

    if args.http:
        if args.receipt_sha256 is not None:
            raise ValueError(
                "A receipt fingerprint requires an S3 receipt source"
            )
        return RemoteSafetensorsIndexReader(
            args.source, http=True, timeout=args.timeout
        )
    _separate_paths(Path(args.source), args.destination)
    receipt = load_s3_safetensors_receipt(
        args.source, expected_sha256=args.receipt_sha256
    )
    return receipt.open_reader(timeout=args.timeout)


def _read_safetensors_rows(args):
    from .safetensors_rows import SafetensorsRowReader

    _separate_paths(args.catalog, args.destination)
    if args.numpy and (args.key_file is not None or args.compression != "raw"):
        raise ValueError(
            "NumPy row output does not accept archive encryption or compression"
        )
    if args.allow_opaque and not args.numpy:
        raise ValueError("--allow-opaque requires --numpy")
    key = _key_file(args.key_file, output=args.destination)
    with _remote_safetensors_rows_source(args) as source:
        rows = SafetensorsRowReader(
            source, args.catalog, expected_sha256=args.catalog_sha256
        )
        selection = (args.destination, args.tensor, args.start, args.stop)
        if args.numpy:
            rows.export_numpy_array(*selection, allow_opaque=args.allow_opaque)
        else:
            rows.write_archive(
                *selection, compression=args.compression, encryption_key=key
            )


def _gather_safetensors_rows(args):
    from .safetensors_rows import (
        SafetensorsRowReader,
        export_safetensors_numpy_rows,
    )

    _separate_paths(args.catalog, args.destination)
    if args.local:
        if args.receipt_sha256 is not None:
            raise ValueError(
                "A receipt fingerprint requires an S3 receipt source"
            )
        export_safetensors_numpy_rows(
            args.source,
            args.catalog,
            args.destination,
            args.tensor,
            args.indices,
            expected_sha256=args.catalog_sha256,
            allow_opaque=args.allow_opaque,
        )
        return
    with _remote_safetensors_rows_source(args) as source:
        rows = SafetensorsRowReader(
            source, args.catalog, expected_sha256=args.catalog_sha256
        )
        rows.export_numpy_rows(
            args.destination,
            args.tensor,
            args.indices,
            allow_opaque=args.allow_opaque,
        )


def _safetensors_row_arguments(parser, *, supports_local=False):
    local_source = " or local index with --local" if supports_local else ""
    parser.add_argument(
        "source",
        help=f"S3 publication receipt or an HTTP index URL with --http{local_source}",
    )
    parser.add_argument("catalog", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("tensor")
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--http", action="store_true")
    if supports_local:
        transport.add_argument("--local", action="store_true")
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument(
        "--allow-opaque",
        action="store_true",
        help="retain raw bits of unsupported NumPy dtypes",
    )
    _timeout_option(parser)


def _create_delta(args):
    from .delta import create_delta

    create_delta(
        args.base,
        args.target,
        args.destination,
        compression=args.compression,
        base_encryption_key=_key_file(
            args.base_key_file, output=args.destination
        ),
        target_encryption_key=_key_file(
            args.target_key_file, output=args.destination
        ),
        destination_encryption_key=_key_file(
            args.output_key_file, output=args.destination
        ),
        plaintext_output=args.plaintext_output,
    )


def _apply_delta(args):
    from .delta import apply_delta

    apply_delta(
        args.base,
        args.delta,
        args.destination,
        compression=args.compression,
        base_encryption_key=_key_file(
            args.base_key_file, output=args.destination
        ),
        delta_encryption_key=_key_file(
            args.delta_key_file, output=args.destination
        ),
        destination_encryption_key=_key_file(
            args.output_key_file, output=args.destination
        ),
        plaintext_output=args.plaintext_output,
    )


def _extract_delta(args):
    from .delta_overlay import extract_delta

    extract_delta(
        args.base,
        (args.delta, *args.next_delta),
        args.destination,
        names=args.names or None,
        compression=args.compression,
        base_encryption_key=_key_file(
            args.base_key_file, output=args.destination
        ),
        delta_encryption_key=_key_file(
            args.delta_key_file, output=args.destination
        ),
        destination_encryption_key=_key_file(
            args.output_key_file, output=args.destination
        ),
        plaintext_output=args.plaintext_output,
        expected_target_sha256=args.target_sha256,
        timeout=args.timeout,
    )


def _shard_reader(location, args, key):
    from .remote_shards import RemoteShardedArchiveReader
    from .shards import ShardedArchiveReader

    retries = _check_range_retries(args.max_range_retries)
    if args.http or args.s3:
        return RemoteShardedArchiveReader(
            location,
            encryption_key=key,
            http=args.http,
            s3=args.s3,
            timeout=args.timeout,
            expected_manifest_sha256=args.manifest_sha256,
            range_only=args.range_only,
            max_range_retries=retries,
        )
    if args.range_only:
        raise ValueError("Shard range mode requires an HTTP(S) or S3 source")
    if retries:
        raise ValueError("Range retries require an HTTP or S3 shard manifest")
    return ShardedArchiveReader(
        location,
        encryption_key=key,
        expected_manifest_sha256=args.manifest_sha256,
    )


def _list_shards(args):
    with _shard_reader(args.manifest, args, _key_file(args.key_file)) as reader:
        if args.summary:
            print(json.dumps(reader.index_summary()))
            return
        if args.json:
            print(json.dumps([asdict(reader.info(name)) for name in reader]))
            return
        for name in reader:
            info = reader.info(name)
            print(
                f"{name!r}\t{info.dtype}\t{info.shape}\t{info.nbytes}\t{info.shard}"
            )


def _verify_shards(args):
    with _shard_reader(args.manifest, args, _key_file(args.key_file)) as reader:
        reader.verify(args.names or None)
        print(
            json.dumps(
                {
                    "verified": len(args.names or reader),
                    "shards": len(reader.shard_files),
                }
            )
        )


def _merge_shards(args):
    from .shards import merge_sharded_archive

    key = _key_file(args.key_file, output=args.destination)
    output_key = _key_file(args.output_key_file, output=args.destination)
    with _shard_reader(args.manifest, args, key) as reader:
        merge_sharded_archive(
            reader,
            args.destination,
            names=args.names or None,
            compression=args.compression,
            destination_encryption_key=output_key,
            plaintext_output=args.plaintext_output,
        )


def _shard_source_options(parser, *, allow_single_archive=False):
    source = "archive or manifest" if allow_single_archive else "manifest"
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument(
        "--http", action="store_true", help=f"read an HTTP(S) {source} URL"
    )
    transport.add_argument(
        "--s3", action="store_true", help=f"read an S3 {source} URI"
    )
    parser.add_argument(
        "--manifest-sha256", help="trusted SHA-256 of the manifest file"
    )
    parser.add_argument(
        "--range-only",
        action="store_true",
        help="read selected tensor ranges from a trusted remote shard manifest",
    )
    _timeout_option(parser)
    _key_option(parser)
    _range_retry_option(parser)


def _key_option(parser):
    parser.add_argument(
        "--key-file",
        type=Path,
        help="file containing a raw 32-byte archive key",
    )


def _state_encoding_arguments(parser):
    parser.add_argument("--compression", choices=CODECS, default="raw")
    parser.add_argument(
        "--tensor-compression",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "CODEC"),
        help="override raw or zlib compression for one tensor",
    )
    parser.add_argument(
        "--encode-workers",
        type=int,
        choices=range(1, 5),
        default=1,
        help="parallel CPU tensor encoders (default: 1)",
    )
    _key_option(parser)


def _delta_options(parser, source, *, source_type=Path):
    parser.add_argument("base", type=source_type)
    parser.add_argument(source, type=source_type)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--compression", choices=CODECS, default="raw")
    parser.add_argument(
        "--base-key-file",
        type=Path,
        help="raw 32-byte key for the base archive",
    )
    parser.add_argument(
        f"--{source}-key-file",
        type=Path,
        help=f"raw 32-byte key for the {source} archive",
    )
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "--output-key-file",
        type=Path,
        help="raw 32-byte key for the output archive",
    )
    destination.add_argument("--plaintext-output", action="store_true")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"torcharchive {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    keygen = commands.add_parser(
        "keygen", help="create a random 32-byte key file"
    )
    keygen.add_argument("destination", type=Path)
    keygen.set_defaults(run=_keygen)

    pack = commands.add_parser(
        "pack", help="convert a PyTorch tensor state dictionary"
    )
    pack.add_argument("source", type=Path)
    pack.add_argument(
        "destination", help="archive path or '-' for binary standard output"
    )
    _state_encoding_arguments(pack)
    pack.set_defaults(run=_pack)

    pack_shards = commands.add_parser(
        "pack-shards",
        help="write a PyTorch state dictionary directly into verified native shards",
    )
    pack_shards.add_argument("source", type=Path)
    pack_shards.add_argument("manifest", type=Path)
    pack_shards.add_argument("names", nargs="*")
    pack_shards.add_argument(
        "--max-shard-bytes",
        type=int,
        required=True,
        help="uncompressed bytes per shard",
    )
    _state_encoding_arguments(pack_shards)
    pack_shards.set_defaults(run=_pack_shards)

    raw = commands.add_parser(
        "pack-raw",
        help="stream little-endian tensor files from a JSON manifest",
    )
    raw.add_argument("manifest", type=Path)
    raw.add_argument("destination", type=Path)
    raw.add_argument("--compression", choices=CODECS, default="raw")
    _key_option(raw)
    raw.set_defaults(run=_pack_raw)

    composition = commands.add_parser(
        "compose-archive",
        help="combine and rename tensors from native checkpoints",
    )
    composition.add_argument("plan", type=Path)
    composition.add_argument("destination", type=Path)
    composition.add_argument("--compression", choices=CODECS, default="raw")
    composition.add_argument(
        "--source-key",
        nargs=2,
        action="append",
        default=[],
        metavar=("SOURCE", "KEY_FILE"),
        help="key file for one named native source",
    )
    composition_output = composition.add_mutually_exclusive_group()
    composition_output.add_argument("--output-key-file", type=Path)
    composition_output.add_argument("--plaintext-output", action="store_true")
    composition.set_defaults(run=_compose_archive)

    catalog = commands.add_parser(
        "build-replica-manifest",
        help="hash the physical blocks of a native archive",
    )
    catalog.add_argument("source", type=Path)
    catalog.add_argument("manifest", type=Path)
    catalog.add_argument("--chunk-bytes", type=int, default=1 << 20)
    catalog.set_defaults(run=_build_replica_manifest)

    replica_plan = commands.add_parser(
        "plan-archive-replica",
        help="check retained replica bytes and report what remains",
    )
    replica_plan.add_argument("destination", type=Path)
    replica_plan.add_argument("manifest", type=Path)
    replica_plan.add_argument("--manifest-sha256", required=True)
    replica_plan.add_argument("--reuse-destination", action="store_true")
    replica_plan.set_defaults(run=_plan_archive_replica)

    replica = commands.add_parser(
        "replicate-archive",
        help="resume a native archive copy from a pinned manifest",
    )
    replica.add_argument("source")
    replica.add_argument("destination", type=Path)
    replica.add_argument("manifest", type=Path)
    replica.add_argument("--manifest-sha256", required=True)
    transport = replica.add_mutually_exclusive_group()
    transport.add_argument("--http", action="store_true")
    transport.add_argument("--s3", action="store_true")
    _timeout_option(replica)

    replica.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="retry budget for each interrupted remote request (default: %(default)s)",
    )
    replica.add_argument(
        "--reuse-destination",
        action="store_true",
        help="copy matching blocks from the current destination before fetching",
    )
    replica.set_defaults(run=_replicate_archive)

    for command in (replica, replica_plan):
        command.add_argument(
            "--destination-manifest",
            type=Path,
            help="trusted manifest for the current destination archive",
        )
        command.add_argument(
            "--destination-manifest-sha256",
            help="required SHA-256 of the supplied destination manifest",
        )

    s3_replica = commands.add_parser(
        "replicate-archive-to-s3",
        help="stream a verified archive replica into a versioned S3 bucket",
    )
    s3_replica.add_argument("source")
    s3_replica.add_argument("destination")
    s3_replica.add_argument("manifest", type=Path)
    s3_replica.add_argument("--manifest-sha256", required=True)
    source_transport = s3_replica.add_mutually_exclusive_group()
    source_transport.add_argument("--http", action="store_true")
    source_transport.add_argument("--s3", action="store_true")
    s3_replica.add_argument(
        "--if-match", help="current destination ETag for replacement"
    )
    s3_replica.add_argument(
        "--multipart-threshold", type=int, default=DEFAULT_MULTIPART_THRESHOLD
    )
    s3_replica.add_argument("--part-size", type=int, default=DEFAULT_PART_SIZE)
    _timeout_option(s3_replica)
    s3_replica.set_defaults(run=_replicate_archive_to_s3)

    legacy = commands.add_parser(
        "import-legacy", help="migrate a TorchArchive 2.x checkpoint"
    )
    legacy.add_argument("source")
    legacy.add_argument("destination", type=Path)
    legacy.add_argument("names", nargs="*")
    transport = legacy.add_mutually_exclusive_group()
    transport.add_argument(
        "--http", action="store_true", help="read an HTTP(S) archive"
    )
    transport.add_argument(
        "--s3", action="store_true", help="read an S3 object URI"
    )
    _timeout_option(legacy)
    legacy.add_argument(
        "--lazy-headers",
        action="store_true",
        help="read only selected plaintext tensor headers",
    )
    legacy.add_argument("--compression", choices=CODECS, default="raw")
    legacy.add_argument(
        "--preserve-metadata",
        action="store_true",
        help="preserve metadata-only tensor descriptors without creating weights",
    )
    legacy.add_argument(
        "--max-sequential-bytes",
        type=int,
        metavar="BYTES",
        help="authentication byte limit for one sequentially encrypted tensor (default: 16 MiB)",
    )
    legacy_source = legacy.add_mutually_exclusive_group()
    legacy_source.add_argument(
        "--source-key-file",
        type=Path,
        help="raw 32-byte key for an encrypted legacy source",
    )
    legacy_source.add_argument(
        "--source-password-file",
        type=Path,
        help="password bytes for a legacy Argon2id source",
    )
    legacy_output = legacy.add_mutually_exclusive_group()
    legacy_output.add_argument(
        "--key-file", type=Path, help="raw 32-byte key for the destination"
    )
    legacy_output.add_argument(
        "--plaintext-output",
        action="store_true",
        help="write an unencrypted archive",
    )
    legacy.set_defaults(run=_import_legacy)

    legacy_export = commands.add_parser(
        "export-legacy", help="write a TorchArchive wire v5 checkpoint"
    )
    _archive_input(legacy_export, "source")
    legacy_export.add_argument("destination", type=Path)
    legacy_export.add_argument("names", nargs="*")
    legacy_export.add_argument(
        "--tensor-paths",
        type=Path,
        help="JSON mapping of tensor names to legacy path components",
    )
    legacy_export.add_argument("--preserve-metadata", action="store_true")
    output = legacy_export.add_mutually_exclusive_group()
    output.add_argument(
        "--output-key-file",
        type=Path,
        help="32-byte key for the legacy archive",
    )
    output.add_argument(
        "--plaintext-output",
        action="store_true",
        help="write an unencrypted checkpoint",
    )
    legacy_export.set_defaults(run=_export_legacy)

    fingerprint = commands.add_parser(
        "fingerprint-safetensors",
        help="emit trusted digest inputs for a local Safetensors checkpoint",
    )
    fingerprint.add_argument("source", type=Path)
    fingerprint.add_argument("names", nargs="*")
    fingerprint.add_argument(
        "--sharded",
        action="store_true",
        help="source is a Hugging Face shard index",
    )
    fingerprint.add_argument(
        "--chunk-bytes",
        type=int,
        default=CHUNK_BYTES,
        help="maximum byte block of payload to hash (default: %(default)s)",
    )
    fingerprint.set_defaults(run=_fingerprint_safetensors)

    safe_import = commands.add_parser(
        "import-safetensors",
        help="stream a local Safetensors file into an archive",
    )
    safe_export = commands.add_parser(
        "export-safetensors",
        help="stream an archive into a Safetensors file or standard output",
    )
    safe_import.add_argument("source", type=Path)
    safe_import.add_argument("destination", type=Path)
    safe_import.add_argument("names", nargs="*")
    _key_option(safe_import)
    _archive_input(safe_export)
    safe_export.add_argument(
        "destination", help="Safetensors path or '-' for binary standard output"
    )
    safe_export.add_argument("names", nargs="*")
    safe_import.add_argument("--compression", choices=CODECS, default="raw")
    _frame_size_options(safe_import)
    _tensor_digest_option(safe_import)
    safe_import.add_argument(
        "--header-sha256",
        help="trusted SHA-256 of the wire header",
    )
    safe_import.add_argument(
        "--fingerprint-file",
        type=Path,
        help="trusted fingerprint-safetensors JSON report",
    )
    safe_import.set_defaults(run=_import_safetensors)
    safe_export.add_argument(
        "--plaintext-output",
        action="store_true",
        help="permit unencrypted output from a protected archive",
    )
    safe_export.add_argument(
        "--expected-index-sha256",
        help="trusted SHA-256 of the source archive index",
    )
    safe_export.add_argument(
        "--single-pass",
        action="store_true",
        help="verify stdout payloads during transfer without a separate preflight",
    )
    _range_retry_option(safe_export)
    _archive_stream_options(safe_export)
    safe_export.add_argument(
        "--index-file",
        type=Path,
        help="trusted native index snapshot for one stdin frame",
    )
    safe_export.set_defaults(run=_export_safetensors)

    index_import = commands.add_parser(
        "import-safetensors-index",
        help="stream tensors listed by a local, HTTP, or S3 Safetensors index",
    )
    _archive_input(index_import, "index", supports_redis=False)
    _range_retry_option(index_import)
    _tensor_digest_option(index_import)
    index_import.add_argument(
        "--selected-shards-only",
        action="store_true",
        help="for a local index, open only shards containing selected tensors",
    )
    index_import.add_argument("destination", type=Path)
    index_import.add_argument("names", nargs="*")
    index_import.add_argument("--compression", choices=CODECS, default="raw")
    index_import.add_argument(
        "--index-sha256",
        help="trusted SHA-256 of the exact Safetensors index bytes",
    )
    index_import.add_argument(
        "--fingerprint-file",
        type=Path,
        help="trusted fingerprint-safetensors --sharded JSON report",
    )
    index_import.set_defaults(run=_import_safetensors_index)

    index_export = commands.add_parser(
        "export-safetensors-index",
        help="publish content-addressed shards and a local Safetensors index",
    )
    index_export.add_argument("archive")
    index_export.add_argument("index", type=Path)
    index_export.add_argument("names", nargs="*")
    index_export.add_argument(
        "--max-shard-bytes",
        type=int,
        required=True,
        help="logical tensor payload limit per shard",
    )
    index_export.add_argument("--plaintext-output", action="store_true")
    index_export.add_argument(
        "--sharded-source",
        action="store_true",
        help="read a native shard manifest as the source",
    )
    _shard_source_options(index_export, allow_single_archive=True)
    index_export.add_argument(
        "--expected-index-sha256",
        help="trusted SHA-256 of a single native source archive index",
    )
    _archive_stream_options(index_export)
    index_export.set_defaults(run=_export_safetensors_index, redis=False)

    publish_safetensors = commands.add_parser(
        "publish-s3-safetensors",
        help="publish verified Safetensors shards and their HF index to versioned S3",
    )
    publish_safetensors.add_argument("source", type=Path)
    _s3_publication_options(publish_safetensors)
    publish_safetensors.add_argument("names", nargs="*")
    publish_safetensors.add_argument(
        "--max-shard-bytes", type=int, required=True
    )
    publish_safetensors.add_argument("--plaintext-output", action="store_true")
    publish_safetensors.add_argument(
        "--receipt", type=Path, help="save the versioned receipt atomically"
    )
    publish_safetensors.set_defaults(run=_publish_s3_safetensors)

    inspect_receipt = commands.add_parser(
        "inspect-s3-safetensors-receipt",
        help="verify a Safetensors publication receipt offline",
    )
    inspect_receipt.add_argument("receipt", type=Path)
    inspect_receipt.add_argument("--receipt-sha256")
    inspect_receipt.set_defaults(run=_inspect_s3_safetensors_receipt)

    restore_safetensors = commands.add_parser(
        "restore-s3-safetensors",
        help="restore exact receipt-pinned tensors from S3 to a native archive",
    )
    restore_safetensors.add_argument("receipt", type=Path)
    restore_safetensors.add_argument("destination", type=Path)
    restore_safetensors.add_argument("names", nargs="*")
    restore_safetensors.add_argument("--receipt-sha256")
    restore_safetensors.add_argument(
        "--compression", choices=CODECS, default="raw"
    )
    _timeout_option(restore_safetensors)
    _range_retry_option(restore_safetensors)
    _key_option(restore_safetensors)
    restore_safetensors.set_defaults(run=_restore_s3_safetensors)

    build_safe_rows = commands.add_parser(
        "build-safetensors-row-catalog",
        help="build a block verification catalog from a pinned Safetensors checkpoint",
    )
    build_safe_rows.add_argument(
        "source",
        help="S3 receipt or a Safetensors index with --http or --local",
    )
    build_safe_rows.add_argument("catalog", type=Path)
    build_safe_rows.add_argument("names", nargs="+")
    row_catalog_source = build_safe_rows.add_mutually_exclusive_group()
    row_catalog_source.add_argument("--http", action="store_true")
    row_catalog_source.add_argument(
        "--local",
        action="store_true",
        help="read selected members from a trusted local index",
    )
    build_safe_rows.add_argument("--fingerprint-file", type=Path)
    build_safe_rows.add_argument("--receipt-sha256")
    build_safe_rows.add_argument(
        "--block-bytes", type=int, default=MAX_RANGE_BYTES
    )
    _timeout_option(build_safe_rows)
    build_safe_rows.set_defaults(run=_build_safetensors_row_catalog)

    read_safe_rows = commands.add_parser(
        "read-safetensors-rows",
        help="verify selected Safetensors rows and save them as an archive or NumPy file",
    )
    _safetensors_row_arguments(read_safe_rows)
    read_safe_rows.add_argument("start", type=int)
    read_safe_rows.add_argument("stop", type=int)
    read_safe_rows.add_argument("--compression", choices=CODECS, default="raw")
    read_safe_rows.add_argument(
        "--numpy", action="store_true", help="write a standard NumPy .npy file"
    )
    _key_option(read_safe_rows)
    read_safe_rows.set_defaults(run=_read_safetensors_rows)

    gather_safe_rows = commands.add_parser(
        "gather-safetensors-rows",
        help="gather checked Safetensors row IDs into a NumPy file",
    )
    _safetensors_row_arguments(gather_safe_rows, supports_local=True)
    gather_safe_rows.add_argument("indices", type=int, nargs="+")
    gather_safe_rows.set_defaults(run=_gather_safetensors_rows)

    row_index = commands.add_parser(
        "build-row-index",
        help="build a trusted page index for raw tensor ranges",
    )
    row_index.add_argument("source", type=Path)
    row_index.add_argument("index", type=Path)
    row_index.add_argument("names", nargs="*")
    row_index.add_argument("--page-bytes", type=int)
    _key_option(row_index)
    row_index.set_defaults(run=_build_row_index)

    read_rows = commands.add_parser(
        "read-rows",
        help="verify a first-axis slice and save it as a tensor archive",
    )
    _archive_input(read_rows, supports_redis=False)
    read_rows.add_argument("index", type=Path)
    read_rows.add_argument("tensor")
    read_rows.add_argument("start", type=int)
    read_rows.add_argument("stop", type=int)
    read_rows.add_argument("destination", type=Path)
    read_rows.add_argument("--index-sha256", required=True)
    read_rows.set_defaults(run=_read_rows)

    gather_rows = commands.add_parser(
        "gather-rows",
        help="export verified sparse tensor rows in requested order",
    )
    _archive_input(gather_rows, supports_redis=False)
    gather_rows.add_argument("index", type=Path)
    gather_rows.add_argument("tensor")
    gather_rows.add_argument("destination", type=Path)
    gather_rows.add_argument("indices", nargs="+", type=int)
    gather_rows.add_argument("--index-sha256", required=True)
    gather_rows.set_defaults(run=_gather_rows)

    delta = commands.add_parser(
        "create-delta", help="store added and changed checkpoint tensors"
    )
    _delta_options(delta, "target")
    delta.set_defaults(run=_create_delta)
    apply = commands.add_parser(
        "apply-delta",
        help="reconstruct a verified checkpoint from its base and delta",
    )
    _delta_options(apply, "delta")
    apply.set_defaults(run=_apply_delta)
    extract = commands.add_parser(
        "extract-delta",
        help="read only selected final tensors from a base and its deltas",
    )
    _delta_options(extract, "delta", source_type=str)
    extract.add_argument("names", nargs="*")
    extract.add_argument(
        "--next-delta",
        action="append",
        default=[],
        help="append another local, HTTP(S), or S3 delta in checkpoint order",
    )
    extract.add_argument(
        "--target-sha256", help="trusted final logical checkpoint fingerprint"
    )
    _timeout_option(extract)
    extract.set_defaults(run=_extract_delta)

    split = commands.add_parser(
        "split-archive", help="write indexed shards and a new manifest"
    )
    _archive_input(split, "source")
    _range_retry_option(split)
    split.add_argument("manifest", type=Path)
    split.add_argument("names", nargs="*")
    split.add_argument(
        "--max-shard-bytes",
        type=int,
        required=True,
        help="uncompressed bytes per shard",
    )
    split.add_argument(
        "--compression",
        choices=(*CODECS, "preserve"),
        default="raw",
        help="re-encode tensors or preserve their existing stored bytes",
    )
    split.add_argument(
        "--expected-index-sha256",
        help="trusted SHA-256 of the native source archive index",
    )
    split.add_argument(
        "--source-shards", action="store_true", help="read a shard manifest"
    )
    split.add_argument(
        "--manifest-sha256", help="trusted SHA-256 of the source manifest"
    )
    split.add_argument(
        "--range-only",
        action="store_true",
        help="read selected ranges from a trusted remote shard manifest",
    )
    split_output = split.add_mutually_exclusive_group()
    split_output.add_argument(
        "--output-key-file",
        type=Path,
        help="32-byte key for the manifest and shards",
    )
    split_output.add_argument(
        "--plaintext-output",
        action="store_true",
        help="write an unencrypted manifest and shards",
    )
    split.set_defaults(run=_split)

    list_shards = commands.add_parser(
        "list-shards", help="inspect a shard manifest without reading payloads"
    )
    list_shards.add_argument("manifest")
    shard_format = list_shards.add_mutually_exclusive_group()
    shard_format.add_argument(
        "--summary",
        action="store_true",
        help="show decoded and shard file byte totals with the largest tensors",
    )
    shard_format.add_argument(
        "--json", action="store_true", help="emit the manifest tensor entries as JSON"
    )
    _shard_source_options(list_shards)
    list_shards.set_defaults(run=_list_shards)

    verify_shards = commands.add_parser(
        "verify-shards", help="verify a manifest and tensor payloads"
    )
    verify_shards.add_argument("manifest")
    verify_shards.add_argument("names", nargs="*")
    _shard_source_options(verify_shards)
    verify_shards.set_defaults(run=_verify_shards)

    merge = commands.add_parser(
        "merge-shards", help="reassemble indexed shards into a verified archive"
    )
    merge.add_argument("manifest")
    merge.add_argument("destination", type=Path)
    merge.add_argument("names", nargs="*")
    merge.add_argument(
        "--compression",
        choices=(*CODECS, "preserve"),
        default="raw",
        help="re-encode tensors or preserve their existing stored bytes",
    )
    _shard_source_options(merge)
    merge_output = merge.add_mutually_exclusive_group()
    merge_output.add_argument(
        "--output-key-file",
        type=Path,
        help="32-byte key for the assembled archive",
    )
    merge_output.add_argument(
        "--plaintext-output",
        action="store_true",
        help="write an unencrypted archive",
    )
    merge.set_defaults(run=_merge_shards)

    publish = commands.add_parser(
        "publish-redis", help="cache a verified archive in Redis"
    )
    publish.add_argument("source", type=Path)
    publish.add_argument("destination")
    publish.add_argument(
        "--overwrite", action="store_true", help="replace an existing archive"
    )
    _timeout_option(publish)
    _key_option(publish)
    publish.set_defaults(run=_publish_redis)

    publish_s3 = commands.add_parser(
        "publish-s3", help="conditionally publish and verify an archive in S3"
    )
    publish_s3.add_argument("source", type=Path)
    _s3_publication_options(publish_s3)
    publish_s3.set_defaults(run=_publish_s3)

    publish_s3_shards = commands.add_parser(
        "publish-s3-shards",
        help="publish verified immutable shards and conditionally update their S3 manifest",
    )
    publish_s3_shards.add_argument("manifest", type=Path)
    _s3_publication_options(publish_s3_shards)
    publish_s3_shards.set_defaults(run=_publish_s3_shards)

    comparison = commands.add_parser(
        "diff", help="compare two archive indexes without reading tensors"
    )
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument(
        "--key-file",
        type=Path,
        help="raw 32-byte key shared by encrypted archives",
    )
    comparison.set_defaults(run=_diff)

    shard_comparison = commands.add_parser(
        "diff-shards", help="compare two shard manifests without reading payloads"
    )
    shard_comparison.add_argument("baseline", type=Path)
    shard_comparison.add_argument("candidate", type=Path)
    shard_comparison.add_argument(
        "--key-file",
        type=Path,
        help="raw 32-byte key shared by encrypted shard manifests",
    )
    shard_comparison.set_defaults(run=_diff_shards)

    listing = commands.add_parser(
        "list", help="inspect the index without reading tensors"
    )
    _archive_input(listing)
    list_format = listing.add_mutually_exclusive_group()
    list_format.add_argument(
        "--summary",
        action="store_true",
        help="show byte totals by dtype and codec and the five largest tensors as JSON",
    )
    list_format.add_argument(
        "--json", action="store_true", help="emit the index entries as JSON"
    )
    list_format.add_argument(
        "--index-digest",
        action="store_true",
        help="print the serialized index SHA-256",
    )
    listing.set_defaults(run=_list)

    verify = commands.add_parser(
        "verify", help="check tensor integrity without materializing tensors"
    )
    _archive_input(verify)
    _prefetch_option(verify)
    verify.add_argument("names", nargs="*")
    verify.add_argument(
        "--index-file",
        type=Path,
        help="trusted native index snapshot for one stdin frame",
    )
    verify.set_defaults(run=_verify)

    unpack = commands.add_parser(
        "unpack", help="export a PyTorch state dictionary"
    )
    _archive_input(unpack)
    _prefetch_option(unpack)
    unpack.add_argument("destination", type=Path)
    unpack.add_argument("names", nargs="*")
    unpack.add_argument(
        "--max-selection-bytes",
        type=int,
        help="reject selections that exceed this total decoded tensor byte limit",
    )
    unpack.set_defaults(run=_unpack)

    export_numpy = commands.add_parser(
        "export-numpy", help="stream a verified tensor into a NumPy .npy file"
    )
    _archive_input(export_numpy)
    _prefetch_option(export_numpy)
    export_numpy.add_argument("destination", type=Path)
    export_numpy.add_argument("name")
    export_numpy.add_argument(
        "--allow-opaque",
        action="store_true",
        help="write NumPy void items for dtypes without a NumPy representation",
    )
    export_numpy.add_argument(
        "--plaintext-output",
        action="store_true",
        help="allow decrypted data to be exported to a NumPy file",
    )
    export_numpy.set_defaults(run=_export_numpy)

    import_numpy = commands.add_parser(
        "import-numpy", help="stream a NumPy .npy array into a native archive"
    )
    import_numpy.add_argument("source", type=Path)
    import_numpy.add_argument("destination", type=Path)
    import_numpy.add_argument("name")
    import_numpy.add_argument("--compression", choices=CODECS, default="raw")
    import_numpy.add_argument(
        "--opaque-dtype", help="native dtype of void items"
    )
    import_numpy.add_argument(
        "--expected-sha256",
        help="expected SHA-256 of the little-endian payload",
    )
    _key_option(import_numpy)
    import_numpy.set_defaults(run=_import_numpy)

    import_numpy_shards = commands.add_parser(
        "import-numpy-shards",
        help="stream named NumPy files from JSON directly into verified native shards",
    )
    import_numpy_shards.add_argument("source", type=Path)
    import_numpy_shards.add_argument("manifest", type=Path)
    import_numpy_shards.add_argument(
        "--max-shard-bytes", type=int, required=True
    )
    import_numpy_shards.add_argument(
        "--compression", choices=CODECS, default="raw"
    )
    _key_option(import_numpy_shards)
    import_numpy_shards.set_defaults(run=_import_numpy_shards)

    for command in (listing, verify, unpack, export_numpy):
        command.add_argument(
            "--expected-index-sha256",
            help="require this trusted SHA-256 digest of the native archive index",
        )
        _range_retry_option(command)
        _archive_stream_options(command)

    torch_import = commands.add_parser(
        "import-torch-checkpoint",
        help="import nested CPU state from a torch.save ZIP",
    )
    torch_export = commands.add_parser(
        "export-torch-checkpoint",
        help="export nested TorchArchive state as a torch.save ZIP",
    )
    torch_import.add_argument("source", type=Path)
    _key_option(torch_import)
    _archive_input(torch_export, "source", supports_redis=False)
    _prefetch_option(torch_export)
    for checkpoint in (torch_import, torch_export):
        checkpoint.add_argument("destination", type=Path)
        checkpoint.add_argument(
            "--max-storage-bytes", type=int, default=DEFAULT_MAX_TENSOR_BYTES
        )
    torch_import.add_argument("--compression", choices=CODECS, default="raw")
    torch_import.set_defaults(run=_import_torch_checkpoint)
    torch_export.add_argument(
        "--path",
        action="append",
        help="JSON array of typed path components; repeat to export a tuple",
    )
    torch_export.add_argument(
        "--max-index-bytes", type=int, default=MAX_INDEX_BYTES
    )
    torch_export.add_argument("--plaintext-output", action="store_true")
    torch_export.set_defaults(run=_export_torch_checkpoint)

    torch_extract = commands.add_parser(
        "extract-torch-checkpoint",
        help="stream selected checkpoint storages into a native structured archive",
    )
    _archive_input(torch_extract, "source", supports_redis=False)
    torch_extract.add_argument("destination", type=Path)
    torch_extract.add_argument(
        "--path", action="append", help="JSON array of typed path components"
    )
    torch_extract.add_argument("--compression", choices=CODECS, default="raw")
    torch_extract.add_argument(
        "--max-index-bytes", type=int, default=MAX_INDEX_BYTES
    )
    extract_key = torch_extract.add_mutually_exclusive_group()
    extract_key.add_argument("--output-key-file", type=Path)
    extract_key.add_argument("--plaintext-output", action="store_true")
    torch_extract.set_defaults(run=_extract_torch_checkpoint)

    torch_inspect = commands.add_parser(
        "inspect-torch-checkpoint",
        help="describe checkpoint keys and tensor layout from the index",
    )
    _archive_input(torch_inspect, "source", supports_redis=False)
    torch_inspect.add_argument(
        "--path", help="JSON array of typed path components"
    )
    torch_inspect.add_argument(
        "--max-index-bytes", type=int, default=MAX_INDEX_BYTES
    )
    torch_inspect.set_defaults(
        run=_inspect_torch_checkpoint,
        max_storage_bytes=DEFAULT_MAX_TENSOR_BYTES,
    )

    torch_plan = commands.add_parser(
        "plan-torch-checkpoint",
        help="measure a structured checkpoint selection from its index",
    )
    torch_verify = commands.add_parser(
        "verify-torch-checkpoint",
        help="stream and verify selected structured checkpoint storages",
    )
    for operation in (torch_plan, torch_verify):
        _archive_input(operation, "source", supports_redis=False)
        operation.add_argument(
            "--path",
            action="append",
            help="JSON array of typed path components",
        )
        operation.add_argument(
            "--max-index-bytes", type=int, default=MAX_INDEX_BYTES
        )
        operation.add_argument(
            "--max-storage-bytes", type=int, default=DEFAULT_MAX_TENSOR_BYTES
        )
        operation.set_defaults(run=_report_torch_checkpoint)
    torch_plan.set_defaults(verify_storages=False)
    torch_verify.set_defaults(verify_storages=True)

    export_index = commands.add_parser(
        "export-archive-index",
        help="snapshot a native archive index and print its trust anchor",
    )
    _archive_input(export_index, "source")
    _range_retry_option(export_index)
    export_index.add_argument("destination", type=Path)
    export_index.add_argument("--expected-index-sha256")
    export_index.add_argument(
        "--max-index-bytes", type=int, default=MAX_INDEX_BYTES
    )
    export_index.set_defaults(run=_export_archive_index)

    repack_stream = commands.add_parser(
        "repack-stream",
        help="repack one native frame from stdin using a trusted index",
    )
    repack_stream.add_argument("index", type=Path)
    repack_stream.add_argument(
        "destination",
        help="native archive path or '-' for binary standard output",
    )
    _forward_copy_arguments(repack_stream)
    repack_stream.set_defaults(run=_repack_archive_stream)

    split_stream = commands.add_parser(
        "split-stream",
        help="publish native shards from one stdin frame and a trusted index",
    )
    split_stream.add_argument("index", type=Path)
    split_stream.add_argument("manifest", type=Path)
    _forward_copy_arguments(split_stream)
    split_stream.add_argument(
        "--max-shard-bytes",
        type=int,
        required=True,
        help="uncompressed bytes per shard",
    )
    split_stream.set_defaults(run=_split_archive_stream)

    repack = commands.add_parser(
        "repack",
        help="copy and verify a selection without materializing tensors",
    )
    _archive_input(repack, "source")
    _range_retry_option(repack)
    repack.add_argument("destination", type=Path)
    repack.add_argument("names", nargs="*")
    repack.add_argument(
        "--compression",
        choices=(*CODECS, "preserve"),
        default="raw",
        help="re-encode tensors or preserve their existing stored bytes",
    )
    repack.add_argument(
        "--expected-index-sha256",
        help="require this trusted SHA-256 digest of the native source index",
    )
    encryption_output = repack.add_mutually_exclusive_group()
    encryption_output.add_argument(
        "--output-key-file", type=Path, help="key file for the repacked archive"
    )
    encryption_output.add_argument(
        "--plaintext-output",
        action="store_true",
        help="write an unencrypted archive",
    )
    repack.set_defaults(run=_repack)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        pickle.UnpicklingError,
    ) as error:
        parser.exit(1, f"torcharchive: {error}\n")
