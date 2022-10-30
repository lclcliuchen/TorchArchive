"""Pack, inspect, and verify tensor archives."""

import argparse
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import torch

from ._http import DEFAULT_HTTP_TIMEOUT
from ._version import __version__
from .archive import (
    ArchiveReader,
    _AtomicFile,
    _separate_paths,
    repack_archive,
    save_state_dict,
)
from .format import CODECS


def _pack(args):
    _separate_paths(args.source, args.destination)
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    save_state_dict(state, args.destination, compression=args.compression)


def _list(args):
    with ArchiveReader(args.archive, http=args.http, timeout=args.timeout) as reader:
        if args.json:
            print(json.dumps([asdict(reader.info(name)) for name in reader]))
            return
        for name in reader:
            info = reader.info(name)
            print(f"{name!r}\t{info.dtype}\t{info.shape}\t{info.nbytes}\t{info.codec}")


def _verify(args):
    with ArchiveReader(args.archive, http=args.http, timeout=args.timeout) as reader:
        reader.verify(args.names or None)
        count = len(args.names) if args.names else len(reader)
    print(f"Verified {count} tensor(s)")


def _unpack(args):
    if not args.http:
        _separate_paths(Path(args.archive), args.destination)
    with ArchiveReader(args.archive, http=args.http, timeout=args.timeout) as reader:
        state = reader.load_state_dict(args.names or None)
    with _AtomicFile(args.destination) as output:
        torch.save(state, output.file)
        output.commit()


def _repack(args):
    repack_archive(
        args.source,
        args.destination,
        names=args.names or None,
        compression=args.compression,
        http=args.http,
        timeout=args.timeout,
    )


def _archive_input(parser, name="archive"):
    parser.add_argument(name)
    parser.add_argument(
        "--http", action="store_true", help="read the archive from an HTTP(S) URL"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT,
        metavar="SECONDS",
        help="timeout for HTTP socket operations (default: %(default)s)",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"tensorizer {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    pack = commands.add_parser("pack", help="convert a PyTorch tensor state dictionary")
    pack.add_argument("source", type=Path)
    pack.add_argument("destination", type=Path)
    pack.add_argument("--compression", choices=CODECS, default="raw")
    pack.set_defaults(run=_pack)

    listing = commands.add_parser(
        "list", help="inspect the index without reading tensors"
    )
    _archive_input(listing)
    listing.add_argument(
        "--json", action="store_true", help="emit the index entries as JSON"
    )
    listing.set_defaults(run=_list)

    verify = commands.add_parser(
        "verify", help="check tensor integrity without materializing tensors"
    )
    _archive_input(verify)
    verify.add_argument("names", nargs="*")
    verify.set_defaults(run=_verify)

    unpack = commands.add_parser("unpack", help="export a PyTorch state dictionary")
    _archive_input(unpack)
    unpack.add_argument("destination", type=Path)
    unpack.add_argument("names", nargs="*")
    unpack.set_defaults(run=_unpack)

    repack = commands.add_parser(
        "repack", help="copy and verify a selection without materializing tensors"
    )
    _archive_input(repack, "source")
    repack.add_argument("destination", type=Path)
    repack.add_argument("names", nargs="*")
    repack.add_argument("--compression", choices=CODECS, default="raw")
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
        parser.exit(1, f"tensorizer: {error}\n")
