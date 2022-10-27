"""Pack, inspect, and verify local tensor archives."""

import argparse
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import torch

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
    with ArchiveReader(args.archive) as reader:
        if args.json:
            print(json.dumps([asdict(reader.info(name)) for name in reader]))
            return
        for name in reader:
            info = reader.info(name)
            print(f"{name!r}\t{info.dtype}\t{info.shape}\t{info.nbytes}\t{info.codec}")


def _verify(args):
    with ArchiveReader(args.archive) as reader:
        reader.verify(args.names or None)
        count = len(args.names) if args.names else len(reader)
    print(f"Verified {count} tensor(s)")


def _unpack(args):
    _separate_paths(args.archive, args.destination)
    with ArchiveReader(args.archive) as reader:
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
    listing.add_argument("archive", type=Path)
    listing.add_argument(
        "--json", action="store_true", help="emit the index entries as JSON"
    )
    listing.set_defaults(run=_list)

    verify = commands.add_parser(
        "verify", help="check tensor integrity without materializing tensors"
    )
    verify.add_argument("archive", type=Path)
    verify.add_argument("names", nargs="*")
    verify.set_defaults(run=_verify)

    unpack = commands.add_parser("unpack", help="export a PyTorch state dictionary")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("destination", type=Path)
    unpack.add_argument("names", nargs="*")
    unpack.set_defaults(run=_unpack)

    repack = commands.add_parser(
        "repack", help="copy and verify a selection without materializing tensors"
    )
    repack.add_argument("source", type=Path)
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
