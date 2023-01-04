"""Pack little-endian tensor files into an indexed archive without loading them."""

import json
from pathlib import Path

from .archive import CHUNK_BYTES, ArchiveWriter, _separate_paths
from .format import (
    MAX_INDEX_BYTES,
    ArchiveError,
    IntegrityError,
    _finite_float,
    _no_duplicate_fields,
    _reject_constant,
    check_name,
    tensor_nbytes,
)
from .shards import _assert_unchanged, _regular_file


def _inputs(manifest, destination):
    file, initial = _regular_file(manifest)
    with file:
        if not 2 <= initial.st_size <= MAX_INDEX_BYTES:
            raise ArchiveError("Raw tensor manifest exceeds its size bounds")
        data = file.read(initial.st_size)
        _assert_unchanged(
            file, initial, "Raw tensor manifest changed during read"
        )
    if len(data) != initial.st_size:
        raise IntegrityError("Truncated raw tensor manifest")
    try:
        spec = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicate_fields,
            parse_float=_finite_float,
            parse_constant=_reject_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ArchiveError(f"Invalid raw tensor manifest: {error}") from error
    if not isinstance(spec, dict) or spec.keys() not in (
        {"tensors"},
        {"tensors", "state_metadata"},
    ):
        raise ArchiveError(
            "Raw tensor manifest must contain tensors and optional state_metadata"
        )
    entries = spec["tensors"]
    if not isinstance(entries, list) or not entries:
        raise ArchiveError("Raw tensor manifest needs a nonempty tensor list")
    seen = set()
    inputs = []
    required = {"file", "name", "dtype", "shape"}
    for descriptor in entries:
        if not isinstance(descriptor, dict) or descriptor.keys() not in (
            required,
            required | {"sha256"},
        ):
            raise ArchiveError("Invalid raw tensor descriptor")
        name = check_name(descriptor["name"])
        if name in seen:
            raise ArchiveError(f"Duplicate tensor name {name!r}")
        seen.add(name)
        filename = descriptor["file"]
        if (
            not isinstance(filename, str)
            or filename in ("", ".", "..")
            or any(char in filename for char in ("/", "\\", "\0", ":"))
        ):
            raise ArchiveError(
                "Raw tensor files must be named relative to the manifest directory"
            )
        dtype = descriptor["dtype"]
        shape = descriptor["shape"]
        count = tensor_nbytes(dtype, shape)
        path = manifest.with_name(filename)
        _separate_paths(path, destination)
        inputs.append(
            (path, name, dtype, tuple(shape), count, descriptor.get("sha256"))
        )
    return inputs, spec.get("state_metadata")


def pack_raw_archive(
    manifest, destination, *, compression="raw", encryption_key=None
):
    """Pack the manifest's sibling raw files atomically in their listed order."""
    manifest, destination = Path(manifest), Path(destination)
    _separate_paths(manifest, destination)
    inputs, metadata = _inputs(manifest, destination)
    with ArchiveWriter(
        destination,
        compression=compression,
        encryption_key=encryption_key,
        state_metadata=metadata,
    ) as output:
        for path, name, dtype, shape, count, digest in inputs:
            file, initial = _regular_file(path)
            with file:
                if initial.st_size != count:
                    raise IntegrityError(
                        f"Raw tensor {name!r} has {initial.st_size} bytes, expected {count}"
                    )
                output.add_bytes(
                    name,
                    dtype,
                    shape,
                    iter(lambda: file.read(CHUNK_BYTES), b""),
                    expected_sha256=digest,
                )
                _assert_unchanged(
                    file, initial, f"Raw tensor {name!r} changed during read"
                )
    return destination
