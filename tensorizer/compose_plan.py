"""Open local native sources from a portable composition plan."""

import json
from contextlib import ExitStack
from pathlib import Path

from .archive import ArchiveReader, _separate_paths
from .compose import TensorSelection, compose_archive
from .format import (
    MAX_INDEX_BYTES,
    ArchiveError,
    IntegrityError,
    _finite_float,
    _no_duplicate_fields,
    _reject_constant,
    check_name,
)
from .shards import ShardedArchiveReader, _assert_unchanged, _regular_file


def _read_document(path):
    file, snapshot = _regular_file(path)
    with file:
        if not 2 <= snapshot.st_size <= MAX_INDEX_BYTES:
            raise ArchiveError("Composition plan is outside its size limit")
        data = file.read(snapshot.st_size)
        _assert_unchanged(
            file, snapshot, "Composition plan changed during read"
        )
    if len(data) != snapshot.st_size:
        raise IntegrityError("Truncated composition plan")
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicate_fields,
            parse_float=_finite_float,
            parse_constant=_reject_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ArchiveError(f"Invalid composition plan: {error}") from error


def _selections(document):
    required = {"version", "sources", "tensors"}
    if not isinstance(document, dict) or document.keys() not in (
        required,
        required | {"state_metadata"},
    ):
        raise ArchiveError(
            "Composition plan requires version, sources, and tensors"
        )
    if type(document["version"]) is not int or document["version"] != 1:
        raise ArchiveError("Unsupported composition plan version")
    sources = document["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ArchiveError(
            "Composition plan requires at least one named source"
        )
    for label, source in sources.items():
        check_name(label)
        if not isinstance(source, dict) or source.get("format") not in (
            "archive",
            "shards",
        ):
            raise ArchiveError(
                f"Invalid format for composition source {label!r}"
            )
        fingerprint = (
            "index_sha256"
            if source["format"] == "archive"
            else "manifest_sha256"
        )
        fields = {"format", "path", fingerprint}
        if not {"format", "path"} <= source.keys() <= fields or not isinstance(
            source["path"], str
        ):
            raise ArchiveError(
                f"Invalid composition source descriptor for {label!r}"
            )
    tensors = document["tensors"]
    if not isinstance(tensors, list) or not tensors:
        raise ArchiveError("Composition plan requires a nonempty tensor list")
    selections = []
    fields = {"source", "tensor", "output"}
    for record in tensors:
        if not isinstance(record, dict) or record.keys() not in (
            fields,
            fields | {"sha256"},
        ):
            raise ArchiveError("Invalid composition tensor descriptor")
        check_name(record["source"])
        check_name(record["tensor"])
        check_name(record["output"])
        if record["source"] not in sources:
            raise ArchiveError(
                f"Unknown composition source {record['source']!r}"
            )
        selections.append(TensorSelection(**record))
    return sources, selections


def _local_source(parent, value):
    relative = Path(value)
    if (
        not relative.parts
        or relative.is_absolute()
        or ".." in relative.parts
        or any(char in value for char in ("\\", "\0", ":"))
    ):
        raise ArchiveError(
            "Composition source paths must be relative to the plan directory"
        )
    path = (parent / relative).resolve(strict=True)
    if not path.is_relative_to(parent):
        raise ArchiveError("Composition source path leaves the plan directory")
    return path


def compose_from_plan(
    plan,
    destination,
    *,
    compression,
    source_keys,
    encryption_key,
    plaintext_output,
):
    plan, destination = Path(plan), Path(destination)
    _separate_paths(plan, destination)
    document = _read_document(plan)
    descriptors, selections = _selections(document)
    if source_keys.keys() - descriptors.keys():
        raise ValueError(
            "Source keys contain unknown composition source labels"
        )
    readers = {}
    parent = plan.parent.resolve(strict=True)
    with ExitStack() as inputs:
        for label in dict.fromkeys(
            selection.source for selection in selections
        ):
            description = descriptors[label]
            path = _local_source(parent, description["path"])
            _separate_paths(path, destination)
            key = source_keys.get(label)
            if description["format"] == "archive":
                file, _ = _regular_file(path)
                inputs.enter_context(file)
                reader = ArchiveReader._from_stream(
                    file,
                    key,
                    expected_index_sha256=description.get("index_sha256"),
                )
            else:
                reader = ShardedArchiveReader(
                    path,
                    encryption_key=key,
                    expected_manifest_sha256=description.get("manifest_sha256"),
                )
            readers[label] = inputs.enter_context(reader)
        return compose_archive(
            destination,
            readers,
            selections,
            compression=compression,
            state_metadata=document.get("state_metadata"),
            encryption_key=encryption_key,
            plaintext_output=plaintext_output,
        )
