# Exchange checkpoints with Tensorizer 2.x

Convert between native v2 archives and supported CoreWeave Tensorizer wire
checkpoints. The import and export commands check version, shape, and the
integrity information carried by the source format.

## Import a Tensorizer 2.x checkpoint

Use `import-legacy` to stream materialized tensors from the earlier
CoreWeave format into the current archive. The importer validates the legacy
directory, tensor headers, payload lengths, SHA-256, and recorded CRC32 before
publishing the output. Compatibility has been checked against checkpoints
emitted by Tensorizer 2.12.1 in wire versions 1, 2, and 5. The reader also
accepts materialized dense records in version 4.

```sh
tensorizer import-legacy legacy.tensors model.tza --compression zlib
tensorizer import-legacy legacy.tensors model.tze layer.weight --key-file model.key
```

```python
from tensorizer import LegacyArchiveReader, migrate_legacy_archive

with LegacyArchiveReader("legacy.tensors") as source:
    source.verify(["layer.weight"])
    weight = source["layer.weight"]

migrate_legacy_archive("legacy.tensors", "model.tza", names=["layer.weight"])
```

Use `--http` or `--s3` to migrate directly from a remote object to a local
archive. The legacy reader validates the directory and headers, and transfers
only the selected tensor payloads. HTTP reads use a pinned strong ETag. S3
reads pin the object version when the service provides one and check its ETag.
Python exposes the same transport flags on both legacy entry points.

```sh
tensorizer import-legacy s3://bucket/model.tensors encoder.tza encoder.weight --s3 --lazy-headers
```

For plaintext archives, `--lazy-headers` or `lazy_headers=True` validates the
complete index and file terminator, then checks individual headers on demand.
This reduces remote requests when selecting a few names. Eager validation is
the default and checks every tensor header. A lazy reader's `verify()` checks
all headers and payloads.

The key option encrypts the new archive. The legacy reader supports flat tensor
names and module parameter or buffer paths. It normalizes root-module names
such as `.weight` to standard state-dictionary names such as `weight`.
Nested containers require export through Tensorizer 2.x. Its legacy Redis key
layout uses a separate representation.
[CoreWeave Tensorizer 2.x](https://github.com/coreweave/tensorizer/tree/27ecd6d44e7cad112070ce8ab2660a48213a63f0)

### Import an encrypted checkpoint

Install the `legacy-encryption` extra and supply the original 32-byte binary key
for a Tensorizer 2.x wire-version 3, 4, or 5 archive using XSalsa20-Poly1305
blocks or sequential records. Each block in the block format is at most
2 MiB. A sequential record has one tag for the whole tensor, so the reader
authenticates it as one message before yielding bytes. Its default size limit
is 16 MiB. Set `--max-sequential-bytes` or the Python `max_sequential_bytes`
argument to budget for a larger message and the crypto backend's temporary
copies. The reader checks the first protected message on open, then verifies
the messages and complete legacy tensor digest for each selected tensor.
Encrypted wire version 5 can use wide index fields for long dimensions.

```sh
python -m pip install '.[encryption,legacy-encryption]'
tensorizer import-legacy legacy.tensors model.tze --source-key-file legacy.key
tensorizer import-legacy legacy.tensors rotated.tze --source-key-file legacy.key --key-file model.key
tensorizer import-legacy legacy.tensors rotated.tze --source-password-file legacy.pass --key-file model.key
```

Use `LegacyArchiveReader(path, encryption_key=key)` for direct reading, or
`migrate_legacy_archive(source, destination, source_encryption_key=key)` to
convert. The destination uses the current encrypted format and retains the
source key unless you supply a destination key. Use `--plaintext-output` or
`plaintext_output=True` to export an unencrypted archive. That path needs only
the `legacy-encryption` extra.

For a password-derived archive, pass `LegacyArchiveReader(path, password=value)`
or `source_password=value` to the migration API. Text values are encoded as
UTF-8. The CLI reads the password file verbatim, including any newline. Passwords
may contain 1 to 4,096 bytes. The reader requires one consistent set of
Argon2id parameters across the protected tensors and derives the key once,
with a limit of four passes and 256 MiB of memory. An exact binary source key
can read an archive whose recorded derivation cost exceeds those limits.
Password-based migration requires an explicit destination key or a plaintext
export. [PyNaCl key derivation](https://pynacl.readthedocs.io/en/latest/password_hashing/)

Legacy authentication covers the payload blocks. The legacy directory and
tensor descriptors use unkeyed hashes, so obtain the checkpoint and its
reference digest from a trusted source. The reader requires an authenticated,
nonempty payload to validate an input key or password.
[Legacy encryption specification](https://github.com/coreweave/tensorizer/blob/27ecd6d44e7cad112070ce8ab2660a48213a63f0/docs/encryption.md)

### Preserve metadata-only tensors

Wire versions 4 and 5 can store a nonempty tensor's shape and dtype without
its values. Upstream produces zero-filled CPU tensors for these records.
Opt in with `LegacyArchiveReader(path, preserve_metadata=True)` to get
PyTorch meta tensors for these descriptors. Their `info(name).metadata_only`
field is true and `info(name).stored_nbytes` is zero. Empty shapes with zero
logical bytes remain ordinary empty tensors.

```sh
tensorizer import-legacy legacy.tensors model.tza --preserve-metadata
```

Migration verifies the metadata-only record headers and stores selected
descriptors in `archive.state_metadata["__tensorizer_legacy__"]`. Its
`metadata_only` list contains the name, dtype, shape, logical byte length, and
legacy digest for each descriptor, alongside the source `wire_version`.
The destination tensor table contains only tensors with serialized values
and ordinary empty tensors. Applications loading model weights must supply
values for the metadata-only names. Use `preserve_metadata=True` in
`migrate_legacy_archive` to request the same behavior in Python.
[PyTorch meta device](https://pytorch.org/docs/stable/meta.html)

## Export a Tensorizer wire v5 checkpoint

```sh
tensorizer export-legacy model.tza checkpoint.tensors weight bias
```

`export_legacy_archive("model.tza", "checkpoint.tensors")` streams an indexed
archive into a checkpoint readable by CoreWeave's wire v5 reader. It verifies
each selected source tensor, writes legacy checksums, and replaces the local
destination only after the complete export succeeds. Use `names=` to select
records and pass `http=True`, `s3=True`, or `redis=True` for a remote source.
[Upstream writer and reader](https://github.com/coreweave/tensorizer/blob/27ecd6d44e7cad112070ce8ab2660a48213a63f0/tensorizer/serialization.py)

Dotted names are literal by default. Pass
`tensor_paths={"layer.0.weight": ["layer", 0, "weight"]}` to place selected
tensors in upstream mappings and sequences. Sequence indexes must be
consecutive from zero. Each branch uses one key type and each leaf has a
unique path. The CLI accepts the same mapping as a JSON file through
`--tensor-paths`. The file contains a state dictionary, whose wire
representation has no fields for the indexed archive's module version metadata.

Metadata-only records imported from a legacy checkpoint can be exported as
zero-byte descriptors with `preserve_metadata=True`. Upstream fills their
values with zeros when loading to CPU. This option preserves the wire
descriptors, so select only materialized tensors if downstream training
expects usable weights. Wire v5 requires at least one tensor, and the
upstream reader rejects zero-byte records with opaque dtypes such as
`bfloat16`.

Install `tensorizer[legacy-encryption]` for raw-key encrypted output with
2 MiB XSalsa20-Poly1305 blocks. An encrypted indexed source retains
encryption with its source key by default. Set `encryption_key=` to choose a
different raw destination key, or `plaintext_output=True` to explicitly
write plaintext. The CLI takes separate `--key-file` and `--output-key-file`
arguments, with `--plaintext-output` for a plaintext destination. The
1 MiB index and 128 KiB tensor header budgets also
bound the number of encrypted blocks per tensor. Wire v5 authenticates
payload blocks and stores the tensor paths and descriptors in plaintext.
[Upstream encryption format](https://github.com/coreweave/tensorizer/blob/27ecd6d44e7cad112070ce8ab2660a48213a63f0/docs/encryption.md)
