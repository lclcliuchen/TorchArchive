import pytest
import torch

from torcharchive import (
    ArchiveError,
    ArchiveReader,
    IntegrityError,
    _module_select,
    save_state_dict,
)


def _model(*, mixed=False):
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(3, 4)
    model.encoder_aux = torch.nn.Linear(3, 4)
    device = "meta" if mixed else "cpu"
    model.embedding = torch.nn.Embedding(7, 4, device=device)
    model.head = torch.nn.Linear(4, 7, bias=False, device=device)
    model.head.weight = model.embedding.weight
    model.head.weight.requires_grad_(False)
    model.register_buffer("scratch", torch.zeros(1), persistent=False)
    return model


def test_selective_load_preserves_existing_identity_and_hydrates_tied_meta_state(
    tmp_path,
):
    path = tmp_path / "model.tza"
    original = _model().state_dict()
    save_state_dict(original, path, compression="zlib")
    model = _model(mixed=True)
    weight, bias = model.encoder.weight, model.encoder.bias
    before_bias = bias.detach().clone()
    aux = model.encoder_aux.weight.detach().clone()
    scratch = model.scratch

    with ArchiveReader(path, prefetch_workers=2) as archive:
        result = archive.load_into_module(
            model,
            names=["encoder.weight", "head.weight"],
            device_map={"encoder": "cpu", "head.weight": "cpu:0"},
        )

    assert result is model and model.encoder.weight is weight
    assert model.encoder.bias is bias and model.scratch is scratch
    assert model.embedding.weight is model.head.weight
    assert (
        not model.head.weight.requires_grad
        and model.head.weight.device.type == "cpu"
    )
    torch.testing.assert_close(model.encoder.weight, original["encoder.weight"])
    torch.testing.assert_close(model.head.weight, original["head.weight"])
    torch.testing.assert_close(model.encoder.bias, before_bias)
    torch.testing.assert_close(model.encoder_aux.weight, aux)


def test_prefixes_match_complete_path_segments_and_allow_missing_other_state(
    tmp_path,
):
    path = tmp_path / "encoder.tza"
    semantically_loaded = _model()
    state = semantically_loaded.state_dict()
    for name in list(state):
        if not name.startswith("encoder."):
            del state[name]
    save_state_dict(state, path)
    target = _model(mixed=True)
    auxiliary = target.encoder_aux.weight.detach().clone()
    with ArchiveReader(path) as archive:
        archive.load_into_module(target, prefixes="encoder")
    assert target.embedding.weight.is_meta
    torch.testing.assert_close(target.encoder_aux.weight, auxiliary)
    inputs = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.testing.assert_close(
        target.encoder(inputs),
        semantically_loaded.encoder(inputs),
        rtol=0,
        atol=0,
    )


def test_single_archived_alias_materializes_all_tied_registrations(tmp_path):
    path = tmp_path / "head.tza"
    source = _model().head.weight
    save_state_dict({"head.weight": source}, path)
    target = _model(mixed=True)
    with ArchiveReader(path) as archive:
        archive.load_into_module(target, names="head.weight", device="cpu:0")
    assert target.head.weight is target.embedding.weight
    torch.testing.assert_close(target.head.weight, source, rtol=0, atol=0)


def test_zero_stride_single_element_and_empty_target_keep_storage(tmp_path):
    path = tmp_path / "buffers.tza"
    save_state_dict(
        {"single": torch.tensor([9.0]), "empty": torch.empty(0)}, path
    )
    target = torch.nn.Module()
    underlying = torch.tensor([2.0])
    single = underlying.as_strided((1,), (0,))
    empty = torch.empty(0)
    target.register_buffer("single", single)
    target.register_buffer("empty", empty)
    with ArchiveReader(path) as archive:
        archive.load_into_module(target)
    assert target.single is single and target.empty is empty
    assert target.single.stride() == (0,) and underlying.item() == 9.0


def test_floating_policy_streams_and_casts_only_the_selected_parameter(
    tmp_path, monkeypatch
):
    path = tmp_path / "float.tza"
    saved = torch.linspace(-1, 2, (1 << 19) + 3, dtype=torch.float32)
    save_state_dict({"weight": saved}, path, compression="zlib")
    target = torch.nn.Module()
    target.register_parameter(
        "weight",
        torch.nn.Parameter(torch.zeros_like(saved, dtype=torch.float64)),
    )
    weight = target.weight
    decoded = ArchiveReader._decoded_chunks

    def split_decoded(*args, **kwargs):
        for data in decoded(*args, **kwargs):
            yield data[:1]
            if len(data) > 1:
                yield data[1:]

    monkeypatch.setattr(ArchiveReader, "_decoded_chunks", split_decoded)
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="dtype differs"):
            archive.load_into_module(target)
        assert not torch.count_nonzero(target.weight)
        archive.load_into_module(target, dtype_policy="floating")

    assert target.weight is weight and target.weight.dtype == torch.float64
    torch.testing.assert_close(
        target.weight, saved.to(torch.float64), rtol=0, atol=0
    )


def test_floating_policy_rejects_integer_cast_and_preflight_opens_no_payloads(
    tmp_path, monkeypatch
):
    path = tmp_path / "wrong.tza"
    original = _model().state_dict()
    original["encoder.weight"] = original["encoder.weight"].to(torch.int32)
    save_state_dict(original, path)
    target = _model()
    before = target.encoder.weight.detach().clone()

    def unread(*args):
        pytest.fail("Policy validation must finish before reading any tensor")

    monkeypatch.setattr(ArchiveReader, "_visit_payloads", unread)
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="dtype differs"):
            archive.load_into_module(
                target, names="encoder.weight", dtype_policy="floating"
            )
        with pytest.raises(ArchiveError, match="unknown module state path"):
            archive.load_into_module(
                target, names="encoder.bias", device_map={"extra": "cpu"}
            )
        with pytest.raises(ArchiveError, match="state keys differ"):
            archive.load_into_module(target, names="missing")
    torch.testing.assert_close(target.encoder.weight, before)


def test_tied_alias_outside_selection_is_verified_before_any_publication(
    tmp_path,
):
    path = tmp_path / "bad.tza"
    save_state_dict(_model().state_dict(), path)
    with ArchiveReader(path) as archive:
        offset = archive.info("embedding.weight").offset
    with path.open("r+b") as file:
        file.seek(offset)
        value = file.read(1)
        file.seek(offset)
        file.write(bytes([value[0] ^ 1]))
    target = _model(mixed=True)
    weight = target.encoder.weight
    value = weight.detach().clone()
    tied = target.head.weight
    with ArchiveReader(path) as archive:
        with pytest.raises(IntegrityError, match="embedding.weight.*SHA-256"):
            archive.load_into_module(
                target, names=["encoder.weight", "head.weight"]
            )
    assert target.encoder.weight is weight
    assert (
        target.head.weight is target.embedding.weight is tied and tied.is_meta
    )
    torch.testing.assert_close(target.encoder.weight, value)


def test_after_partial_apply_failure_values_and_registration_roll_back(
    tmp_path, monkeypatch
):
    path = tmp_path / "model.tza"
    save_state_dict(_model().state_dict(), path)
    target = _model(mixed=True)
    first, second = target.encoder.weight, target.encoder.bias
    originals = first.detach().clone(), second.detach().clone()
    ties = target.head.weight
    copy = _module_select._copy_into
    failed = False

    def fail_second(tensor, chunks):
        nonlocal failed
        if tensor is second and not failed:
            failed = True
            tensor[0] = 123
            raise OSError("synthetic destination failure")
        return copy(tensor, chunks)

    monkeypatch.setattr(_module_select, "_copy_into", fail_second)
    with ArchiveReader(path) as archive:
        with pytest.raises(OSError, match="synthetic destination failure"):
            archive.load_into_module(
                target, names=["encoder.weight", "encoder.bias", "head.weight"]
            )
    assert target.encoder.weight is first and target.encoder.bias is second
    assert (
        target.head.weight is target.embedding.weight is ties and ties.is_meta
    )
    for parameter, original in zip((first, second), originals):
        torch.testing.assert_close(parameter, original, rtol=0, atol=0)


def test_tied_device_rule_conflicts_are_rejected_before_allocation(
    tmp_path, monkeypatch
):
    path = tmp_path / "model.tza"
    save_state_dict(_model().state_dict(), path)
    target = _model(mixed=True)
    tied = target.head.weight
    monkeypatch.setattr(_module_select, "_destination", torch.device)
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="different devices"):
            archive.load_into_module(
                target,
                names="head.weight",
                device_map={"head": "cuda:0", "embedding": "cpu"},
            )
    assert (
        target.head.weight is target.embedding.weight is tied and tied.is_meta
    )


def test_distinct_unselected_view_sharing_selected_storage_is_rejected(
    tmp_path,
):
    path = tmp_path / "weight.tza"
    save_state_dict({"first": torch.ones(3)}, path)
    target = torch.nn.Module()
    storage = torch.zeros(4)
    target.register_buffer("first", storage[:3])
    target.register_buffer("second", storage[1:])
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="share storage"):
            archive.load_into_module(target, names="first")
    torch.testing.assert_close(storage, torch.zeros(4))


def test_overlapping_foreign_memory_in_distinct_storage_is_rejected(tmp_path):
    path = tmp_path / "weight.tza"
    save_state_dict({"first": torch.ones(3)}, path)
    target = torch.nn.Module()
    memory = bytearray(16)
    first = torch.frombuffer(memory, dtype=torch.float32, count=3)
    second = torch.frombuffer(memory, dtype=torch.float32, offset=4, count=3)
    assert first.untyped_storage() is not second.untyped_storage()
    target.register_buffer("first", first)
    target.register_buffer("second", second)
    with ArchiveReader(path) as archive:
        with pytest.raises(ArchiveError, match="overlapping allocations"):
            archive.load_into_module(target, names="first")
    assert memory == bytearray(16)


def test_encrypted_source_uses_authenticated_journals_with_a_fresh_key(
    tmp_path, monkeypatch
):
    framing = pytest.importorskip("torcharchive._aead")
    path = tmp_path / "model.tze"
    key = bytes(range(32))
    original = _model().state_dict()
    save_state_dict(original, path, encryption_key=key)
    target = _model()
    actual = _module_select._Journal.seal
    sealed_keys = []

    def inspect(journal):
        actual(journal)
        journal.file.seek(0)
        assert (
            journal.file.read(len(framing.ENCRYPTED_MAGIC))
            == framing.ENCRYPTED_MAGIC
        )
        sealed_keys.append(journal.key)

    monkeypatch.setattr(_module_select._Journal, "seal", inspect)
    with ArchiveReader(path, encryption_key=key) as archive:
        archive.load_into_module(target, prefixes="encoder")
    assert len(sealed_keys) == 2 and sealed_keys[0] != key
    torch.testing.assert_close(
        target.encoder.weight, original["encoder.weight"]
    )


@pytest.mark.parametrize("encrypted", [False, True])
def test_selective_meta_replacements_need_no_temporary_journal(
    tmp_path, monkeypatch, encrypted
):
    if encrypted:
        pytest.importorskip("cryptography")
    key = b"j" * 32 if encrypted else None
    path = tmp_path / "model.tza"
    source = _model().state_dict()
    save_state_dict(source, path, encryption_key=key)
    target = _model(mixed=True)
    original_encoder = target.encoder.weight

    def no_temp(*args, **kwargs):
        pytest.fail("Fresh replacements must not need a temporary file")

    monkeypatch.setattr(_module_select.tempfile, "TemporaryFile", no_temp)
    with ArchiveReader(path, encryption_key=key) as archive:
        archive.load_into_module(
            target,
            names=["head.weight"],
            max_journal_bytes=0,
            journal_dir=tmp_path / "unused",
        )
    assert target.encoder.weight is original_encoder
    assert target.head.weight is target.embedding.weight
    assert torch.equal(target.head.weight, source["head.weight"])
    assert not target.head.weight.requires_grad


@pytest.mark.parametrize("encrypted", [False, True])
def test_module_journal_budget_charges_target_dtype_and_tied_values_once(
    tmp_path, monkeypatch, encrypted
):
    import os

    crypto = pytest.importorskip("torcharchive._aead") if encrypted else None
    key = b"q" * 32 if encrypted else None
    path, scratch = tmp_path / "model", tmp_path / "tmp"
    scratch.mkdir()
    source = _model().state_dict()
    save_state_dict(source, path, encryption_key=key)
    target = _model().double()
    target.head.weight = target.embedding.weight
    expected = source["head.weight"].double()
    before = target.head.weight.detach().clone()
    file_bytes = (
        expected.nbytes
        if crypto is None
        else crypto._physical_size(expected.nbytes)
    )
    required = 2 * file_bytes
    directories, lengths = [], []
    alloc = _module_select.tempfile.TemporaryFile
    seal = _module_select._Journal.seal

    def track_allocation(*args, **kwargs):
        directories.append(kwargs["dir"])
        return alloc(*args, **kwargs)

    def track_seal(journal):
        seal(journal)
        lengths.append(os.fstat(journal.file.fileno()).st_size)

    monkeypatch.setattr(
        _module_select.tempfile, "TemporaryFile", track_allocation
    )
    monkeypatch.setattr(_module_select._Journal, "seal", track_seal)
    with ArchiveReader(path, encryption_key=key) as archive:
        options = {
            "names": ["head.weight", "embedding.weight"],
            "journal_dir": scratch,
            "dtype_policy": "floating",
        }
        with monkeypatch.context() as patch:

            def no_payload(*args, **kwargs):
                pytest.fail(
                    "An over-budget module plan started reading payloads"
                )

            patch.setattr(archive, "_visit_module_payloads", no_payload)
            with pytest.raises(
                ArchiveError, match=f"requires {required} journal bytes"
            ):
                archive.load_into_module(
                    target, max_journal_bytes=required - 1, **options
                )
        assert directories == [] and torch.equal(target.head.weight, before)
        archive.load_into_module(target, max_journal_bytes=required, **options)
    assert directories == [scratch, scratch]
    assert lengths == [file_bytes, file_bytes]
    assert list(scratch.iterdir()) == []
    assert target.embedding.weight is target.head.weight
    torch.testing.assert_close(target.head.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape,memory_format",
    [
        ((3, 8, 13, 15), torch.channels_last),
        ((2, 3, 7, 9, 11), torch.channels_last_3d),
    ],
)
@pytest.mark.parametrize("sharded", [False, True])
def test_selective_channels_last_meta_materialization_keeps_tied_layout(
    tmp_path, monkeypatch, shape, memory_format, sharded
):
    from torcharchive import ShardedArchiveReader, split_archive

    path, manifest = tmp_path / "model.tza", tmp_path / "model.tzm"
    expected = torch.randn(shape).contiguous(memory_format=memory_format)
    save_state_dict(
        {"features": expected, "tied": expected}, path, compression="zlib"
    )
    target = torch.nn.Module()
    value = torch.empty(shape, device="meta", memory_format=memory_format)
    target.register_buffer("features", value)
    target.register_buffer("tied", value)

    if sharded:
        split_archive(path, manifest, max_shard_bytes=expected.nbytes)
        reader = ShardedArchiveReader(manifest)
    else:
        reader = ArchiveReader(path)

    def reject_journal(*args, **kwargs):
        pytest.fail("Channels-last meta materialization must not use journals")

    monkeypatch.setattr(
        _module_select.tempfile, "TemporaryFile", reject_journal
    )
    with reader:
        reader.load_into_module(
            target, names=["tied"], max_journal_bytes=0, decode_workers=2
        )
    assert target.features is target.tied
    assert target.features.is_contiguous(memory_format=memory_format)
    assert target.features.stride() == value.stride()
    torch.testing.assert_close(target.features, expected, rtol=0, atol=0)


def test_selective_channels_last_cpu_load_preserves_shared_storage_and_unused_slice(
    tmp_path,
):
    shape = (2, 4, 8, 9)
    state = torch.rand(shape)
    expected = torch.nn.Module()
    expected.register_buffer("chosen", state)
    expected.register_buffer("untouched", state + 1)
    expected.register_buffer("tied", state)
    path = tmp_path / "model.tza"
    save_state_dict(expected.state_dict(), path)

    full = torch.full((4, 4, 8, 9), -7.0).contiguous(
        memory_format=torch.channels_last
    )
    target = torch.nn.Module()
    changed, untouched = full[:2], full[2:]
    target.register_buffer("chosen", changed)
    target.register_buffer("untouched", untouched)
    target.register_buffer("tied", changed)
    pointer = full.data_ptr()
    assert changed.is_contiguous(memory_format=torch.channels_last)

    with ArchiveReader(path) as reader:
        reader.load_into_module(
            target, names=["chosen"], max_journal_bytes=2 * changed.nbytes
        )
    assert target.chosen is target.tied is changed
    assert full.data_ptr() == pointer
    assert torch.equal(changed, state) and torch.all(untouched == -7)


def test_channels_last_selective_load_rolls_back_logical_bytes_after_partial_copy(
    tmp_path, monkeypatch
):
    path = tmp_path / "model.tza"
    original = torch.randn((3, 32, 64, 64)).contiguous(
        memory_format=torch.channels_last
    )
    target = torch.nn.Module()
    target.register_buffer(
        "samples", original.clone(memory_format=torch.preserve_format)
    )
    same = target.samples
    pointer = same.data_ptr()
    save_state_dict({"samples": original * 2}, path, compression="zlib")
    copy = _module_select._copy_cpu_blocks
    calls = 0

    def reject_copy_after_partial_write(destination, chunks):
        nonlocal calls
        calls += 1
        if calls == 1:
            destination[0, :, :, :].fill_(3)
            raise OSError("channels-last destination copy interrupted")
        copy(destination, chunks)

    monkeypatch.setattr(
        _module_select, "_copy_cpu_blocks", reject_copy_after_partial_write
    )
    with ArchiveReader(path) as reader:
        with pytest.raises(OSError, match="destination copy interrupted"):
            reader.load_into_module(
                target, max_journal_bytes=2 * original.nbytes
            )
    assert calls == 2
    assert target.samples is same and same.data_ptr() == pointer
    assert same.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(same, original, rtol=0, atol=0)
