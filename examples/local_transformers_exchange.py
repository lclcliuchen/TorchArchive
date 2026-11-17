"""Round-trip a sharded Llama and a local vocabulary through TorchArchive."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from torcharchive import (
    ArchiveReader,
    export_safetensors_index,
    fingerprint_safetensors_index,
    import_safetensors_index,
)

INDEX = "model.safetensors.index.json"
WORDS = (
    ("red", "blue", "purple"),
    ("yellow", "red", "orange"),
    ("blue", "yellow", "green"),
)
PROMPTS = [f"{a} and {b} make" for a, b, _ in WORDS] + [
    f"{b} and {a} make" for a, b, _ in WORDS
]


def vocabulary():
    vocabulary = ["[UNK]", "[PAD]", "[EOS]", "and", "make"]
    vocabulary.extend(sorted({word for row in WORDS for word in row}))
    backend = Tokenizer(
        models.WordLevel(
            vocab={word: i for i, word in enumerate(vocabulary)},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        model_max_length=16,
    )


def encode(tokenizer):
    return tokenizer(
        PROMPTS, return_tensors="pt", return_token_type_ids=False
    ).input_ids


def train(tokenizer):
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        tie_word_embeddings=True,
        bos_token_id=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(config).train()
    ids = encode(tokenizer)
    labels = torch.tensor(
        tokenizer.convert_tokens_to_ids([word for _, _, word in WORDS] * 2)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=ids).logits[:, -1]
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
    return model.eval()


def describe(folder):
    index = folder / INDEX
    records = fingerprint_safetensors_index(index)
    assert len(records["shard_header_sha256"]) > 1
    return records


def exchange(model, tokenizer, source, package, archive):
    model.save_pretrained(source, max_shard_size=12288, safe_serialization=True)
    tokenizer.save_pretrained(source)

    pins = describe(source)
    state = model.state_dict()
    stored = pins["tensor_sha256"]
    # Transformers saves the shared embedding only once. Require the
    # omitted name to match the exact topology of this decoder.
    assert set(state) - set(stored) == {"lm_head.weight"}
    assert model.lm_head.weight is model.model.embed_tokens.weight
    for name, digest in stored.items():
        raw = state[name].contiguous().numpy().tobytes()
        assert hashlib.sha256(raw).hexdigest() == digest
    import_safetensors_index(
        source / INDEX, archive, compression="zlib", **pins
    )

    # Configuration and vocabulary are external assets. Open both from
    # the source folder and publish them beside the new shard index.
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    reopened = AutoTokenizer.from_pretrained(source, local_files_only=True)
    assert reopened.get_vocab() == tokenizer.get_vocab()
    config.save_pretrained(package)
    reopened.save_pretrained(package)
    export_safetensors_index(archive, package / INDEX, max_shard_bytes=16384)
    destination = describe(package)
    assert destination["tensor_sha256"] == stored
    return pins, destination


def restore(package, archive):
    config = AutoConfig.from_pretrained(package, local_files_only=True)
    local = AutoModelForCausalLM.from_config(
        config, attn_implementation="eager"
    ).eval()
    embedding = local.get_input_embeddings().weight
    assert local.get_output_embeddings().weight is embedding
    with ArchiveReader(archive) as reader:
        # The output head is covered through the shared embedding object.
        assert set(reader) == set(local.state_dict()) - {"lm_head.weight"}
        reader.load_into_module(local, names=list(reader))
    assert local.get_output_embeddings().weight is embedding
    assert local.get_input_embeddings().weight is embedding
    return local


def cached_steps(model, tokenizer):
    # Use fresh prompts of different lengths to exercise masking, position
    # updates and two consecutive cache extensions after restoration.
    prompts = ["red and green", "blue and purple make", "yellow"]
    batch = tokenizer(
        prompts,
        padding=True,
        padding_side="left",
        return_tensors="pt",
        return_token_type_ids=False,
    )
    ids, mask = batch.input_ids, batch.attention_mask
    assert (mask[:, -1] == 1).all() and not mask[:, 0].all()
    assert not (ids == tokenizer.unk_token_id).any()
    predictions = []
    result = model(input_ids=ids, attention_mask=mask, use_cache=True)
    for _ in range(2):
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat((ids, token), dim=1)
        mask = torch.cat((mask, torch.ones_like(token)), dim=1)
        result = model(
            input_ids=token,
            attention_mask=mask,
            past_key_values=result.past_key_values,
            use_cache=True,
        )
        assert result.past_key_values.get_seq_length() == ids.shape[1]
        full = model(input_ids=ids, attention_mask=mask, use_cache=False)
        torch.testing.assert_close(
            result.logits[:, -1], full.logits[:, -1], rtol=1e-5, atol=1e-6
        )
        predictions.append(result.logits[:, -1])
    return ids, torch.stack(predictions)


@torch.inference_mode()
def verify(model, tokenizer, package, local):
    decoder = AutoModelForCausalLM.from_pretrained(
        package,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    loaded = AutoTokenizer.from_pretrained(package, local_files_only=True)
    ids = encode(loaded)
    assert loaded.get_vocab() == tokenizer.get_vocab()
    assert torch.equal(ids, encode(tokenizer))
    assert not (ids == loaded.unk_token_id).any()
    expected = model(input_ids=ids).logits
    completed, cached = cached_steps(model, tokenizer)
    for candidate in (decoder, local):
        assert (
            candidate.get_output_embeddings().weight
            is candidate.get_input_embeddings().weight
        )
        actual = candidate(input_ids=ids).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        returned, scores = cached_steps(candidate, loaded)
        assert torch.equal(completed, returned)
        torch.testing.assert_close(scores, cached, rtol=0, atol=0)
    outputs = loaded.convert_ids_to_tokens(expected[:, -1].argmax(-1).tolist())
    return {
        "next_words": dict(zip(PROMPTS, outputs, strict=True)),
        "training_prompts": len(PROMPTS),
        "logits_per_decoder": expected.numel(),
        "logits_sha256": hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
        "token_ids_equal": True,
        "cache_steps": cached.shape[0],
        "cache_prompts": cached.shape[1],
        "cached_logits_per_decoder": cached.numel(),
        "cached_logits_sha256": hashlib.sha256(
            cached.numpy().tobytes()
        ).hexdigest(),
        "embedding_tie_preserved": True,
        "inference_matches": True,
    }


def main():
    torch.set_num_threads(1)
    torch.manual_seed(527)
    tokenizer = vocabulary()
    model = train(tokenizer)
    with TemporaryDirectory(prefix="torcharchive-text-") as root:
        folder = Path(root)
        package, archive = folder / "package", folder / "language.tza"
        with TemporaryDirectory(dir=root) as source:
            before, after = exchange(
                model, tokenizer, Path(source), package, archive
            )
        # Inference must work after the input shard directory disappears.
        local = restore(package, archive)
        result = verify(model, tokenizer, package, local)
        print(
            json.dumps(
                {
                    "archive_bytes": archive.stat().st_size,
                    "source_shards": len(before["shard_header_sha256"]),
                    "exported_shards": len(after["shard_header_sha256"]),
                    "matched_tensor_hashes": len(before["tensor_sha256"]),
                    "input_index_sha256": before["expected_index_sha256"],
                    "output_index_sha256": after["expected_index_sha256"],
                    **result,
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
