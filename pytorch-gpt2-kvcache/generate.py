"""
Text Generation with KV Cache - PyTorch Implementation
-------------------------------------------------------
Efficient token-by-token text generation with KV cache.
"""

import json
import os
import time
from typing import Optional, Set

import torch
from huggingface_hub import hf_hub_download

from attention import KVCache
from model import GPT2
from tokenizer import load_gpt2_tokenizer


def _sum_torch_bytes(obj, seen: set) -> int:
    if isinstance(obj, torch.Tensor):
        obj_id = id(obj)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple, set)):
        return sum(_sum_torch_bytes(item, seen) for item in obj)
    if isinstance(obj, dict):
        return sum(_sum_torch_bytes(value, seen) for value in obj.values())
    if hasattr(obj, "__dict__"):
        return _sum_torch_bytes(vars(obj), seen)
    return 0


def _sum_torch_params(obj, seen: set) -> int:
    if isinstance(obj, torch.Tensor):
        obj_id = id(obj)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        return obj.numel()
    if isinstance(obj, (list, tuple, set)):
        return sum(_sum_torch_params(item, seen) for item in obj)
    if isinstance(obj, dict):
        return sum(_sum_torch_params(value, seen) for value in obj.values())
    if hasattr(obj, "__dict__"):
        return _sum_torch_params(vars(obj), seen)
    return 0


def _format_bytes(num_bytes: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0


def _load_config_json(repo_id: str) -> dict:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    local_dir = os.path.join(repo_root, "models", repo_id)
    config_path = os.path.join(local_dir, "config.json")
    if not os.path.exists(config_path):
        os.makedirs(local_dir, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            local_dir=local_dir,
        )
    with open(config_path, "r", encoding="utf-8") as config_file:
        return json.load(config_file)


def generate_text(
    prompt: str,
    stop_tokens: Optional[list] = None,
    repo_id: str = "openai-community/gpt2",
    max_new_tokens: int = 50,
    dtype: torch.dtype = torch.float16,
    profile: bool = False,
    verbose: bool = False,
) -> str:
    """
    Generate text from a prompt using GPT-2 with KV cache.

    This implementation uses a KV cache to store keys and values from past tokens,
    computing attention only for the new token (O(N) complexity per token instead
    of O(N^2) for the naive approach).

    Args:
        prompt: Starting text
        stop_tokens: List of tokens that stop generation
        repo_id: HuggingFace model identifier
        max_new_tokens: Maximum tokens to generate
        dtype: PyTorch dtype for model weights
        profile: If True, print memory and timing stats
        verbose: If True, print model config and parameter counts

    Returns:
        Complete text (prompt + generated text)
    """
    # Load tokenizer and model
    tokenizer = load_gpt2_tokenizer(repo_id=repo_id)
    model = GPT2.from_pretrained(repo_id=repo_id, dtype=dtype)
    torch_bytes = _sum_torch_bytes(model, set()) if profile else 0
    total_params = _sum_torch_params(model, set()) if verbose else 0

    if verbose:
        config_json = _load_config_json(repo_id)
        token_params = model.token_embedding_weight.numel()
        position_params = model.positional_embedding_weight.numel()
        layers_total = 0
        for layer in model.layers:
            layers_total += (
                layer.layer_norm1_weight.numel()
                + layer.layer_norm1_bias.numel()
                + layer.attention.qkv_weight.numel()
                + layer.attention.qkv_bias.numel()
                + layer.attention.out_weight.numel()
                + layer.attention.out_bias.numel()
                + layer.layer_norm2_weight.numel()
                + layer.layer_norm2_bias.numel()
                + layer.mlp.fc1_weight.numel()
                + layer.mlp.fc1_bias.numel()
                + layer.mlp.fc2_weight.numel()
                + layer.mlp.fc2_bias.numel()
            )
        per_layer_params = layers_total // model.config.num_layers
        final_ln_params = model.layer_norm_weight.numel() + model.layer_norm_bias.numel()
        output_tied = model.output_layer_weight is model.token_embedding_weight
        output_params = 0 if output_tied else model.output_layer_weight.numel()

        print("\n--- Model config (config.json) ---")
        print(json.dumps(config_json, indent=2, sort_keys=True, ensure_ascii=True))
        print("\n--- Model stats ---")
        print(f"Repo id: {repo_id}")
        print(f"Dtype: {model.token_embedding_weight.dtype}")
        print(f"Vocab size: {model.config.vocab_size}")
        print(f"Context window: {model.config.context_window_size}")
        print(f"Embedding dim: {model.config.embedding_dimension}")
        print(f"Layers: {model.config.num_layers}")
        print(f"Heads: {model.config.num_heads}")
        print(
            f"Params embeddings: {token_params + position_params:,} "
            f"(token: {token_params:,}, position: {position_params:,})"
        )
        print(
            f"Params per layer: {per_layer_params:,} "
            f"(x {model.config.num_layers} = {layers_total:,})"
        )
        print(f"Params final layer norm: {final_ln_params:,}")
        if output_tied:
            print("Output projection: tied to token embeddings")
        else:
            print(f"Output projection params: {output_params:,}")
        print(f"Params total: {total_params:,}")

    # Tokenize prompt
    input_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.int64)
    if input_ids.shape[0] > model.config.context_window_size:
        print(
            f"Prompt longer than {model.config.context_window_size} tokens; "
            "truncating to the most recent tokens."
        )
        input_ids = input_ids[-model.config.context_window_size:]

    # Limit generation to remaining context window
    remaining = model.config.context_window_size - input_ids.shape[0]
    if max_new_tokens > remaining:
        print(
            f"Limiting generation to {max(remaining, 0)} tokens "
            f"to fit the {model.config.context_window_size}-token context window."
        )
        max_new_tokens = max(remaining, 0)

    # Prepare stop conditions
    stop_token_ids: Set[int] = set()
    stop_token_texts: Set[str] = set()
    if stop_tokens:
        for token in stop_tokens:
            ids = tokenizer.encode(token)
            if len(ids) == 1:
                stop_token_ids.add(ids[0])
            stop_token_texts.add(token)

    print(f"{prompt}", end="", flush=True)

    # Prefill with KV cache
    cache = KVCache(model.config.num_layers)

    with torch.no_grad():
        start_prefill = time.perf_counter()
        logits = model.forward(input_ids, cache, position_offset=0)
        prefill_time = time.perf_counter() - start_prefill
        next_logits = logits[-1]

        # Generate token-by-token with streaming output
        generated_tokens = []
        token_times = []
        start_gen = time.perf_counter()

        for step in range(max_new_tokens):
            next_token = int(torch.argmax(next_logits).item())
            token_text = tokenizer.decode([next_token])
            print(f"{token_text}", end="", flush=True)
            generated_tokens.append(next_token)

            # Stop on EOS or explicit stop tokens
            if next_token == 50256 or (
                stop_tokens
                and (next_token in stop_token_ids or token_text.strip() in stop_token_texts)
            ):
                break

            # Avoid extra forward on last step
            if step == max_new_tokens - 1:
                break

            step_start = time.perf_counter() if profile else None
            position = len(input_ids) + len(generated_tokens) - 1
            next_logits = model.forward(
                torch.tensor([next_token], dtype=torch.int64),
                cache,
                position_offset=position,
            )[0]
            if profile:
                token_times.append(time.perf_counter() - step_start)

        gen_time = time.perf_counter() - start_gen

    print()  # newline

    # Stats
    num_new = len(generated_tokens)
    print(f"\n--- Stats ---")
    print(f"Prefill ({len(input_ids)} tokens): {prefill_time * 1000:.1f} ms")
    print(f"Generation ({num_new} tokens): {gen_time * 1000:.1f} ms")
    if num_new > 0:
        print(f"Per-token: {gen_time * 1000 / num_new:.1f} ms/token")

    if profile:
        print("\n--- Profile ---")
        print(f"Parameter memory: {_format_bytes(torch_bytes)}")
        print(f"TTFT: {prefill_time * 1000:.1f} ms")
        if token_times:
            avg_tps = len(token_times) / sum(token_times)
            rates = [1.0 / t for t in token_times if t > 0]
            min_tps = min(rates)
            max_tps = max(rates)
            print(f"Tokens/s avg/min/max: {avg_tps:.2f} / {min_tps:.2f} / {max_tps:.2f}")
        else:
            print("Tokens/s avg/min/max: n/a")

    # Complete text
    output_ids = torch.cat([input_ids, torch.tensor(generated_tokens, dtype=torch.int64)])
    complete_text = tokenizer.decode(output_ids.tolist(), skip_special_tokens=True)
    return complete_text
