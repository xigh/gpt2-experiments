"""
Text Generation with KV Cache - NumPy Implementation
-----------------------------------------------------
Efficient token-by-token text generation with KV cache.
"""

import json
import os
import time

import numpy as np
from huggingface_hub import hf_hub_download

from attention import KVCache
from model import GPT2
from tokenizer import load_gpt2_tokenizer


def _sum_numpy_bytes(obj, seen):
    if isinstance(obj, np.ndarray):
        obj_id = id(obj)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        return obj.nbytes
    if isinstance(obj, (list, tuple, set)):
        return sum(_sum_numpy_bytes(item, seen) for item in obj)
    if isinstance(obj, dict):
        return sum(_sum_numpy_bytes(value, seen) for value in obj.values())
    if hasattr(obj, "__dict__"):
        return _sum_numpy_bytes(vars(obj), seen)
    return 0


def _sum_numpy_params(obj, seen):
    if isinstance(obj, np.ndarray):
        obj_id = id(obj)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        return obj.size
    if isinstance(obj, (list, tuple, set)):
        return sum(_sum_numpy_params(item, seen) for item in obj)
    if isinstance(obj, dict):
        return sum(_sum_numpy_params(value, seen) for value in obj.values())
    if hasattr(obj, "__dict__"):
        return _sum_numpy_params(vars(obj), seen)
    return 0


def _format_bytes(num_bytes):
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0


def _load_config_json(repo_id):
    local_dir = f"models/{repo_id}"
    config_path = os.path.join(local_dir, "config.json")
    if not os.path.exists(config_path):
        hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            local_dir=local_dir,
        )
    with open(config_path, "r", encoding="utf-8") as config_file:
        return json.load(config_file)


def generate_text(
    prompt: str,
    stop_tokens=None,
    repo_id: str = "openai-community/gpt2",
    max_new_tokens: int = 50,
    profile: bool = False,
    verbose: bool = False,
    dtype: type = np.float16,
):
    """
    Generates text from a prompt using GPT-2 with KV cache.

    This implementation uses a KV cache to store keys and values from past tokens,
    computing attention only for the new token (O(N) complexity per token instead
    of O(N^2) for the naive approach).

    Autoregressive generation process:
    1. Tokenize the prompt
    2. Prefill: process entire prompt, cache K/V
    3. For each token to generate:
       a. Run a forward pass on just the new token (using cache)
       b. Get the logits for the token
       c. Select the most probable token (greedy sampling)
       d. Add the token to the sequence

    Args:
        prompt: Starting text
        stop_tokens: List of tokens that stop generation
        repo_id: HuggingFace model identifier
        max_new_tokens: Maximum tokens to generate
        profile: If True, print memory and timing stats
        verbose: If True, print model config JSON and parameter counts
        dtype: NumPy dtype for model weights

    Returns:
        The complete text (prompt + generated text)
    """
    # Load tokenizer and model
    tokenizer = load_gpt2_tokenizer(repo_id=repo_id)
    model = GPT2.from_pretrained(repo_id=repo_id, dtype=dtype)
    numpy_bytes = _sum_numpy_bytes(model, set()) if profile else 0
    total_params = _sum_numpy_params(model, set()) if verbose else 0

    if verbose:
        config_json = _load_config_json(repo_id)
        token_params = model.token_embedding_weight.size
        position_params = model.positional_embedding_weight.size
        layers_total = 0
        for layer in model.layers:
            layers_total += (
                layer.layer_norm1_weight.size
                + layer.layer_norm1_bias.size
                + layer.attention.qkv_weight.size
                + layer.attention.qkv_bias.size
                + layer.attention.out_weight.size
                + layer.attention.out_bias.size
                + layer.layer_norm2_weight.size
                + layer.layer_norm2_bias.size
                + layer.mlp.fc1_weight.size
                + layer.mlp.fc1_bias.size
                + layer.mlp.fc2_weight.size
                + layer.mlp.fc2_bias.size
            )
        per_layer_params = layers_total // model.config.num_layers
        final_ln_params = model.layer_norm_weight.size + model.layer_norm_bias.size
        output_tied = model.output_layer_weight is model.token_embedding_weight
        output_params = 0 if output_tied else model.output_layer_weight.size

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
            "Params embeddings: "
            f"{token_params + position_params:,} "
            f"(token: {token_params:,}, position: {position_params:,})"
        )
        print(
            "Params per layer: "
            f"{per_layer_params:,} (x {model.config.num_layers} = {layers_total:,})"
        )
        print(f"Params final layer norm: {final_ln_params:,}")
        if output_tied:
            print("Output projection: tied to token embeddings")
        else:
            print(f"Output projection params: {output_params:,}")
        print(f"Params total: {total_params:,}")

    # Tokenize the prompt
    input_ids = np.array(tokenizer.encode(prompt), dtype=np.int64)
    if input_ids.shape[0] > model.config.context_window_size:
        print(
            f"Prompt longer than {model.config.context_window_size} tokens; "
            "truncating to the most recent tokens for this demo."
        )
        input_ids = input_ids[-model.config.context_window_size:]

    # Hard cap: limit generation to remaining context window.
    remaining = model.config.context_window_size - input_ids.shape[0]
    if max_new_tokens > remaining:
        print(
            f"Limiting generation to {max(remaining, 0)} tokens "
            f"to fit the {model.config.context_window_size}-token context window."
        )
        max_new_tokens = max(remaining, 0)

    # Prepare stop conditions
    stop_token_ids = set()
    stop_token_texts = set()
    if stop_tokens:
        for token in stop_tokens:
            ids = tokenizer.encode(token)
            if len(ids) == 1:
                stop_token_ids.add(ids[0])
            stop_token_texts.add(token)

    print(f"{prompt}", end="", flush=True)

    # Prefill with KV cache
    cache = KVCache(model.config.num_layers)
    start_prefill = time.perf_counter()
    logits = model.forward(input_ids, cache, position_offset=0)
    prefill_time = time.perf_counter() - start_prefill
    next_logits = logits[-1]

    # Generate token-by-token with streaming output
    printed_tokens = []
    token_times = []
    start_gen = time.perf_counter()
    for step in range(max_new_tokens):
        next_token = int(np.argmax(next_logits))
        token_text = tokenizer.decode([next_token])
        print(f"{token_text}", end="", flush=True)
        printed_tokens.append(next_token)

        # Stop on EOS or explicit stop tokens.
        if next_token == 50256 or (
            stop_tokens
            and (next_token in stop_token_ids or token_text.strip() in stop_token_texts)
        ):
            break

        # Avoid an extra forward on the last step.
        if step == max_new_tokens - 1:
            break

        step_start = time.perf_counter() if profile else None
        position = len(input_ids) + len(printed_tokens) - 1
        next_logits = model.forward(
            np.array([next_token]),
            cache,
            position_offset=position,
        )[0]
        if profile:
            token_times.append(time.perf_counter() - step_start)

    gen_time = time.perf_counter() - start_gen

    print()  # new line

    # Stats
    num_new = len(printed_tokens)
    print(f"\n--- Stats ---")
    print(f"Prefill ({len(input_ids)} tokens): {prefill_time*1000:.1f} ms")
    print(f"Generation ({num_new} tokens): {gen_time*1000:.1f} ms")
    if num_new > 0:
        print(f"Per-token: {gen_time*1000/num_new:.1f} ms/token")

    if profile:
        print("\n--- Profile ---")
        print(f"NumPy array memory (model params): {_format_bytes(numpy_bytes)}")
        print(f"TTFT: {prefill_time * 1000:.1f} ms")
        if token_times:
            avg_tps = len(token_times) / sum(token_times)
            rates = [1.0 / t for t in token_times if t > 0]
            min_tps = min(rates)
            max_tps = max(rates)
            print(
                "Tokens/s avg/min/max: "
                f"{avg_tps:.2f} / {min_tps:.2f} / {max_tps:.2f}"
            )
        else:
            print("Tokens/s avg/min/max: n/a")

    # Complete text
    output_ids = np.concatenate([input_ids, np.array(printed_tokens, dtype=np.int64)])
    complete_text = tokenizer.decode(output_ids.tolist(), skip_special_tokens=True)
    return complete_text


def generate_text_no_cache(
    prompt: str,
    stop_tokens=None,
    repo_id: str = "openai-community/gpt2",
    max_new_tokens: int = 50,
    dtype: type = np.float16,
):
    """
    Generates text WITHOUT KV cache (naive O(N^2) approach) for comparison.
    """
    from tensor_ops import cat

    # Load tokenizer and model
    tokenizer = load_gpt2_tokenizer(repo_id=repo_id)
    model = GPT2.from_pretrained(repo_id=repo_id, dtype=dtype)

    # Tokenize the prompt
    input_ids = np.array(tokenizer.encode(prompt), dtype=np.int64)
    if input_ids.shape[0] > model.config.context_window_size:
        print(
            f"Prompt longer than {model.config.context_window_size} tokens; "
            "truncating to the most recent tokens for this demo."
        )
        input_ids = input_ids[-model.config.context_window_size:]

    # Hard cap: limit generation to remaining context window.
    remaining = model.config.context_window_size - input_ids.shape[0]
    if max_new_tokens > remaining:
        print(
            f"Limiting generation to {max(remaining, 0)} tokens "
            f"to fit the {model.config.context_window_size}-token context window."
        )
        max_new_tokens = max(remaining, 0)

    # Prepare stop conditions
    stop_token_ids = set()
    stop_token_texts = set()
    if stop_tokens:
        for token in stop_tokens:
            ids = tokenizer.encode(token)
            if len(ids) == 1:
                stop_token_ids.add(ids[0])
            stop_token_texts.add(token)

    print(f"{prompt}", end="", flush=True)

    current_input = input_ids.copy()
    generated_tokens = []

    start = time.perf_counter()
    for _ in range(max_new_tokens):
        # Forward pass on ENTIRE sequence (no cache)
        logits = model.forward(current_input)
        last_logits = logits[-1, :]
        next_token = int(np.argmax(last_logits))
        next_token_text = tokenizer.decode([next_token])
        print(f"{next_token_text}", end="", flush=True)

        generated_tokens.append(next_token)
        current_input = cat([current_input, np.array([next_token], dtype=np.int64)], axis=0)

        # Check stop conditions
        if stop_tokens and (
            next_token in stop_token_ids or next_token_text.strip() in stop_token_texts
        ):
            break

        if next_token == 50256:  # EOS
            break

    total_time = time.perf_counter() - start
    print()

    num_new = len(generated_tokens)
    print(f"\n--- Stats (no cache) ---")
    print(f"Total ({num_new} tokens): {total_time*1000:.1f} ms")
    if num_new > 0:
        print(f"Per-token: {total_time*1000/num_new:.1f} ms/token")

    return tokenizer.decode(current_input.tolist(), skip_special_tokens=True)
