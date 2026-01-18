"""
Text generation with torch-only GPT-2.
"""

import json
import os
import time

import torch
from huggingface_hub import hf_hub_download

from model import GPT2
from tokenizer import load_gpt2_tokenizer


def _sum_torch_params(obj, seen):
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


def _sum_torch_bytes(obj, seen):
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


def _format_bytes(num_bytes):
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0


def _load_config_json(repo_id):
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
    stop_tokens=None,
    repo_id: str = "openai-community/gpt2",
    max_new_tokens: int = 50,
    dtype: torch.dtype = torch.float16,
    profile: bool = False,
    verbose: bool = False,
):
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

    input_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.int64)
    if input_ids.shape[0] > model.config.context_window_size:
        print(
            f"Prompt longer than {model.config.context_window_size} tokens; "
            "truncating to the most recent tokens for this demo."
        )
        input_ids = input_ids[-model.config.context_window_size :]

    remaining = model.config.context_window_size - input_ids.shape[0]
    max_new_tokens = max(0, min(max_new_tokens, remaining))

    stop_token_ids = set()
    stop_token_texts = set()
    if stop_tokens:
        for token in stop_tokens:
            ids = tokenizer.encode(token)
            if len(ids) == 1:
                stop_token_ids.add(ids[0])
            stop_token_texts.add(token)

    print(f"{prompt}", end="", flush=True)

    generated_tokens = []
    current_input = input_ids.clone()
    token_times = []
    ttft = None

    with torch.no_grad():
        for _ in range(max_new_tokens):
            step_start = time.perf_counter() if profile else None
            logits = model.forward(current_input)
            if profile:
                step_time = time.perf_counter() - step_start
                token_times.append(step_time)
                if ttft is None:
                    ttft = step_time
            last_logits = logits[-1, :]
            next_token = int(torch.argmax(last_logits))
            next_token_text = tokenizer.decode([next_token])
            print(f"{next_token_text}", end="", flush=True)

            generated_tokens.append(next_token)

            if stop_tokens and (
                next_token in stop_token_ids
                or next_token_text.strip() in stop_token_texts
            ):
                break

            next_token_tensor = torch.tensor([next_token], dtype=torch.int64)
            current_input = torch.cat([current_input, next_token_tensor], dim=0)

    print()
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    if profile:
        print("\n--- Profile ---")
        print(f"Parameter memory: {_format_bytes(torch_bytes)}")
        if token_times:
            avg_tps = len(token_times) / sum(token_times)
            rates = [1.0 / t for t in token_times if t > 0]
            min_tps = min(rates)
            max_tps = max(rates)
            print(f"TTFT: {ttft * 1000:.1f} ms")
            print(
                "Tokens/s avg/min/max: "
                f"{avg_tps:.2f} / {min_tps:.2f} / {max_tps:.2f}"
            )
        else:
            print("TTFT: n/a")
            print("Tokens/s avg/min/max: n/a")

    return prompt + generated_text
