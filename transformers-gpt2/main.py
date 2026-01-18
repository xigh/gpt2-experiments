"""
GPT-2 inference with Hugging Face Transformers.
"""

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download


DTYPE_MAP = {
    16: torch.float16,
    32: torch.float32,
    64: torch.float64,
}


def _sum_unique_params(params):
    seen = set()
    total = 0
    for param in params:
        obj_id = id(param)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        total += param.numel()
    return total


def _sum_unique_bytes(params):
    seen = set()
    total = 0
    for param in params:
        obj_id = id(param)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        total += param.numel() * param.element_size()
    return total


def _format_bytes(num_bytes):
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0


def main():
    parser = argparse.ArgumentParser(
        description="Generate text with GPT-2 using Transformers."
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Prompt text (default: 'Once upon a time')",
    )
    parser.add_argument(
        "--model",
        default="openai-community/gpt2",
        help="HuggingFace model repo id (e.g. openai-community/gpt2-large)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--dtype",
        type=int,
        choices=[16, 32, 64],
        default=16,
        help="Weight dtype: 16, 32, or 64 (default: 16)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print parameter memory, TTFT, and tokens/s stats",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print model config JSON and parameter counts",
    )

    args = parser.parse_args()
    prompt = " ".join(args.prompt) if args.prompt else "Once upon a time"
    dtype = DTYPE_MAP[args.dtype]

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    local_dir = os.path.join(repo_root, "models", args.model)
    os.makedirs(local_dir, exist_ok=True)

    for filename in ["config.json", "tokenizer.json", "model.safetensors"]:
        local_path = os.path.join(local_dir, filename)
        if not os.path.exists(local_path):
            hf_hub_download(
                repo_id=args.model,
                filename=filename,
                local_dir=local_dir,
            )

    config_path = os.path.join(local_dir, "config.json")
    with open(config_path, "r", encoding="utf-8") as config_file:
        config_json = json.load(config_file)

    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        local_files_only=True,
        dtype=dtype,
    )
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    max_positions = getattr(model.config, "n_positions", None) or getattr(
        model.config, "n_ctx", None
    )
    if max_positions and input_ids.shape[1] > max_positions:
        input_ids = input_ids[:, -max_positions:]
        attention_mask = attention_mask[:, -max_positions:]

    if args.verbose:
        total_params = _sum_unique_params(model.parameters())
        token_params = model.transformer.wte.weight.numel()
        position_params = model.transformer.wpe.weight.numel()
        layers_total = 0
        for block in model.transformer.h:
            layers_total += _sum_unique_params(block.parameters())
        per_layer_params = layers_total // model.config.n_layer
        final_ln_params = _sum_unique_params(model.transformer.ln_f.parameters())
        output_tied = model.lm_head.weight is model.transformer.wte.weight
        output_params = 0 if output_tied else model.lm_head.weight.numel()

        print("\n--- Model config (config.json) ---")
        print(json.dumps(config_json, indent=2, sort_keys=True, ensure_ascii=True))
        print("\n--- Model stats ---")
        print(f"Repo id: {args.model}")
        print(f"Dtype: {model.lm_head.weight.dtype}")
        print(f"Vocab size: {model.config.vocab_size}")
        print(f"Context window: {model.config.n_positions}")
        print(f"Embedding dim: {model.config.n_embd}")
        print(f"Layers: {model.config.n_layer}")
        print(f"Heads: {model.config.n_head}")
        print(
            "Params embeddings: "
            f"{token_params + position_params:,} "
            f"(token: {token_params:,}, position: {position_params:,})"
        )
        print(
            "Params per layer: "
            f"{per_layer_params:,} (x {model.config.n_layer} = {layers_total:,})"
        )
        print(f"Params final layer norm: {final_ln_params:,}")
        if output_tied:
            print("Output projection: tied to token embeddings")
        else:
            print(f"Output projection params: {output_params:,}")
        print(f"Params total: {total_params:,}")

    if args.profile:
        param_bytes = _sum_unique_bytes(model.parameters())
        # Prefill
        with torch.no_grad():
            start_prefill = time.perf_counter()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            prefill_time = time.perf_counter() - start_prefill
            next_logits = outputs.logits[:, -1, :]
            past = outputs.past_key_values

            generated = []
            token_times = []
            for _ in range(args.max_new_tokens):
                next_token = int(torch.argmax(next_logits, dim=-1).item())
                generated.append(next_token)
                if next_token == tokenizer.eos_token_id:
                    break

                attention_mask = torch.cat(
                    [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype)],
                    dim=1,
                )
                step_start = time.perf_counter()
                outputs = model(
                    input_ids=torch.tensor([[next_token]]),
                    attention_mask=attention_mask,
                    use_cache=True,
                    past_key_values=past,
                )
                token_times.append(time.perf_counter() - step_start)
                next_logits = outputs.logits[:, -1, :]
                past = outputs.past_key_values

        output_ids = torch.cat([input_ids, torch.tensor([generated])], dim=1)
        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(text)

        print("\n--- Profile ---")
        print(f"Parameter memory: {_format_bytes(param_bytes)}")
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
    else:
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(text)


if __name__ == "__main__":
    main()
