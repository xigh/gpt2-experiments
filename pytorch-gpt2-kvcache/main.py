"""
GPT-2 Main Entry Point - PyTorch Implementation with KV Cache
--------------------------------------------------------------
Entry point to generate text with GPT-2 using PyTorch with KV cache.

Usage:
    python main.py                          # Uses the default prompt
    python main.py "Your custom prompt"     # Generates from a custom prompt
"""

import argparse

import torch

from generate import generate_text


DTYPE_MAP = {
    16: torch.float16,
    32: torch.float32,
    64: torch.float64,
}


def main():
    parser = argparse.ArgumentParser(
        description="Generate text with GPT-2 using PyTorch with KV cache."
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

    generate_text(
        prompt,
        stop_tokens=[".", "!", "?"],
        repo_id=args.model,
        max_new_tokens=args.max_new_tokens,
        dtype=dtype,
        profile=args.profile,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
