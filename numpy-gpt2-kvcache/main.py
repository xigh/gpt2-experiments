"""
GPT-2 Main Entry Point - NumPy Implementation
-----------------------------------------------
Entry point to generate text with GPT-2 using NumPy only, with KV cache.

Usage:
    python main.py                          # Uses the default prompt
    python main.py "Your custom prompt"     # Generates from a custom prompt
"""

import argparse

import numpy as np

from generate import generate_text

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate text with GPT-2 using NumPy only, with KV cache."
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
        "--profile",
        action="store_true",
        help="Print NumPy memory, TTFT, and tokens/s stats",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print model config JSON and parameter counts",
    )
    parser.add_argument(
        "--dtype",
        type=int,
        choices=[16, 32, 64],
        default=16,
        help="Weight dtype: 16, 32, or 64 (default: 16)",
    )

    args = parser.parse_args()
    prompt = " ".join(args.prompt) if args.prompt else "Once upon a time"

    # Generate text
    result = generate_text(
        prompt,
        stop_tokens=[".", "!", "?"],
        repo_id=args.model,
        profile=args.profile,
        verbose=args.verbose,
        dtype={16: np.float16, 32: np.float32, 64: np.float64}[args.dtype],
    )
