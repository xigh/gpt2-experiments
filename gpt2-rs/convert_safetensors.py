#!/usr/bin/env python3
"""
Safetensors to JSON/Binaries Converter for Rust GPT-2
----------------------------------------------------
Converts GPT-2 safetensors to JSON metadata + binary files for Rust consumption.

Usage:
    python convert_safetensors.py                  # Convert small (default)
    python convert_safetensors.py --size large     # Convert large
    python convert_safetensors.py --size xl        # Convert xl
    python convert_safetensors.py --size all       # Convert all available
"""

import argparse
import os
import json
import shutil
import numpy as np
from safetensors import safe_open
from pathlib import Path

# Model configurations
MODELS = {
    "small": {
        "hf_id": "openai-community/gpt2",
        "vocab_size": 50257,
        "context_window_size": 1024,
        "embedding_dimension": 768,
        "num_layers": 12,
        "num_heads": 12,
    },
    "large": {
        "hf_id": "openai-community/gpt2-large",
        "vocab_size": 50257,
        "context_window_size": 1024,
        "embedding_dimension": 1280,
        "num_layers": 36,
        "num_heads": 20,
    },
    "xl": {
        "hf_id": "openai-community/gpt2-xl",
        "vocab_size": 50257,
        "context_window_size": 1024,
        "embedding_dimension": 1600,
        "num_layers": 48,
        "num_heads": 25,
    },
}


def find_safetensors(size: str, models_dir: str = "models") -> Path | None:
    """Find the safetensors file for a given model size."""
    config = MODELS[size]
    hf_id = config["hf_id"]

    # Try multiple path patterns
    possible_paths = [
        Path(models_dir) / hf_id.replace("/", "--") / "model.safetensors",
        Path(models_dir) / hf_id / "model.safetensors",
        Path(models_dir) / hf_id.split("/")[-1] / "model.safetensors",
    ]

    for path in possible_paths:
        if path.exists():
            return path

    return None


def convert_safetensors_to_rust_format(safetensors_path: Path, output_dir: Path, model_config: dict):
    """
    Convert safetensors to JSON + binary format for Rust.

    Creates:
    - metadata.json: Tensor metadata with shapes, dtypes, offsets + model config
    - weights.bin: Raw binary data for all tensors

    Uses streaming (safe_open) to load one tensor at a time, minimizing memory usage.
    """
    print(f"Loading safetensors from {safetensors_path}")
    source_dir = safetensors_path.parent

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare metadata with model configuration
    metadata = {
        "format_version": "1.0",
        "model_type": "gpt2",
        "model_config": {
            "vocab_size": model_config["vocab_size"],
            "context_window_size": model_config["context_window_size"],
            "embedding_dimension": model_config["embedding_dimension"],
            "num_layers": model_config["num_layers"],
            "num_heads": model_config["num_heads"],
        },
        "tensors": {}
    }

    # First pass: get tensor names and compute offsets (without loading data)
    with safe_open(str(safetensors_path), framework="numpy") as f:
        tensor_names = sorted(f.keys())

        current_offset = 0
        for name in tensor_names:
            # Get tensor metadata without loading data
            tensor = f.get_tensor(name)
            shape = list(tensor.shape)

            # Compute size (will be float32)
            if tensor.dtype != np.float32:
                nbytes = tensor.size * 4
            else:
                nbytes = tensor.nbytes

            metadata["tensors"][name] = {
                "shape": shape,
                "dtype": "float32",
                "nbytes": nbytes,
                "offset": current_offset
            }
            current_offset += nbytes

            # Free memory
            del tensor

    total_size = current_offset
    print(f"Total size: {total_size:,} bytes ({total_size / 1024**3:.2f} GB)")
    print(f"Tensors: {len(tensor_names)}")

    # Save metadata first
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {metadata_path}")

    # Second pass: stream tensors to binary file one at a time
    binary_path = output_dir / "weights.bin"
    bytes_written = 0

    with safe_open(str(safetensors_path), framework="numpy") as sf:
        with open(binary_path, 'wb') as f:
            for i, name in enumerate(tensor_names):
                # Load single tensor
                tensor = sf.get_tensor(name)
                print(f"[{i+1}/{len(tensor_names)}] {name} {tensor.shape} ", end="", flush=True)

                # Convert to float32 if needed
                if tensor.dtype != np.float32:
                    tensor = tensor.astype(np.float32)

                # Ensure contiguous
                tensor = np.ascontiguousarray(tensor)

                # Write directly to file
                tensor_bytes = tensor.tobytes()
                f.write(tensor_bytes)
                bytes_written += len(tensor_bytes)

                # Free memory immediately
                del tensor_bytes
                del tensor

                print(f"-> {bytes_written / 1024**2:.1f} MB")

    # Validate
    if bytes_written != total_size:
        raise RuntimeError(f"Size mismatch: expected {total_size}, wrote {bytes_written}")

    print(f"Saved weights to {binary_path}")

    # Copy auxiliary files (tokenizer/config)
    aux_files = [
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
    ]
    copied = 0
    for filename in aux_files:
        src = source_dir / filename
        if src.exists():
            shutil.copy2(src, output_dir / filename)
            copied += 1

    # Print summary
    print(f"\nConversion complete!")
    print(f"Total tensors: {len(tensor_names)}")
    print(f"Total binary size: {bytes_written:,} bytes ({bytes_written / 1024**2:.1f} MB)")
    print(f"Aux files copied: {copied}/{len(aux_files)}")
    print(f"Files saved in: {output_dir}")

    return True


def convert_model(size: str, models_dir: str = "models", output_base: str = "rust-models"):
    """Convert a single model size."""
    if size not in MODELS:
        print(f"Error: Unknown model size '{size}'. Available: {list(MODELS.keys())}")
        return False

    config = MODELS[size]

    print(f"\n{'='*60}")
    print(f"Converting GPT-2 {size.upper()}")
    print(f"  Config: embed={config['embedding_dimension']}, layers={config['num_layers']}, heads={config['num_heads']}")
    print(f"{'='*60}\n")

    # Find safetensors file
    safetensors_path = find_safetensors(size, models_dir)
    if safetensors_path is None:
        print(f"Error: Could not find model.safetensors for {size}")
        print(f"Please run: python download_models.py --size {size}")
        return False

    # Output directory
    output_dir = Path(output_base) / f"gpt2-{size}" if size != "small" else Path(output_base) / "gpt2"

    # Convert
    return convert_safetensors_to_rust_format(safetensors_path, output_dir, config)


def main():
    parser = argparse.ArgumentParser(
        description="Convert GPT-2 safetensors to Rust format"
    )
    parser.add_argument(
        "--size",
        nargs="+",
        choices=["small", "large", "xl", "all"],
        default=["small"],
        help="Model size(s) to convert (default: small)",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory containing downloaded models (default: models)",
    )
    parser.add_argument(
        "--output",
        default="rust-models",
        help="Output directory for converted models (default: rust-models)",
    )

    args = parser.parse_args()

    # Determine which models to convert
    if "all" in args.size:
        sizes = list(MODELS.keys())
    else:
        sizes = args.size

    print(f"Will convert: {', '.join(sizes)}")

    # Convert each model
    success = []
    failed = []

    for size in sizes:
        if convert_model(size, args.models_dir, args.output):
            success.append(size)
        else:
            failed.append(size)

    # Summary
    print(f"\n{'='*60}")
    print("Conversion Summary")
    print(f"{'='*60}")
    if success:
        print(f"  Success: {', '.join(success)}")
    if failed:
        print(f"  Failed: {', '.join(failed)}")

    if success:
        print(f"\nRun inference with:")
        for size in success:
            model_dir = f"rust-models/gpt2-{size}" if size != "small" else "rust-models/gpt2"
            print(f"  cargo run --release --bin gpt2-rs -- --model {model_dir} --prompt \"Hello\" --max-tokens 20")


if __name__ == "__main__":
    main()
