#!/usr/bin/env python3
"""
GPT-2 Model Downloader
----------------------
Downloads GPT-2 models from HuggingFace Hub.

Usage:
    python download_models.py                    # Download all sizes
    python download_models.py --size small       # Download specific size
    python download_models.py --size large xl    # Download multiple sizes
"""

import argparse
import os
from pathlib import Path

# Model configurations
MODELS = {
    "small": {
        "hf_id": "openai-community/gpt2",
        "embedding_dimension": 768,
        "num_layers": 12,
        "num_heads": 12,
    },
    "large": {
        "hf_id": "openai-community/gpt2-large",
        "embedding_dimension": 1280,
        "num_layers": 36,
        "num_heads": 20,
    },
    "xl": {
        "hf_id": "openai-community/gpt2-xl",
        "embedding_dimension": 1600,
        "num_layers": 48,
        "num_heads": 25,
    },
}


def download_model(size: str, output_dir: str = "models"):
    """Download a specific GPT-2 model size from HuggingFace."""
    if size not in MODELS:
        print(f"Error: Unknown model size '{size}'. Available: {list(MODELS.keys())}")
        return False

    config = MODELS[size]
    hf_id = config["hf_id"]

    # Create output directory
    model_dir = Path(output_dir) / hf_id.replace("/", "--")
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Downloading GPT-2 {size.upper()}")
    print(f"  HuggingFace ID: {hf_id}")
    print(f"  Output: {model_dir}")
    print(f"  Config: embed={config['embedding_dimension']}, layers={config['num_layers']}, heads={config['num_heads']}")
    print(f"{'='*60}\n")

    try:
        from huggingface_hub import snapshot_download

        # Download the model
        snapshot_download(
            repo_id=hf_id,
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
            allow_patterns=[
                "*.safetensors",
                "*.json",
                "vocab.json",
                "merges.txt",
            ],
        )

        print(f"Successfully downloaded GPT-2 {size.upper()} to {model_dir}")
        return True

    except ImportError:
        print("Error: huggingface_hub not installed.")
        print("Install with: pip install huggingface_hub")
        return False
    except Exception as e:
        print(f"Error downloading model: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download GPT-2 models from HuggingFace Hub"
    )
    parser.add_argument(
        "--size",
        nargs="+",
        choices=["small", "large", "xl", "all"],
        default=["all"],
        help="Model size(s) to download (default: all)",
    )
    parser.add_argument(
        "--output",
        default="models",
        help="Output directory for downloaded models (default: models)",
    )

    args = parser.parse_args()

    # Determine which models to download
    if "all" in args.size:
        sizes = list(MODELS.keys())
    else:
        sizes = args.size

    print(f"Will download: {', '.join(sizes)}")

    # Download each model
    success = []
    failed = []

    for size in sizes:
        if download_model(size, args.output):
            success.append(size)
        else:
            failed.append(size)

    # Summary
    print(f"\n{'='*60}")
    print("Download Summary")
    print(f"{'='*60}")
    if success:
        print(f"  Success: {', '.join(success)}")
    if failed:
        print(f"  Failed: {', '.join(failed)}")

    print(f"\nNext step: Convert models with:")
    for size in success:
        print(f"  python convert_safetensors.py --size {size}")


if __name__ == "__main__":
    main()
