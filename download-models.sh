#!/bin/bash
# Download GPT-2 models from HuggingFace Hub
# Only downloads the essential files (config, tokenizer, weights)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR/models"

# Files needed for inference
FILES="config.json tokenizer.json model.safetensors"

download_model() {
    local repo_id="$1"
    local local_dir="$MODELS_DIR/$repo_id"

    echo "Downloading $repo_id..."
    mkdir -p "$local_dir"
    hf download "$repo_id" $FILES --local-dir "$local_dir"
    echo "Done: $repo_id"
    echo ""
}

# Check if hf CLI is available
if ! command -v hf &> /dev/null; then
    echo "Error: HuggingFace CLI not found."
    echo "Install with: pip install huggingface_hub[cli]"
    exit 1
fi

echo "=== GPT-2 Model Downloader ==="
echo ""
echo "Select model to download:"
echo "  1) gpt2        (124M params, ~523 Mo)"
echo "  2) gpt2-medium (355M params, ~1.4 Go)"
echo "  3) gpt2-large  (774M params, ~3.1 Go)"
echo "  4) gpt2-xl     (1.5B params, ~6.2 Go)"
echo "  a) All models"
echo "  q) Quit"
echo ""
read -p "Choice [1]: " choice

case "${choice:-1}" in
    1)
        download_model "openai-community/gpt2"
        ;;
    2)
        download_model "openai-community/gpt2-medium"
        ;;
    3)
        download_model "openai-community/gpt2-large"
        ;;
    4)
        download_model "openai-community/gpt2-xl"
        ;;
    a|A)
        download_model "openai-community/gpt2"
        download_model "openai-community/gpt2-medium"
        download_model "openai-community/gpt2-large"
        download_model "openai-community/gpt2-xl"
        ;;
    q|Q)
        echo "Cancelled."
        exit 0
        ;;
    *)
        echo "Invalid choice."
        exit 1
        ;;
esac

echo "=== Download complete ==="
