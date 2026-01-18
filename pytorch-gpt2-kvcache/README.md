# GPT-2 PyTorch Implementation with KV Cache

A PyTorch implementation of GPT-2 with KV (Key-Value) cache for efficient autoregressive text generation.

## Features

- Pure PyTorch implementation (no nn.Module, educational focus)
- KV Cache for O(N) complexity per token (vs O(N²) without cache)
- Automatic model download from HuggingFace Hub
- Support for different model sizes (gpt2, gpt2-medium, gpt2-large, gpt2-xl)
- Configurable dtype (float16, float32, float64)
- Profiling and verbose modes

## Usage

```bash
# Basic usage
python main.py "Once upon a time"

# With options
python main.py "Hello world" --model openai-community/gpt2-medium --max-new-tokens 100

# With profiling
python main.py "The quick brown fox" --profile --verbose
```

## Architecture

```
main.py          Entry point with CLI
generate.py      Text generation with KV cache
model.py         GPT-2 model architecture
layer.py         Transformer layer (Pre-LayerNorm)
attention.py     Multi-head attention with KV cache
mlp.py           Feed-forward network
tensor_ops.py    Basic tensor operations
config.py        Model configuration
load.py          Weight loading from safetensors
tokenizer.py     BPE tokenizer wrapper
```

## KV Cache

The KV cache stores computed keys and values from previous tokens, avoiding redundant computation during autoregressive generation:

- **Prefill phase**: Process the entire prompt, cache all K/V
- **Generation phase**: For each new token, only compute Q for the new token and attend to all cached K/V

This reduces per-token complexity from O(N²) to O(N).

## Requirements

```
torch
safetensors
huggingface_hub
tokenizers
```
