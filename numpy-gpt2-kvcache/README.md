# numpy-gpt2-kvcache

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/numpy-only-orange)
![License](https://img.shields.io/github/license/xigh/numpy-gpt2-kvcache)
![Model](https://img.shields.io/badge/model-GPT--2%20small-lightgrey)
![Purpose](https://img.shields.io/badge/purpose-educational-critical)

A minimal **GPT-2 inference implementation using NumPy only**, with a KV cache
for faster decoding. This is a clone with KV cache of `xigh/numpy-gpt2`.

No PyTorch.  
No autograd.  
No training loop.  

Just matrices, attention, and pretrained weights.

---

## What this repository is

This project implements **GPT-2** inference from scratch using **NumPy only**.
It is the KV cache evolution of `numpy-gpt2`, keeping the same model and weights
while speeding up autoregressive decoding.

The goal is **not performance**.  
The goal is **understanding**.

Every major component of GPT-2 is explicitly implemented:
- token & positional embeddings
- causal multi-head self-attention
- MLP (feed-forward network)
- residual connections
- layer normalization
- autoregressive text generation

The model loads **official pretrained weights** from Hugging Face (`safetensors`)  
and runs inference without any deep learning framework. It also loads the model
configuration from `models/<repo_id>/config.json` (downloaded on first run).

---

## What this repository is *not*

- ❌ Not a training implementation  
- ❌ Not optimized (NumPy-only CPU; KV cache helps decoding but it is still slow)
- ❌ Not meant for production
- ❌ Not a PyTorch reimplementation in disguise

This is an **educational, mechanical view** of what a large language model actually does.

---

## Why this exists

Large Language Models often appear “magical”.

This repository removes that illusion.

What remains is:
- linear algebra
- attention
- statistical coherence

There is **no reasoning engine** here.  
No symbols.  
No facts.  

And yet, semantic consistency emerges.

That tension is the point.

---

## Example

```bash
./.venv/bin/python main.py \
"The animal is yellow. It's a cat. It's color is yellow. The color of the cat"
````

Use a different GPT-2 size by passing the Hugging Face repo id:

```bash
./.venv/bin/python main.py --model openai-community/gpt2-large "Once upon a time"
./.venv/bin/python main.py --model openai-community/gpt2-xl "Once upon a time"
```

Control weight precision (memory vs accuracy tradeoff). Default is `--dtype 16`:

```bash
./.venv/bin/python main.py --dtype 32 "Once upon a time"
./.venv/bin/python main.py --dtype 16 "Once upon a time"
```

Inspect model config and performance stats:

```bash
./.venv/bin/python main.py --verbose "Once upon a time"
./.venv/bin/python main.py --profile "Once upon a time"
```

The model correctly completes the sentence by inferring that the cat is yellow.

There is no logic rule enforcing this.
Only attention maintaining semantic invariants across the sequence.

---

## How generation works

Text generation is **autoregressive** and uses a KV cache:

1. Tokenize the prompt
2. Prefill: run a full forward pass over the prompt, cache K/V
3. For each token to generate:
   a. Run a forward pass on just the new token (using the cache)
   b. Take the most probable next token (greedy sampling)
   c. Append it
   d. Repeat

For comparison, `generate_text_no_cache` in `generate.py` runs the naive
O(N^2) loop without a KV cache.

---

## KV cache implementation (how it works)

The KV cache stores **keys** and **values** from attention so we do not recompute
them for past tokens during decoding. In this implementation:

- **Where the cache lives**: `KVCache` in `attention.py` holds per-layer `keys`
  and `values` arrays indexed by layer id.
- **Prefill**: the full prompt is processed once. Each layer computes K/V for
  the prompt and appends them to the cache.
- **Decode step**: each new token runs a forward pass that computes only the
  K/V for that token, appends them, and reuses all cached K/V for attention.

Key shapes (per layer):
- `q`, `k`, `v`: `[num_heads, seq_len, head_dim]`
- Cached `k`/`v`: `[num_heads, total_seq_len, head_dim]`

Core flow:
1. `model.generate()` runs a **prefill** forward pass on the prompt.
2. On each decode step, `model.forward()` is called on a single token.
3. In `attention.forward()`, new K/V are appended to the cache, then attention
   scores are computed against the full cached sequence.
4. A causal mask prevents looking into the future.

Code pointers:
- Cache container: `numpy-gpt2-kvcache/attention.py` (`KVCache`)
- Cache use in attention: `numpy-gpt2-kvcache/attention.py` (`CausalMultiHeadAttention.forward`)
- Prefill + decode loop: `numpy-gpt2-kvcache/model.py` (`GPT2.generate`)

---

## Architecture overview

GPT-2 small:

* Vocabulary size: 50,257
* Context window: 1024 tokens
* Embedding dimension: 768
* Layers: 12
* Attention heads: 12

Each transformer block uses **Pre-LayerNorm**, exactly like the original GPT-2.

Weight tying between token embeddings and output projection is preserved.

---

## Code structure

```
.
├── main.py        # Entry point
├── generate.py    # Autoregressive generation loop (KV cache + no-cache)
├── model.py       # GPT-2 model
├── layer.py       # Transformer block
├── attention.py   # Causal multi-head attention with KV cache
├── mlp.py         # Feed-forward network
├── tensor_ops.py  # NumPy tensor operations
├── tokenizer.py   # GPT-2 tokenizer (no transformers)
├── load.py        # Load pretrained weights (safetensors)
└── config.py      # Model configuration
```

Everything is explicit.
Nothing is hidden behind a framework.

---

## Requirements

- Python 3.9+
- NumPy
- tokenizers
- huggingface_hub
- safetensors

It is recommended to use a virtual environment.

Create and activate a `.venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
````

Install dependencies:

```bash
pip install numpy tokenizers huggingface_hub safetensors
```

---

## Disclaimer

This project is **educational**.

It prioritizes:

* clarity
* faithfulness to GPT-2
* conceptual transparency

over:

* speed
* memory efficiency
* scalability

If you want performance, use a real inference engine.
If you want understanding, read the code.

---

## License

Apache 2.0, see LICENSE file
