"""
Multi-Head Attention with KV Cache - PyTorch Implementation
------------------------------------------------------------
Causal multi-head attention for GPT-2 with KV cache support.
"""

import math
from typing import Dict, Optional, Tuple

import torch

from config import GPT2Config
from tensor_ops import linear, softmax


class KVCache:
    """Key-Value cache for efficient autoregressive generation."""

    def __init__(self, num_layers: int, device: torch.device = None):
        self.num_layers = num_layers
        self.device = device
        self.keys: Dict[int, torch.Tensor] = {}
        self.values: Dict[int, torch.Tensor] = {}

    def append(
        self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor
    ) -> None:
        """
        Append new keys and values to the cache.

        Args:
            layer_idx: Layer index
            keys: New keys [num_heads, seq_len, head_dim]
            values: New values [num_heads, seq_len, head_dim]
        """
        if layer_idx not in self.keys:
            self.keys[layer_idx] = keys
            self.values[layer_idx] = values
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], keys], dim=1)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], values], dim=1)

    def get(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get cached keys and values for a layer."""
        return self.keys[layer_idx], self.values[layer_idx]

    def seq_len(self, layer_idx: int) -> int:
        """Get current sequence length in cache."""
        if layer_idx not in self.keys:
            return 0
        return self.keys[layer_idx].shape[1]

    def clear(self) -> None:
        """Clear the cache."""
        self.keys.clear()
        self.values.clear()


class CausalMultiHeadAttention:
    """
    Causal Multi-Head Attention with KV Cache - PyTorch.

    Architecture:
    1. Linear projection of input into Q, K, V
    2. Split into multiple attention heads
    3. Compute attention for each head (with optional KV cache)
    4. Concatenate heads and final projection
    """

    def __init__(self, config: GPT2Config):
        self.num_heads = config.num_heads
        self.embedding_dimension = config.embedding_dimension
        self.head_dim = self.embedding_dimension // self.num_heads

        assert self.head_dim * self.num_heads == self.embedding_dimension, (
            "embedding_dimension must be divisible by num_heads"
        )

        # Combined QKV projection
        self.qkv_weight = (
            torch.randn(3 * self.embedding_dimension, self.embedding_dimension)
            * math.sqrt(2.0 / self.embedding_dimension)
        ).to(dtype=config.dtype)
        self.qkv_bias = torch.zeros(3 * self.embedding_dimension, dtype=config.dtype)

        # Output projection
        self.out_weight = (
            torch.randn(self.embedding_dimension, self.embedding_dimension)
            * math.sqrt(2.0 / self.embedding_dimension)
        ).to(dtype=config.dtype)
        self.out_bias = torch.zeros(self.embedding_dimension, dtype=config.dtype)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[KVCache] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """
        Multi-head attention forward pass with optional KV cache.

        Args:
            x: Input tensor [sequence_length, embedding_dimension]
            cache: Optional KV cache for generation
            layer_idx: Layer index for caching

        Returns:
            Output tensor [sequence_length, embedding_dimension]
        """
        sequence_length, _ = x.shape

        # Project to Q, K, V
        qkv_proj = linear(x, self.qkv_weight, self.qkv_bias)
        q_proj, k_proj, v_proj = torch.chunk(qkv_proj, 3, dim=-1)

        # Reshape for multi-heads: [seq_len, num_heads, head_dim]
        # Then transpose: [num_heads, seq_len, head_dim]
        q = q_proj.view(sequence_length, self.num_heads, self.head_dim).transpose(0, 1)
        k = k_proj.view(sequence_length, self.num_heads, self.head_dim).transpose(0, 1)
        v = v_proj.view(sequence_length, self.num_heads, self.head_dim).transpose(0, 1)

        # Handle KV cache
        if cache is not None:
            cache.append(layer_idx, k, v)
            k, v = cache.get(layer_idx)

        total_seq_len = k.shape[1]

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(1, 2)) * scale
        # scores: [num_heads, seq_len, total_seq_len]

        # Apply causal mask
        if cache is not None:
            # During generation: query attends to all cached keys
            mask = torch.triu(
                torch.ones(
                    sequence_length, total_seq_len,
                    dtype=torch.bool, device=scores.device
                ),
                diagonal=total_seq_len - sequence_length + 1,
            )
        else:
            # Standard causal mask for prefill
            mask = torch.triu(
                torch.ones(
                    sequence_length, total_seq_len,
                    dtype=torch.bool, device=scores.device
                ),
                diagonal=1,
            )

        mask_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(mask, mask_value)

        # Softmax and apply to values
        attn_weights = softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v)
        # output: [num_heads, seq_len, head_dim]

        # Recombine heads
        output = output.transpose(0, 1).reshape(sequence_length, self.embedding_dimension)

        # Final projection
        output = linear(output, self.out_weight, self.out_bias)

        return output
