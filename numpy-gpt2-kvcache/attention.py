"""
Multi-Head Attention Module with KV Cache - NumPy Implementation
-----------------------------------------------------------------
Causal multi-head attention implementation for GPT-2 with NumPy.
Includes KV cache support for efficient autoregressive generation.
"""

import numpy as np
from typing import Optional, Tuple, Dict

from config import GPT2Config
from debug import debug_log, trace_log
from tensor_ops import linear, softmax


class KVCache:
    """Key-Value cache for efficient autoregressive generation."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.keys: Dict[int, np.ndarray] = {}
        self.values: Dict[int, np.ndarray] = {}

    def append(self, layer_idx: int, keys: np.ndarray, values: np.ndarray):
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
            self.keys[layer_idx] = np.concatenate(
                [self.keys[layer_idx], keys], axis=1
            )
            self.values[layer_idx] = np.concatenate(
                [self.values[layer_idx], values], axis=1
            )

    def get(self, layer_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get cached keys and values for a layer."""
        return self.keys[layer_idx], self.values[layer_idx]

    def seq_len(self, layer_idx: int) -> int:
        """Get current sequence length in cache."""
        if layer_idx not in self.keys:
            return 0
        return self.keys[layer_idx].shape[1]

    def clear(self):
        """Clear the cache."""
        self.keys.clear()
        self.values.clear()


class CausalMultiHeadAttention:
    """
    Causal Multi-Head Attention with KV Cache - NumPy.

    Causal attention ensures that each token can only see previous tokens,
    which is essential for autoregressive language models.

    Architecture:
    1. Linear projection of input into Q (query), K (key), V (value)
    2. Split into multiple attention heads
    3. Compute attention for each head (with optional KV cache)
    4. Concatenate heads and final projection
    """

    def __init__(self, config: GPT2Config):
        debug_log("attention.init")
        self.num_heads = config.num_heads
        self.embedding_dimension = config.embedding_dimension
        self.head_dim = self.embedding_dimension // self.num_heads

        assert self.head_dim * self.num_heads == self.embedding_dimension, (
            "embedding_dimension must be divisible by num_heads"
        )

        # Weight initialization
        # Combined projection for Q, K, V (more efficient than 3 separate projections)
        self.qkv_weight = (
            np.random.randn(3 * self.embedding_dimension, self.embedding_dimension)
            * np.sqrt(2.0 / self.embedding_dimension)
        ).astype(config.dtype)
        self.qkv_bias = np.zeros(3 * self.embedding_dimension, dtype=config.dtype)

        # Output projection
        self.out_weight = (
            np.random.randn(self.embedding_dimension, self.embedding_dimension)
            * np.sqrt(2.0 / self.embedding_dimension)
        ).astype(config.dtype)
        self.out_bias = np.zeros(self.embedding_dimension, dtype=config.dtype)

    def forward(
        self,
        x: np.ndarray,
        cache: Optional[KVCache] = None,
        layer_idx: int = 0,
    ) -> np.ndarray:
        """
        Multi-head attention forward pass with optional KV cache.

        Args:
            x: Array of shape (sequence_length, embedding_dimension)
            cache: Optional KV cache for generation
            layer_idx: Layer index for caching

        Returns:
            Array of shape (sequence_length, embedding_dimension)
        """
        sequence_length, _ = x.shape

        # Projection into Q, K, V
        qkv_proj = linear(x, self.qkv_weight, self.qkv_bias)

        # Split into Q, K, V
        q_proj, k_proj, v_proj = np.split(qkv_proj, 3, axis=-1)

        # Reshape for multi-heads: (seq_len, num_heads, head_dim)
        # then transpose: (num_heads, seq_len, head_dim)
        q = q_proj.reshape(sequence_length, self.num_heads, self.head_dim).transpose(1, 0, 2)
        k = k_proj.reshape(sequence_length, self.num_heads, self.head_dim).transpose(1, 0, 2)
        v = v_proj.reshape(sequence_length, self.num_heads, self.head_dim).transpose(1, 0, 2)

        # Handle KV cache
        if cache is not None:
            cache.append(layer_idx, k, v)
            k, v = cache.get(layer_idx)

        total_seq_len = k.shape[1]

        # Scaled dot-product attention
        scale = 1.0 / np.sqrt(self.head_dim)
        scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
        # scores: [num_heads, seq_len, total_seq_len]

        # Apply causal mask
        if cache is not None:
            # During generation: query attends to all cached keys
            # No future tokens to mask (we're generating one at a time)
            mask = np.triu(
                np.ones((sequence_length, total_seq_len), dtype=bool),
                k=total_seq_len - sequence_length + 1,
            )
        else:
            # Standard causal mask for prefill
            mask = np.triu(np.ones((sequence_length, total_seq_len), dtype=bool), k=1)

        scores = np.where(mask, -np.inf, scores)

        # Softmax
        attn_weights = softmax(scores, axis=-1)
        attn_weights = np.nan_to_num(attn_weights, nan=0.0)

        # Apply attention to values
        output = np.matmul(attn_weights, v)
        # output: [num_heads, seq_len, head_dim]

        # Recombine heads: (num_heads, seq_len, head_dim) -> (seq_len, embedding_dim)
        output = output.transpose(1, 0, 2).reshape(sequence_length, self.embedding_dimension)

        # Final projection
        output = linear(output, self.out_weight, self.out_bias)

        return output
