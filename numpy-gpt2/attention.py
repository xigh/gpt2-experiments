"""
Multi-Head Attention Module - NumPy Implementation
---------------------------------------------------
Causal multi-head attention implementation for GPT-2 with NumPy.
"""

import numpy as np

from config import GPT2Config
from debug import debug_log, trace_log
from tensor_ops import linear, scaled_dot_product_attention

once = True


class CausalMultiHeadAttention:
    """
    Causal Multi-Head Attention - NumPy.

    Causal attention ensures that each token can only see previous tokens,
    which is essential for autoregressive language models.

    Architecture:
    1. Linear projection of input into Q (query), K (key), V (value)
    2. Split into multiple attention heads
    3. Compute attention for each head
    4. Concatenate heads and final projection

    Note on KV Cache:
    In an optimized implementation, this class would receive and return
    'past_key_values' to avoid recomputing K and V for already processed
    tokens. Here, we recompute everything at each forward pass for simplicity.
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

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Multi-head attention forward pass.

        Args:
            x: Array of shape (sequence_length, embedding_dimension)

        Returns:
            Array of shape (sequence_length, embedding_dimension)
        """
        global once

        sequence_length, _ = x.shape

        # Projection into Q, K, V
        qkv_proj = linear(x, self.qkv_weight, self.qkv_bias)

        if once:
            trace_log("")
            trace_log(f"x={x.shape}")
            trace_log(f"qkv={self.qkv_weight.shape}/{self.qkv_bias.shape}")
            trace_log(f"qkv_proj={qkv_proj.shape}")

        # Split into Q, K, V
        q_proj, k_proj, v_proj = np.split(qkv_proj, 3, axis=-1)

        if once:
            trace_log(f"k_proj={k_proj.shape}")
            trace_log(f"q_proj={k_proj.shape}")
            trace_log(f"v_proj={k_proj.shape}")

        # Reshape for multi-heads: (seq_len, num_heads, head_dim)
        # then transpose: (num_heads, seq_len, head_dim)
        k_proj = k_proj.reshape(
            sequence_length, self.num_heads, self.head_dim
        ).transpose(1, 0, 2)
        v_proj = v_proj.reshape(
            sequence_length, self.num_heads, self.head_dim
        ).transpose(1, 0, 2)
        q_proj = q_proj.reshape(
            sequence_length, self.num_heads, self.head_dim
        ).transpose(1, 0, 2)

        if once:
            trace_log(f"k_proj.reshape={k_proj.shape}")
            trace_log(f"q_proj.reshape={k_proj.shape}")
            trace_log(f"v_proj.reshape={k_proj.shape}")

        # Scaled attention with causal mask
        weights = scaled_dot_product_attention(
            q_proj,
            k_proj,
            v_proj,
            is_causal=True,  # Automatic causal mask
        )

        # Recombine heads: (num_heads, seq_len, head_dim)
        # -> (seq_len, embedding_dim)
        output = weights.transpose(1, 0, 2).reshape(
            sequence_length, self.embedding_dimension
        )

        if once:
            trace_log(f"recombined output={output.shape}")

        # Final projection
        output = linear(output, self.out_weight, self.out_bias)

        if once:
            once = False

        return output
