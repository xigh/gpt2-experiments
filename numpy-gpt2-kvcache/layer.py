"""
Transformer Layer (Block) with KV Cache - NumPy Implementation
---------------------------------------------------------------
A complete GPT-2 transformer layer with NumPy and KV cache support.
"""

import numpy as np
from typing import Optional

from attention import CausalMultiHeadAttention, KVCache
from config import GPT2Config
from debug import debug_log
from mlp import MLP
from tensor_ops import layer_norm


class GPT2Layer:
    """
    A GPT-2 transformer layer with KV Cache - NumPy.

    Architecture (Pre-LayerNorm):
    1. LayerNorm -> Attention -> Residual connection
    2. LayerNorm -> MLP -> Residual connection

    Note: GPT-2 uses Pre-LayerNorm (normalization before the block),
    unlike the original Transformer which used Post-LayerNorm.
    This improves training stability.
    """

    def __init__(self, config: GPT2Config, layer_idx: int = 0):
        debug_log("layer.init")
        self.embedding_dimension = config.embedding_dimension
        self.layer_norm_epsilon = config.layer_norm_epsilon
        self.layer_idx = layer_idx

        # First normalization (before attention)
        self.layer_norm1_weight = np.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm1_bias = np.zeros(
            config.embedding_dimension, dtype=config.dtype
        )

        # Attention module
        self.attention = CausalMultiHeadAttention(config)

        # Second normalization (before MLP)
        self.layer_norm2_weight = np.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm2_bias = np.zeros(
            config.embedding_dimension, dtype=config.dtype
        )

        # Feed-forward module
        self.mlp = MLP(config)

    def forward(
        self,
        embeddings: np.ndarray,
        cache: Optional[KVCache] = None,
    ) -> np.ndarray:
        """
        Transformer layer forward pass with optional KV cache.

        Args:
            embeddings: Array of shape (sequence_length, embedding_dimension)
            cache: Optional KV cache for generation

        Returns:
            Array of shape (sequence_length, embedding_dimension)
        """
        # Attention block with residual connection
        # x = x + Attention(LayerNorm(x))
        normalized_embeddings = layer_norm(
            embeddings,
            self.layer_norm1_weight,
            self.layer_norm1_bias,
            self.layer_norm_epsilon,
        )
        attention_output = embeddings + self.attention.forward(
            normalized_embeddings, cache, self.layer_idx
        )

        # MLP block with residual connection
        # x = x + MLP(LayerNorm(x))
        normalized_attention = layer_norm(
            attention_output,
            self.layer_norm2_weight,
            self.layer_norm2_bias,
            self.layer_norm_epsilon,
        )
        mlp_output = attention_output + self.mlp.forward(normalized_attention)

        return mlp_output
