"""
Transformer Layer with KV Cache - PyTorch Implementation
---------------------------------------------------------
A complete GPT-2 transformer layer with KV cache support.
"""

from typing import Optional

import torch

from attention import CausalMultiHeadAttention, KVCache
from config import GPT2Config
from mlp import MLP
from tensor_ops import layer_norm


class GPT2Layer:
    """
    A GPT-2 transformer layer with KV Cache - PyTorch.

    Architecture (Pre-LayerNorm):
    1. LayerNorm -> Attention -> Residual connection
    2. LayerNorm -> MLP -> Residual connection
    """

    def __init__(self, config: GPT2Config, layer_idx: int = 0):
        self.embedding_dimension = config.embedding_dimension
        self.layer_norm_epsilon = config.layer_norm_epsilon
        self.layer_idx = layer_idx

        # First LayerNorm (before attention)
        self.layer_norm1_weight = torch.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm1_bias = torch.zeros(
            config.embedding_dimension, dtype=config.dtype
        )

        # Attention module
        self.attention = CausalMultiHeadAttention(config)

        # Second LayerNorm (before MLP)
        self.layer_norm2_weight = torch.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm2_bias = torch.zeros(
            config.embedding_dimension, dtype=config.dtype
        )

        # MLP module
        self.mlp = MLP(config)

    def forward(
        self,
        embeddings: torch.Tensor,
        cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        """
        Transformer layer forward pass with optional KV cache.

        Args:
            embeddings: Input tensor [sequence_length, embedding_dimension]
            cache: Optional KV cache for generation

        Returns:
            Output tensor [sequence_length, embedding_dimension]
        """
        # Attention block with residual
        normalized = layer_norm(
            embeddings,
            self.layer_norm1_weight,
            self.layer_norm1_bias,
            self.layer_norm_epsilon,
        )
        attention_output = embeddings + self.attention.forward(
            normalized, cache, self.layer_idx
        )

        # MLP block with residual
        normalized_attention = layer_norm(
            attention_output,
            self.layer_norm2_weight,
            self.layer_norm2_bias,
            self.layer_norm_epsilon,
        )
        mlp_output = attention_output + self.mlp.forward(normalized_attention)

        return mlp_output
