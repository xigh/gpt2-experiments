"""
Transformer block with torch.
"""

import torch

from attention import CausalMultiHeadAttention
from config import GPT2Config
from mlp import MLP
from tensor_ops import layer_norm


class GPT2Layer:
    def __init__(self, config: GPT2Config):
        self.embedding_dimension = config.embedding_dimension
        self.layer_norm_epsilon = config.layer_norm_epsilon

        self.layer_norm1_weight = torch.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm1_bias = torch.zeros(
            config.embedding_dimension, dtype=config.dtype
        )
        self.attention = CausalMultiHeadAttention(config)

        self.layer_norm2_weight = torch.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm2_bias = torch.zeros(
            config.embedding_dimension, dtype=config.dtype
        )
        self.mlp = MLP(config)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        normalized = layer_norm(
            embeddings,
            self.layer_norm1_weight,
            self.layer_norm1_bias,
            self.layer_norm_epsilon,
        )
        attention_output = embeddings + self.attention.forward(normalized)

        normalized_attention = layer_norm(
            attention_output,
            self.layer_norm2_weight,
            self.layer_norm2_bias,
            self.layer_norm_epsilon,
        )
        mlp_output = attention_output + self.mlp.forward(normalized_attention)
        return mlp_output
