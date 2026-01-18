"""
MLP (Feed-Forward) Module - PyTorch Implementation
---------------------------------------------------
Feed-forward network used in each transformer layer.
"""

import math

import torch

from config import GPT2Config
from tensor_ops import gelu, linear


class MLP:
    """
    Multi-Layer Perceptron (Feed-Forward Network) - PyTorch.

    Architecture:
    1. Linear expansion (dim -> 4*dim)
    2. GELU activation
    3. Linear compression (4*dim -> dim)
    """

    def __init__(self, config: GPT2Config):
        self.embedding_dimension = config.embedding_dimension

        # Expansion: 768 -> 3072 for GPT-2 small
        self.fc1_weight = (
            torch.randn(4 * config.embedding_dimension, config.embedding_dimension)
            * math.sqrt(2.0 / config.embedding_dimension)
        ).to(dtype=config.dtype)
        self.fc1_bias = torch.zeros(4 * config.embedding_dimension, dtype=config.dtype)

        # Compression: 3072 -> 768
        self.fc2_weight = (
            torch.randn(config.embedding_dimension, 4 * config.embedding_dimension)
            * math.sqrt(2.0 / (4 * config.embedding_dimension))
        ).to(dtype=config.dtype)
        self.fc2_bias = torch.zeros(config.embedding_dimension, dtype=config.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """MLP forward pass."""
        x = linear(x, self.fc1_weight, self.fc1_bias)
        x = gelu(x)
        x = linear(x, self.fc2_weight, self.fc2_bias)
        return x
