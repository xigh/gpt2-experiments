"""
MLP module with torch.
"""

import math

import torch

from config import GPT2Config
from tensor_ops import gelu, linear


class MLP:
    def __init__(self, config: GPT2Config):
        self.embedding_dimension = config.embedding_dimension
        self.fc1_weight = (
            torch.randn(4 * config.embedding_dimension, config.embedding_dimension)
            * math.sqrt(2.0 / config.embedding_dimension)
        ).to(dtype=config.dtype)
        self.fc1_bias = torch.zeros(4 * config.embedding_dimension, dtype=config.dtype)

        self.fc2_weight = (
            torch.randn(config.embedding_dimension, 4 * config.embedding_dimension)
            * math.sqrt(2.0 / (4 * config.embedding_dimension))
        ).to(dtype=config.dtype)
        self.fc2_bias = torch.zeros(config.embedding_dimension, dtype=config.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = linear(x, self.fc1_weight, self.fc1_bias)
        x = gelu(x)
        x = linear(x, self.fc2_weight, self.fc2_bias)
        return x
