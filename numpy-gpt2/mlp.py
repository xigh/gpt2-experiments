"""
MLP (Feed-Forward) Module - NumPy Implementation
--------------------------------------------------
Feed-forward network used in each transformer layer with NumPy.
"""

import numpy as np

from config import GPT2Config
from debug import debug_log
from tensor_ops import gelu, linear


class MLP:
    """
    Multi-Layer Perceptron (Feed-Forward Network) - NumPy.

    Simple architecture:
    1. Linear expansion (dim -> 4*dim)
    2. GELU activation
    3. Linear compression (4*dim -> dim)

    The factor of 4 is standard in the Transformer architecture.
    GELU (Gaussian Error Linear Unit) is the activation used by GPT-2.
    """

    def __init__(self, config: GPT2Config):
        debug_log("mlp.init")
        self.embedding_dimension = config.embedding_dimension

        # Expansion: 768 -> 3072 for GPT-2 small
        self.fc1_weight = (
            np.random.randn(4 * config.embedding_dimension, config.embedding_dimension)
            * np.sqrt(2.0 / config.embedding_dimension)
        ).astype(config.dtype)
        self.fc1_bias = np.zeros(4 * config.embedding_dimension, dtype=config.dtype)

        # Compression: 3072 -> 768
        self.fc2_weight = (
            np.random.randn(config.embedding_dimension, 4 * config.embedding_dimension)
            * np.sqrt(2.0 / (4 * config.embedding_dimension))
        ).astype(config.dtype)
        self.fc2_bias = np.zeros(config.embedding_dimension, dtype=config.dtype)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        MLP forward pass.

        Args:
            x: Array of shape (sequence_length, embedding_dimension)

        Returns:
            Array of shape (sequence_length, embedding_dimension)
        """
        # Expansion
        x = linear(x, self.fc1_weight, self.fc1_bias)

        # GELU non-linearity
        x = gelu(x)

        # Compression
        x = linear(x, self.fc2_weight, self.fc2_bias)

        return x
