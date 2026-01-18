"""
GPT-2 Model - NumPy Implementation
------------------------------------
Complete GPT-2 model architecture with NumPy.
"""

import numpy as np

from config import GPT2Config, load_gpt2_config
from debug import debug_log, trace_log
from layer import GPT2Layer
from load import load_gpt2_weights
from tensor_ops import arange, embedding, layer_norm, linear


class GPT2:
    """
    Complete GPT-2 model - NumPy.

    Architecture:
    1. Token Embedding: Convert tokens to vectors
    2. Position Embedding: Encode position in the sequence
    3. Stack of transformer layers (12 for GPT-2 small)
    4. Final LayerNorm
    5. Projection to vocabulary (LM head)

    GPT-2 uses "weight tying": the token embedding weights
    are shared with the output layer (lm_head).
    """

    def __init__(self, config: GPT2Config):
        debug_log("gpt2.init")
        self.config = config

        # Token embeddings (50257 tokens -> 768-dim vectors)
        self.token_embedding_weight = (
            np.random.randn(config.vocab_size, config.embedding_dimension)
            * np.sqrt(2.0 / config.vocab_size)
        ).astype(config.dtype)

        # Position embeddings (0-1023 -> 768-dim vectors)
        # GPT-2 uses learned position embeddings (not sinusoidal)
        self.positional_embedding_weight = (
            np.random.randn(config.context_window_size, config.embedding_dimension)
            * np.sqrt(2.0 / config.context_window_size)
        ).astype(config.dtype)

        # Buffer for position IDs (not trainable)
        self.positional_ids = arange(config.context_window_size)

        # Stack of 12 transformer layers
        self.layers = [GPT2Layer(config) for _ in range(config.num_layers)]

        # Final LayerNorm
        self.layer_norm_weight = np.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm_bias = np.zeros(
            config.embedding_dimension, dtype=config.dtype
        )

        # Projection to vocabulary (768 -> 50257)
        # Note: no bias in the output layer for GPT-2
        # Weight tying: exact sharing with token_embedding_weight
        self.output_layer_weight = self.token_embedding_weight
        trace_log(f"output_layer_weight={self.output_layer_weight.shape}")

    def forward(self, input_ids: np.ndarray) -> np.ndarray:
        """
        Model forward pass.

        Args:
            input_ids: Integer array of shape (sequence_length,)
                      Each integer is a token ID in [0, vocab_size)

        Returns:
            logits: Array of shape (sequence_length, vocab_size)
                   Raw scores for each token in the vocabulary
        """
        current_sequence_length = input_ids.shape[0]

        # Get positions for the current sequence
        positions = self.positional_ids[:current_sequence_length]

        # Embeddings: token + position
        token_embeddings = embedding(input_ids, self.token_embedding_weight)
        position_embeddings = embedding(
            positions.astype(np.int64), self.positional_embedding_weight
        )
        embeddings = token_embeddings + position_embeddings

        # Pass through the 12 transformer layers
        for layer in self.layers:
            embeddings = layer.forward(embeddings)

        # Final LayerNorm
        embeddings = layer_norm(
            embeddings,
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.config.layer_norm_epsilon,
        )

        # Projection to vocabulary
        logits = linear(embeddings, self.output_layer_weight)

        return logits

    @classmethod
    def from_pretrained(
        cls, repo_id: str = "openai-community/gpt2", dtype: type = np.float16
    ) -> "GPT2":
        """
        Load a pretrained GPT-2 model from HuggingFace Hub.

        Args:
            repo_id: HuggingFace repository identifier

        Returns:
            GPT-2 model with loaded weights
        """
        config = load_gpt2_config(repo_id=repo_id, dtype=dtype)
        model = cls(config)
        model = load_gpt2_weights(model, repo_id=repo_id)
        return model
