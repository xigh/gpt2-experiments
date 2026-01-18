"""
GPT-2 Model with KV Cache - PyTorch Implementation
---------------------------------------------------
Complete GPT-2 model architecture with KV cache support.
"""

import math
from typing import Optional

import torch

from attention import KVCache
from config import GPT2Config, load_gpt2_config
from layer import GPT2Layer
from load import load_gpt2_weights
from tensor_ops import arange, embedding, layer_norm, linear


class GPT2:
    """
    Complete GPT-2 model with KV Cache - PyTorch.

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
        self.config = config

        # Token embeddings
        self.token_embedding_weight = (
            torch.randn(config.vocab_size, config.embedding_dimension)
            * math.sqrt(2.0 / config.vocab_size)
        ).to(dtype=config.dtype)

        # Position embeddings (learned, not sinusoidal)
        self.positional_embedding_weight = (
            torch.randn(config.context_window_size, config.embedding_dimension)
            * math.sqrt(2.0 / config.context_window_size)
        ).to(dtype=config.dtype)

        # Position IDs buffer
        self.positional_ids = arange(config.context_window_size)

        # Transformer layers with layer indices for caching
        self.layers = [
            GPT2Layer(config, layer_idx=i) for i in range(config.num_layers)
        ]

        # Final LayerNorm
        self.layer_norm_weight = torch.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm_bias = torch.zeros(
            config.embedding_dimension, dtype=config.dtype
        )

        # Output projection (weight tied with token embeddings)
        self.output_layer_weight = self.token_embedding_weight

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Optional[KVCache] = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """
        Model forward pass with optional KV cache.

        Args:
            input_ids: Token IDs [sequence_length]
            cache: Optional KV cache for generation
            position_offset: Position offset for embeddings (used with cache)

        Returns:
            Logits [sequence_length, vocab_size]
        """
        current_sequence_length = input_ids.shape[0]

        # Get positions with offset for cached tokens
        positions = self.positional_ids[
            position_offset : position_offset + current_sequence_length
        ]

        # Embeddings: token + position
        token_emb = embedding(input_ids, self.token_embedding_weight)
        position_emb = embedding(positions.to(torch.int64), self.positional_embedding_weight)
        embeddings = token_emb + position_emb

        # Pass through transformer layers
        for layer in self.layers:
            embeddings = layer.forward(embeddings, cache)

        # Final LayerNorm
        embeddings = layer_norm(
            embeddings,
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.config.layer_norm_epsilon,
        )

        # Project to vocabulary
        logits = linear(embeddings, self.output_layer_weight)

        return logits

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "openai-community/gpt2",
        dtype: torch.dtype = torch.float16,
    ) -> "GPT2":
        """Load a pretrained GPT-2 model from HuggingFace Hub."""
        config = load_gpt2_config(repo_id=repo_id, dtype=dtype)
        model = cls(config)
        model = load_gpt2_weights(model, repo_id=repo_id)
        return model
