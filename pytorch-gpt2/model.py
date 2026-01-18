"""
GPT-2 model with torch.
"""

import math
from typing import Optional

import torch

from config import GPT2Config, load_gpt2_config
from layer import GPT2Layer
from load import load_gpt2_weights
from tensor_ops import arange, embedding, layer_norm, linear


class GPT2:
    def __init__(self, config: GPT2Config):
        self.config = config
        self.token_embedding_weight = (
            torch.randn(config.vocab_size, config.embedding_dimension)
            * math.sqrt(2.0 / config.vocab_size)
        ).to(dtype=config.dtype)
        self.positional_embedding_weight = (
            torch.randn(config.context_window_size, config.embedding_dimension)
            * math.sqrt(2.0 / config.context_window_size)
        ).to(dtype=config.dtype)
        self.positional_ids = arange(config.context_window_size)
        self.layers = [GPT2Layer(config) for _ in range(config.num_layers)]
        self.layer_norm_weight = torch.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm_bias = torch.zeros(
            config.embedding_dimension, dtype=config.dtype
        )
        self.output_layer_weight = self.token_embedding_weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        current_sequence_length = input_ids.shape[0]
        positions = self.positional_ids[:current_sequence_length]
        token_embeddings = embedding(input_ids, self.token_embedding_weight)
        position_embeddings = embedding(
            positions.to(dtype=torch.int64), self.positional_embedding_weight
        )
        embeddings = token_embeddings + position_embeddings

        for layer in self.layers:
            embeddings = layer.forward(embeddings)

        embeddings = layer_norm(
            embeddings,
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.config.layer_norm_epsilon,
        )
        logits = linear(embeddings, self.output_layer_weight)
        return logits

    @classmethod
    def from_pretrained(
        cls, repo_id: str = "openai-community/gpt2", dtype: torch.dtype = torch.float16
    ) -> "GPT2":
        config = load_gpt2_config(repo_id=repo_id, dtype=dtype)
        model = cls(config)
        model = load_gpt2_weights(model, repo_id=repo_id)
        return model
