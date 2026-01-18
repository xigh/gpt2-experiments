"""
Multi-head causal attention with torch.
"""

import math

import torch

from config import GPT2Config
from tensor_ops import linear, softmax


class CausalMultiHeadAttention:
    def __init__(self, config: GPT2Config):
        self.num_heads = config.num_heads
        self.embedding_dimension = config.embedding_dimension
        self.head_dim = self.embedding_dimension // self.num_heads

        assert self.head_dim * self.num_heads == self.embedding_dimension

        self.qkv_weight = (
            torch.randn(3 * self.embedding_dimension, self.embedding_dimension)
            * math.sqrt(2.0 / self.embedding_dimension)
        ).to(dtype=config.dtype)
        self.qkv_bias = torch.zeros(3 * self.embedding_dimension, dtype=config.dtype)

        self.out_weight = (
            torch.randn(self.embedding_dimension, self.embedding_dimension)
            * math.sqrt(2.0 / self.embedding_dimension)
        ).to(dtype=config.dtype)
        self.out_bias = torch.zeros(self.embedding_dimension, dtype=config.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_length, _ = x.shape

        qkv_proj = linear(x, self.qkv_weight, self.qkv_bias)
        q_proj, k_proj, v_proj = torch.chunk(qkv_proj, 3, dim=-1)

        q = q_proj.view(sequence_length, self.num_heads, self.head_dim).transpose(0, 1)
        k = k_proj.view(sequence_length, self.num_heads, self.head_dim).transpose(0, 1)
        v = v_proj.view(sequence_length, self.num_heads, self.head_dim).transpose(0, 1)

        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.head_dim)
        mask = torch.triu(
            torch.ones(
                sequence_length, sequence_length, dtype=torch.bool, device=scores.device
            ),
            diagonal=1,
        )
        mask_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(mask, mask_value)

        attn_weights = softmax(scores, axis=-1)
        output = torch.matmul(attn_weights, v)
        output = output.transpose(0, 1).reshape(
            sequence_length, self.embedding_dimension
        )
        output = linear(output, self.out_weight, self.out_bias)
        return output
