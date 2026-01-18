"""
Tensor Operations - PyTorch Implementation
------------------------------------------
Basic tensor operations for GPT-2.
"""

import math
from typing import Optional

import torch


def gelu(x: torch.Tensor) -> torch.Tensor:
    """
    GELU activation using tanh approximation (as in original GPT-2).

    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax activation with numerical stability."""
    x_shifted = x - torch.max(x, dim=dim, keepdim=True).values
    exp_x = torch.exp(x_shifted)
    return exp_x / torch.sum(exp_x, dim=dim, keepdim=True)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Layer Normalization."""
    mean = torch.mean(x, dim=-1, keepdim=True)
    var = torch.var(x, dim=-1, keepdim=True, unbiased=False)
    normalized = (x - mean) / torch.sqrt(var + eps)
    return normalized * weight + bias


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Linear transformation: x @ weight.T + bias"""
    output = x @ weight.T
    if bias is not None:
        output = output + bias
    return output


def embedding(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Embedding lookup."""
    return weight[input_ids]


def arange(start: int, stop: Optional[int] = None, step: int = 1) -> torch.Tensor:
    """Create a sequence of integers."""
    if stop is None:
        stop = start
        start = 0
    return torch.arange(start, stop, step, dtype=torch.int64)
