"""
Basic tensor ops implemented with torch.
"""

import math
from typing import Optional

import torch


def gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def softmax(x: torch.Tensor, axis: int = -1) -> torch.Tensor:
    x_shifted = x - torch.max(x, dim=axis, keepdim=True).values
    exp_x = torch.exp(x_shifted)
    return exp_x / torch.sum(exp_x, dim=axis, keepdim=True)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    normalized = (x - mean) / torch.sqrt(var + eps)
    return normalized * weight + bias


def linear(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    output = x @ weight.T
    if bias is not None:
        output = output + bias
    return output


def embedding(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return weight[input_ids]


def arange(start: int, stop: Optional[int] = None, step: int = 1) -> torch.Tensor:
    if stop is None:
        stop = start
        start = 0
    return torch.arange(start, stop, step, dtype=torch.int64)


def cat(arrays: list, axis: int = 0) -> torch.Tensor:
    return torch.cat(arrays, dim=axis)
