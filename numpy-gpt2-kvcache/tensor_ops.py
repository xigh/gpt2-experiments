"""
Tensor Operations - NumPy Implementation
------------------------------------------
Basic tensor operations module implemented with NumPy.
Replaces PyTorch basic functionalities for GPT-2.
"""

from typing import Optional

import numpy as np

from debug import trace_log


def gelu(x: np.ndarray) -> np.ndarray:
    """
    GELU (Gaussian Error Linear Unit) activation.
    Uses the tanh approximation as in the original GPT-2.

    Detailed note on the approximation:
    This implementation uses the tanh approximation described in the original paper
    (Hendrycks & Gimpel, 2016): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).

    Why this 0.044715 coefficient?
    1. It's a mathematical approximation faster to compute than the 'erf' function
       (error function) used in the exact GELU definition (x * Phi(x)).
    2. This specific approximation was chosen by OpenAI for training
       GPT-2 (and by Google for BERT).
    3. It is CRITICAL to keep this exact approximation (including the x^3 term)
       to ensure compatibility with pretrained weights. Using a standard GELU
       or another activation would degrade results.

    Args:
        x: Input array

    Returns:
        GELU(x) = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    """
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Softmax activation.

    Args:
        x: Input array
        axis: Axis along which to compute softmax

    Returns:
        Softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
    """
    # Numerical stabilization
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """
    Layer Normalization.

    Args:
        x: Input array of shape (..., hidden_size)
        weight: Gain parameter of shape (hidden_size,)
        bias: Bias parameter of shape (hidden_size,)
        eps: Small constant for numerical stability

    Returns:
        LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias
    """
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(var + eps)
    return normalized * weight + bias


def linear(
    x: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Linear transformation (fully connected layer).

    Args:
        x: Input array of shape (..., in_features)
        weight: Weight matrix of shape (out_features, in_features)
        bias: Optional bias vector of shape (out_features,)

    Returns:
        Linear(x) = x @ weight.T + bias
    """
    output = x @ weight.T
    if bias is not None:
        output = output + bias
    return output


def embedding(input_ids: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """
    Embedding lookup.

    Args:
        input_ids: Array of token IDs of shape (seq_len,)
        weight: Embedding matrix of shape (vocab_size, embedding_dim)

    Returns:
        Embedded tokens of shape (seq_len, embedding_dim)
    """
    return weight[input_ids]


once = True


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, is_causal: bool = False
) -> np.ndarray:
    """
    Scaled Dot-Product Attention.

    Args:
        q: Query tensor of shape (num_heads, seq_len, head_dim)
        k: Key tensor of shape (num_heads, seq_len, head_dim)
        v: Value tensor of shape (num_heads, seq_len, head_dim)
        is_causal: Whether to apply causal mask

    Returns:
        Attention output of shape (num_heads, seq_len, head_dim)
    """
    global once

    num_heads, seq_len, head_dim = q.shape

    # Compute attention scores
    # q @ k.T / sqrt(head_dim)
    scores = np.matmul(q, k.transpose(0, 2, 1)) / np.sqrt(head_dim)

    if once:
        trace_log(f"q={q.shape}")
        trace_log(f"k={k.shape}")
        trace_log(f"v={v.shape}")
        trace_log(f"num_heads={num_heads}")
        trace_log(f"seq_len={seq_len}")
        trace_log(f"head_dim={head_dim}")
        trace_log(f"scores={scores.shape}")

    # Causal mask if needed
    if is_causal:
        # Create lower triangular mask
        causal_mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
        scores = np.where(causal_mask, -np.inf, scores)

    # Softmax on the last dimension
    attention_weights = softmax(scores, axis=-1)

    if once:
        trace_log(f"attention_weights={attention_weights.shape}")

    # Apply attention weights to values
    output = np.matmul(attention_weights, v)

    if once:
        trace_log(f"output={output.shape}")
        once = False

    return output


def arange(start: int, stop: Optional[int] = None, step: int = 1) -> np.ndarray:
    """Create a sequence of integers."""
    if stop is None:
        stop = start
        start = 0
    return np.arange(start, stop, step, dtype=np.int64)


def cat(arrays: list, axis: int = 0) -> np.ndarray:
    """
    Concatenate arrays along an axis.

    Args:
        arrays: List of arrays to concatenate
        axis: Concatenation axis

    Returns:
        Concatenated array
    """
    return np.concatenate(arrays, axis=axis)
