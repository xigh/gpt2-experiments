"""
GPT-2 Configuration
-------------------
Contains the GPT-2 small model configuration.
"""

from dataclasses import dataclass
import json
import os
from typing import Optional

import numpy as np
from huggingface_hub import hf_hub_download

from debug import trace_log


@dataclass
class GPT2Config:
    """Configuration for GPT-2 small (117M parameters)"""

    vocab_size: int = 50257  # Vocabulary size
    context_window_size: int = 1024  # Maximum sequence length
    embedding_dimension: int = 768  # Embedding dimension
    num_layers: int = 12  # Number of transformer layers
    num_heads: int = 12  # Number of attention heads
    layer_norm_epsilon: float = 1e-5  # Epsilon for normalization
    dtype: type = np.float16  # Weight dtype

    trace_log(f"vocab_size={vocab_size}")
    trace_log(f"context_window_size={context_window_size}")
    trace_log(f"embedding_dimension={embedding_dimension}")
    trace_log(f"num_layers={num_layers}")
    trace_log(f"num_heads={num_heads}")
    trace_log(f"dtype={dtype}")


def load_gpt2_config(
    repo_id: str = "openai-community/gpt2",
    local_dir: Optional[str] = None,
    dtype: Optional[type] = None,
) -> GPT2Config:
    """
    Load GPT-2 config from config.json in the project (download if missing).
    """
    if local_dir is None:
        local_dir = f"models/{repo_id}"

    config_path = os.path.join(local_dir, "config.json")
    if not os.path.exists(config_path):
        hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            local_dir=local_dir,
        )

    with open(config_path, "r", encoding="utf-8") as config_file:
        config_data = json.load(config_file)

    context_window_size = config_data.get("n_positions") or config_data.get("n_ctx")

    return GPT2Config(
        vocab_size=config_data.get("vocab_size", GPT2Config.vocab_size),
        context_window_size=context_window_size or GPT2Config.context_window_size,
        embedding_dimension=config_data.get("n_embd", GPT2Config.embedding_dimension),
        num_layers=config_data.get("n_layer", GPT2Config.num_layers),
        num_heads=config_data.get("n_head", GPT2Config.num_heads),
        layer_norm_epsilon=config_data.get(
            "layer_norm_epsilon", GPT2Config.layer_norm_epsilon
        ),
        dtype=dtype or GPT2Config.dtype,
    )
