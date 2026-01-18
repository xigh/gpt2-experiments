"""
GPT-2 Configuration - PyTorch Implementation
---------------------------------------------
Contains the GPT-2 model configuration.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional

import torch
from huggingface_hub import hf_hub_download


@dataclass
class GPT2Config:
    """Configuration for GPT-2 model."""

    vocab_size: int = 50257
    context_window_size: int = 1024
    embedding_dimension: int = 768
    num_layers: int = 12
    num_heads: int = 12
    layer_norm_epsilon: float = 1e-5
    dtype: torch.dtype = torch.float16


def load_gpt2_config(
    repo_id: str = "openai-community/gpt2",
    local_dir: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
) -> GPT2Config:
    """Load GPT-2 config from config.json (download if missing)."""
    if local_dir is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        local_dir = os.path.join(repo_root, "models", repo_id)

    config_path = os.path.join(local_dir, "config.json")
    if not os.path.exists(config_path):
        os.makedirs(local_dir, exist_ok=True)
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
