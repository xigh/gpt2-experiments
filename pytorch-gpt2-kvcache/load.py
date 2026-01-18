"""
GPT-2 Model Loading - PyTorch Implementation
---------------------------------------------
Loading pretrained GPT-2 weights from HuggingFace Hub.
"""

import os

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def load_gpt2_weights(model, repo_id: str = "openai-community/gpt2", local_dir: str = None):
    """
    Load GPT-2 weights from HuggingFace Hub.

    Args:
        model: GPT2 model instance to load weights into
        repo_id: HuggingFace repository identifier
        local_dir: Local directory to cache files

    Returns:
        model: Model with loaded weights
    """
    if local_dir is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        local_dir = os.path.join(repo_root, "models", repo_id)

    weights_path = os.path.join(local_dir, "model.safetensors")
    if not os.path.exists(weights_path):
        os.makedirs(local_dir, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename="model.safetensors",
            local_dir=local_dir,
        )

    params = load_file(weights_path)

    # Token and position embeddings
    model.token_embedding_weight.copy_(torch.from_numpy(params["wte.weight"].numpy()))
    model.positional_embedding_weight.copy_(torch.from_numpy(params["wpe.weight"].numpy()))

    # Load each layer
    for layer_idx in range(len(model.layers)):
        layer = model.layers[layer_idx]

        # First LayerNorm
        layer.layer_norm1_weight.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.ln_1.weight"].numpy())
        )
        layer.layer_norm1_bias.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.ln_1.bias"].numpy())
        )

        # Attention QKV projection (transpose for our Linear convention)
        layer.attention.qkv_weight.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.attn.c_attn.weight"].numpy()).T
        )
        layer.attention.qkv_bias.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.attn.c_attn.bias"].numpy())
        )

        # Attention output projection
        layer.attention.out_weight.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.attn.c_proj.weight"].numpy()).T
        )
        layer.attention.out_bias.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.attn.c_proj.bias"].numpy())
        )

        # Second LayerNorm
        layer.layer_norm2_weight.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.ln_2.weight"].numpy())
        )
        layer.layer_norm2_bias.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.ln_2.bias"].numpy())
        )

        # MLP
        layer.mlp.fc1_weight.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.mlp.c_fc.weight"].numpy()).T
        )
        layer.mlp.fc1_bias.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.mlp.c_fc.bias"].numpy())
        )
        layer.mlp.fc2_weight.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.mlp.c_proj.weight"].numpy()).T
        )
        layer.mlp.fc2_bias.copy_(
            torch.from_numpy(params[f"h.{layer_idx}.mlp.c_proj.bias"].numpy())
        )

    # Final LayerNorm
    model.layer_norm_weight.copy_(torch.from_numpy(params["ln_f.weight"].numpy()))
    model.layer_norm_bias.copy_(torch.from_numpy(params["ln_f.bias"].numpy()))

    # Output layer uses weight tying (already shared with token_embedding_weight)

    return model
