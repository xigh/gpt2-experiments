"""
Load GPT-2 weights from Hugging Face safetensors.
"""

import os

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def load_gpt2_weights(model, repo_id="openai-community/gpt2", local_dir=None):
    if local_dir is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        local_dir = os.path.join(repo_root, "models", repo_id)

    weights_path = os.path.join(local_dir, "model.safetensors")
    if not os.path.exists(weights_path):
        weights_file = hf_hub_download(
            repo_id=repo_id,
            filename="model.safetensors",
            local_dir=local_dir,
        )
    else:
        weights_file = weights_path

    params = load_file(weights_file)

    model.token_embedding_weight.copy_(params["wte.weight"].to(model.config.dtype))
    model.positional_embedding_weight.copy_(params["wpe.weight"].to(model.config.dtype))

    for layer_idx in range(len(model.layers)):
        layer = model.layers[layer_idx]
        layer.layer_norm1_weight.copy_(
            params[f"h.{layer_idx}.ln_1.weight"].to(model.config.dtype)
        )
        layer.layer_norm1_bias.copy_(
            params[f"h.{layer_idx}.ln_1.bias"].to(model.config.dtype)
        )
        layer.attention.qkv_weight.copy_(
            params[f"h.{layer_idx}.attn.c_attn.weight"]
            .T.to(model.config.dtype)
        )
        layer.attention.qkv_bias.copy_(
            params[f"h.{layer_idx}.attn.c_attn.bias"].to(model.config.dtype)
        )
        layer.attention.out_weight.copy_(
            params[f"h.{layer_idx}.attn.c_proj.weight"]
            .T.to(model.config.dtype)
        )
        layer.attention.out_bias.copy_(
            params[f"h.{layer_idx}.attn.c_proj.bias"].to(model.config.dtype)
        )
        layer.layer_norm2_weight.copy_(
            params[f"h.{layer_idx}.ln_2.weight"].to(model.config.dtype)
        )
        layer.layer_norm2_bias.copy_(
            params[f"h.{layer_idx}.ln_2.bias"].to(model.config.dtype)
        )
        layer.mlp.fc1_weight.copy_(
            params[f"h.{layer_idx}.mlp.c_fc.weight"].T.to(model.config.dtype)
        )
        layer.mlp.fc1_bias.copy_(
            params[f"h.{layer_idx}.mlp.c_fc.bias"].to(model.config.dtype)
        )
        layer.mlp.fc2_weight.copy_(
            params[f"h.{layer_idx}.mlp.c_proj.weight"].T.to(model.config.dtype)
        )
        layer.mlp.fc2_bias.copy_(
            params[f"h.{layer_idx}.mlp.c_proj.bias"].to(model.config.dtype)
        )

    model.layer_norm_weight.copy_(params["ln_f.weight"].to(model.config.dtype))
    model.layer_norm_bias.copy_(params["ln_f.bias"].to(model.config.dtype))

    return model
