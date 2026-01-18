"""
GPT-2 Model Loading - NumPy Implementation
-----------------------------------------
Loading pretrained GPT-2 weights from HuggingFace Hub.
"""

import os

from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

from debug import debug_log


def load_gpt2_weights(model, repo_id="openai-community/gpt2", local_dir=None):
    """
    Load GPT-2 weights from HuggingFace Hub without using PyTorch.

    This function downloads pretrained weights in safetensors format
    and maps them to the NumPy model attributes.

    Args:
        model: GPT2 model instance to load weights into
        repo_id: HuggingFace repository identifier
        local_dir: Local directory to cache files

    Returns:
        model: Model with loaded weights
    """
    debug_log(f"fetching model from repo {repo_id}")
    if local_dir is None:
        local_dir = f"models/{repo_id}"

    # Check if the file already exists
    weights_path = os.path.join(local_dir, "model.safetensors")
    if not os.path.exists(weights_path):
        # Download model weights
        weights_file = hf_hub_download(
            repo_id=repo_id,
            filename="model.safetensors",
            local_dir=local_dir,
        )
    else:
        weights_file = weights_path

    # Load weights with NumPy
    debug_log(f"loading {weights_file}")
    params = load_file(weights_file)

    # Map weights to our model
    # Token and position embeddings
    debug_log("initializing embedding")
    model.token_embedding_weight[:] = params["wte.weight"]
    model.positional_embedding_weight[:] = params["wpe.weight"]

    # Load each layer
    for layer_idx in range(len(model.layers)):
        debug_log(f"initializing layer {layer_idx}")
        layer = model.layers[layer_idx]

        # First LayerNorm
        layer.layer_norm1_weight[:] = params[f"h.{layer_idx}.ln_1.weight"]
        layer.layer_norm1_bias[:] = params[f"h.{layer_idx}.ln_1.bias"]

        # Attention QKV projection
        # Note: The HF model uses Conv1d, we use Linear, so we transpose
        layer.attention.qkv_weight[:] = params[f"h.{layer_idx}.attn.c_attn.weight"].T
        layer.attention.qkv_bias[:] = params[f"h.{layer_idx}.attn.c_attn.bias"]

        # Attention output projection
        layer.attention.out_weight[:] = params[f"h.{layer_idx}.attn.c_proj.weight"].T
        layer.attention.out_bias[:] = params[f"h.{layer_idx}.attn.c_proj.bias"]

        # Second LayerNorm
        layer.layer_norm2_weight[:] = params[f"h.{layer_idx}.ln_2.weight"]
        layer.layer_norm2_bias[:] = params[f"h.{layer_idx}.ln_2.bias"]

        # MLP (Feed-Forward)
        layer.mlp.fc1_weight[:] = params[f"h.{layer_idx}.mlp.c_fc.weight"].T
        layer.mlp.fc1_bias[:] = params[f"h.{layer_idx}.mlp.c_fc.bias"]
        layer.mlp.fc2_weight[:] = params[f"h.{layer_idx}.mlp.c_proj.weight"].T
        layer.mlp.fc2_bias[:] = params[f"h.{layer_idx}.mlp.c_proj.bias"]

    # Final LayerNorm
    debug_log("initializing final layer norm")
    model.layer_norm_weight[:] = params["ln_f.weight"]
    model.layer_norm_bias[:] = params["ln_f.bias"]

    # Output layer (LM head) - GPT-2 uses weight tying
    # output_layer_weight is already shared with token_embedding_weight

    return model
