//! Model Loader - Direct Safetensors Reading with native f16 storage
//!
//! Loads GPT-2 weights directly in f16 format for 50% memory savings.

use crate::attention::MultiHeadAttention;
use crate::config::GPT2Config;
use crate::layer::TransformerLayer;
use crate::mlp::MLP;
use crate::model::GPT2Model;
use crate::tensor::Tensor;
use half::f16;
use safetensors::SafeTensors;
use std::fs;
use std::path::Path;

/// Load GPT-2 model from a directory containing config.json and model.safetensors
pub fn load_model(model_dir: &Path) -> Result<GPT2Model, Box<dyn std::error::Error>> {
    // Load config
    let config = GPT2Config::from_model_dir(model_dir)?;

    // Load safetensors
    let weights_path = model_dir.join("model.safetensors");
    let weights_data = fs::read(&weights_path)?;
    let tensors = SafeTensors::deserialize(&weights_data)?;

    // Load embeddings
    let token_embedding = load_tensor(&tensors, "wte.weight")?;
    let position_embedding = load_tensor(&tensors, "wpe.weight")?;

    // Load final layer norm
    let ln_f_weight = load_tensor(&tensors, "ln_f.weight")?;
    let ln_f_bias = load_tensor(&tensors, "ln_f.bias")?;

    // Load transformer layers
    let mut layers = Vec::with_capacity(config.num_layers);
    for i in 0..config.num_layers {
        let layer = load_transformer_layer(&tensors, i, &config)?;
        layers.push(layer);
    }

    GPT2Model::new(
        token_embedding,
        position_embedding,
        layers,
        ln_f_weight,
        ln_f_bias,
        config,
    ).map_err(|e| e.into())
}

fn load_transformer_layer(
    tensors: &SafeTensors,
    layer_idx: usize,
    config: &GPT2Config,
) -> Result<TransformerLayer, Box<dyn std::error::Error>> {
    // Layer norms
    let ln1_weight = load_tensor(tensors, &format!("h.{}.ln_1.weight", layer_idx))?;
    let ln1_bias = load_tensor(tensors, &format!("h.{}.ln_1.bias", layer_idx))?;
    let ln2_weight = load_tensor(tensors, &format!("h.{}.ln_2.weight", layer_idx))?;
    let ln2_bias = load_tensor(tensors, &format!("h.{}.ln_2.bias", layer_idx))?;

    // Attention weights
    let qkv_weight = load_tensor(tensors, &format!("h.{}.attn.c_attn.weight", layer_idx))?;
    let qkv_bias = load_tensor(tensors, &format!("h.{}.attn.c_attn.bias", layer_idx))?;
    let out_weight = load_tensor(tensors, &format!("h.{}.attn.c_proj.weight", layer_idx))?;
    let out_bias = load_tensor(tensors, &format!("h.{}.attn.c_proj.bias", layer_idx))?;

    // MLP weights
    let fc1_weight = load_tensor(tensors, &format!("h.{}.mlp.c_fc.weight", layer_idx))?;
    let fc1_bias = load_tensor(tensors, &format!("h.{}.mlp.c_fc.bias", layer_idx))?;
    let fc2_weight = load_tensor(tensors, &format!("h.{}.mlp.c_proj.weight", layer_idx))?;
    let fc2_bias = load_tensor(tensors, &format!("h.{}.mlp.c_proj.bias", layer_idx))?;

    let attention = MultiHeadAttention::new(qkv_weight, qkv_bias, out_weight, out_bias, config);
    let mlp = MLP::new(fc1_weight, fc1_bias, fc2_weight, fc2_bias, config);

    Ok(TransformerLayer::new(
        ln1_weight,
        ln1_bias,
        attention,
        ln2_weight,
        ln2_bias,
        mlp,
        layer_idx,
        config.layer_norm_epsilon,
    ))
}

fn load_tensor(tensors: &SafeTensors, name: &str) -> Result<Tensor, Box<dyn std::error::Error>> {
    let tensor_view = tensors.tensor(name)?;
    let shape: Vec<usize> = tensor_view.shape().to_vec();

    // Convert to f16 (native storage)
    let data = convert_to_f16(tensor_view.data(), tensor_view.dtype())?;

    Ok(Tensor::from_data(data, shape)?)
}

fn convert_to_f16(data: &[u8], dtype: safetensors::Dtype) -> Result<Vec<f16>, Box<dyn std::error::Error>> {
    match dtype {
        safetensors::Dtype::F32 => {
            // Convert f32 -> f16
            let floats: Vec<f16> = data
                .chunks_exact(4)
                .map(|chunk| {
                    let f32_val = f32::from_le_bytes(chunk.try_into().unwrap());
                    f16::from_f32(f32_val)
                })
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::F16 => {
            // Already f16, just reinterpret
            let floats: Vec<f16> = data
                .chunks_exact(2)
                .map(|chunk| {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    f16::from_bits(bits)
                })
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::BF16 => {
            // Convert bf16 -> f16
            let floats: Vec<f16> = data
                .chunks_exact(2)
                .map(|chunk| {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    let f32_val = f32::from_bits((bits as u32) << 16);
                    f16::from_f32(f32_val)
                })
                .collect();
            Ok(floats)
        }
        _ => Err(format!("Unsupported dtype: {:?}", dtype).into()),
    }
}
