//! Model Loader - Direct Safetensors Reading
//!
//! Loads GPT-2 weights directly from safetensors files.

use crate::attention::MultiHeadAttention;
use crate::config::GPT2Config;
use crate::layer::TransformerLayer;
use crate::mlp::MLP;
use crate::model::GPT2Model;
use crate::tensor::Tensor;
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

    // Attention weights - already in correct format [in_features, out_features]
    let qkv_weight = load_tensor(tensors, &format!("h.{}.attn.c_attn.weight", layer_idx))?;
    let qkv_bias = load_tensor(tensors, &format!("h.{}.attn.c_attn.bias", layer_idx))?;
    let out_weight = load_tensor(tensors, &format!("h.{}.attn.c_proj.weight", layer_idx))?;
    let out_bias = load_tensor(tensors, &format!("h.{}.attn.c_proj.bias", layer_idx))?;

    // MLP weights - already in correct format [in_features, out_features]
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

    // Convert to f32
    let data = convert_to_f32(tensor_view.data(), tensor_view.dtype())?;

    Ok(Tensor::from_data(data, shape)?)
}

fn load_tensor_transposed(tensors: &SafeTensors, name: &str) -> Result<Tensor, Box<dyn std::error::Error>> {
    let tensor_view = tensors.tensor(name)?;
    let shape: Vec<usize> = tensor_view.shape().to_vec();

    if shape.len() != 2 {
        return Err(format!("Expected 2D tensor for transpose, got {:?}", shape).into());
    }

    let (rows, cols) = (shape[0], shape[1]);
    let data = convert_to_f32(tensor_view.data(), tensor_view.dtype())?;

    // Transpose
    let mut transposed = vec![0.0; data.len()];
    for i in 0..rows {
        for j in 0..cols {
            transposed[j * rows + i] = data[i * cols + j];
        }
    }

    Ok(Tensor::from_data(transposed, vec![cols, rows])?)
}

fn convert_to_f32(data: &[u8], dtype: safetensors::Dtype) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    match dtype {
        safetensors::Dtype::F32 => {
            let floats: Vec<f32> = data
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::F16 => {
            let floats: Vec<f32> = data
                .chunks_exact(2)
                .map(|chunk| {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    half_to_f32(bits)
                })
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::BF16 => {
            let floats: Vec<f32> = data
                .chunks_exact(2)
                .map(|chunk| {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    bf16_to_f32(bits)
                })
                .collect();
            Ok(floats)
        }
        _ => Err(format!("Unsupported dtype: {:?}", dtype).into()),
    }
}

/// Convert half-precision float to f32
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        // Subnormal or zero
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            // Subnormal
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let exp32 = (e + 127) as u32;
            f32::from_bits((sign << 31) | (exp32 << 23) | (m << 13))
        }
    } else if exp == 31 {
        // Inf or NaN
        if mant == 0 {
            f32::from_bits((sign << 31) | (0xFF << 23))
        } else {
            f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13))
        }
    } else {
        // Normalized
        let exp32 = (exp as i32 - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (exp32 << 23) | (mant << 13))
    }
}

/// Convert bfloat16 to f32
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
