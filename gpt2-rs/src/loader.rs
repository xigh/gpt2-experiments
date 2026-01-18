use crate::attention::MultiHeadAttention;
use crate::config::GPT2Config;
use crate::layer::{TransformerLayer, TransformerStack};
use crate::mlp::MLP;
use crate::model::GPT2Model;
use crate::tensor::*;
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;

/// Metadata for tensor storage
#[derive(Debug, Deserialize)]
pub struct TensorMetadata {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub nbytes: usize,
    pub offset: usize,
}

/// Model configuration from metadata.json
#[derive(Debug, Deserialize, Clone)]
pub struct ModelConfigMetadata {
    pub vocab_size: usize,
    pub context_window_size: usize,
    pub embedding_dimension: usize,
    pub num_layers: usize,
    pub num_heads: usize,
}

impl From<ModelConfigMetadata> for GPT2Config {
    fn from(meta: ModelConfigMetadata) -> Self {
        GPT2Config {
            vocab_size: meta.vocab_size,
            context_window_size: meta.context_window_size,
            embedding_dimension: meta.embedding_dimension,
            num_layers: meta.num_layers,
            num_heads: meta.num_heads,
            layer_norm_epsilon: 1e-5,
        }
    }
}

/// Model metadata containing all tensor information
#[derive(Debug, Deserialize)]
pub struct ModelMetadata {
    pub format_version: String,
    pub model_type: String,
    pub model_config: Option<ModelConfigMetadata>,
    pub tensors: HashMap<String, TensorMetadata>,
}

/// Loader for GPT-2 models from JSON metadata + memory-mapped binary weights
pub struct ModelLoader {
    metadata: ModelMetadata,
    weights_mmap: Mmap,
}

impl ModelLoader {
    /// Load model from directory containing metadata.json and weights.bin
    /// Uses memory-mapping for weights to avoid loading everything into RAM
    pub fn from_dir(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let metadata_path = model_dir.join("metadata.json");
        let weights_path = model_dir.join("weights.bin");

        if !metadata_path.exists() {
            return Err(format!("metadata.json not found in {}", model_dir.display()).into());
        }

        if !weights_path.exists() {
            return Err(format!("weights.bin not found in {}", model_dir.display()).into());
        }

        // Load metadata
        let metadata_content = fs::read_to_string(&metadata_path)?;
        let metadata: ModelMetadata = serde_json::from_str(&metadata_content)?;

        // Memory-map weights file (no copy, OS loads pages on demand)
        let weights_file = File::open(&weights_path)?;
        let weights_mmap = unsafe { Mmap::map(&weights_file)? };

        Ok(Self {
            metadata,
            weights_mmap,
        })
    }

    /// Load GPT-2 model, using config from metadata if available
    pub fn load_gpt2(&self) -> Result<GPT2Model, Box<dyn std::error::Error>> {
        let config = self.get_config();
        self.load_gpt2_with_config(&config)
    }

    /// Get model configuration from metadata or use default
    pub fn get_config(&self) -> GPT2Config {
        match &self.metadata.model_config {
            Some(meta_config) => meta_config.clone().into(),
            None => GPT2Config::default(),
        }
    }

    /// Load GPT-2 model with custom configuration
    pub fn load_gpt2_with_config(
        &self,
        config: &GPT2Config,
    ) -> Result<GPT2Model, Box<dyn std::error::Error>> {
        // Load embeddings
        let token_embedding_weight = self.load_tensor("wte.weight")?;
        let positional_embedding_weight = self.load_tensor("wpe.weight")?;

        // Load final layer norm
        let layer_norm_weight = self.load_tensor("ln_f.weight")?;
        let layer_norm_bias = self.load_tensor("ln_f.bias")?;

        // Load transformer layers
        let mut layers = Vec::new();
        for layer_idx in 0..config.num_layers {
            let layer = self.load_transformer_layer(layer_idx, config)?;
            layers.push(layer);
        }

        let transformer_stack = TransformerStack::new(layers, config.clone())?;

        Ok(GPT2Model::new(
            token_embedding_weight,
            positional_embedding_weight,
            transformer_stack,
            layer_norm_weight,
            layer_norm_bias,
            config.clone(),
        )?)
    }

    /// Load a single transformer layer
    fn load_transformer_layer(
        &self,
        layer_idx: usize,
        config: &GPT2Config,
    ) -> Result<TransformerLayer, Box<dyn std::error::Error>> {
        // Load layer norm weights
        let layer_norm1_weight = self.load_tensor(&format!("h.{}.ln_1.weight", layer_idx))?;
        let layer_norm1_bias = self.load_tensor(&format!("h.{}.ln_1.bias", layer_idx))?;
        let layer_norm2_weight = self.load_tensor(&format!("h.{}.ln_2.weight", layer_idx))?;
        let layer_norm2_bias = self.load_tensor(&format!("h.{}.ln_2.bias", layer_idx))?;

        // Load attention weights
        let qkv_weight = self.load_tensor(&format!("h.{}.attn.c_attn.weight", layer_idx))?;
        let qkv_bias = self.load_tensor(&format!("h.{}.attn.c_attn.bias", layer_idx))?;
        let out_weight = self.load_tensor(&format!("h.{}.attn.c_proj.weight", layer_idx))?;
        let out_bias = self.load_tensor(&format!("h.{}.attn.c_proj.bias", layer_idx))?;

        // Load MLP weights
        let fc1_weight = self.load_tensor(&format!("h.{}.mlp.c_fc.weight", layer_idx))?;
        let fc1_bias = self.load_tensor(&format!("h.{}.mlp.c_fc.bias", layer_idx))?;
        let fc2_weight = self.load_tensor(&format!("h.{}.mlp.c_proj.weight", layer_idx))?;
        let fc2_bias = self.load_tensor(&format!("h.{}.mlp.c_proj.bias", layer_idx))?;

        // Create attention and MLP
        let attention =
            MultiHeadAttention::new(qkv_weight, qkv_bias, out_weight, out_bias, config)?;

        let mlp = MLP::new(fc1_weight, fc1_bias, fc2_weight, fc2_bias, config)?;

        Ok(TransformerLayer::new(
            layer_norm1_weight,
            layer_norm1_bias,
            attention,
            layer_norm2_weight,
            layer_norm2_bias,
            mlp,
            layer_idx,
        )?)
    }

    /// Load a single tensor by name from memory-mapped weights
    pub fn load_tensor(&self, name: &str) -> Result<Tensor, Box<dyn std::error::Error>> {
        let tensor_meta = self
            .metadata
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor '{}' not found in metadata", name))?;

        // Validate data type (only f32 supported for now)
        if tensor_meta.dtype != "float32" {
            return Err(format!(
                "Unsupported dtype '{}' for tensor '{}'",
                tensor_meta.dtype, name
            )
            .into());
        }

        // Check bounds
        let end_offset = tensor_meta.offset + tensor_meta.nbytes;
        if end_offset > self.weights_mmap.len() {
            return Err(format!("Tensor '{}' extends beyond weights file", name).into());
        }

        // Extract raw bytes from mmap (zero-copy read)
        let raw_data = &self.weights_mmap[tensor_meta.offset..end_offset];

        // Convert to f32 array
        let num_elements = tensor_meta.nbytes / 4; // 4 bytes per f32
        if num_elements * 4 != tensor_meta.nbytes {
            return Err(format!("Invalid tensor size for '{}' (not multiple of 4)", name).into());
        }

        let mut data = Vec::with_capacity(num_elements);
        for chunk in raw_data.chunks_exact(4) {
            let bytes: [u8; 4] = chunk
                .try_into()
                .map_err(|_| format!("Invalid data alignment for tensor '{}'", name))?;
            data.push(f32::from_le_bytes(bytes));
        }

        Tensor::from_data(data, tensor_meta.shape.clone())
            .map_err(|e| format!("Failed to create tensor '{}': {}", name, e).into())
    }

    /// Get list of all available tensor names
    pub fn list_tensors(&self) -> Vec<&String> {
        self.metadata.tensors.keys().collect()
    }

    /// Get metadata for a specific tensor
    pub fn get_tensor_metadata(&self, name: &str) -> Option<&TensorMetadata> {
        self.metadata.tensors.get(name)
    }

    /// Get total number of tensors
    pub fn num_tensors(&self) -> usize {
        self.metadata.tensors.len()
    }

    /// Get total weights size in bytes
    pub fn weights_size_bytes(&self) -> usize {
        self.weights_mmap.len()
    }
}

/// Quick loader function for convenience
pub fn load_gpt2_model(model_dir: &Path) -> Result<GPT2Model, Box<dyn std::error::Error>> {
    let loader = ModelLoader::from_dir(model_dir)?;
    loader.load_gpt2()
}

/// Quick loader function with custom config
pub fn load_gpt2_model_with_config(
    model_dir: &Path,
    config: &GPT2Config,
) -> Result<GPT2Model, Box<dyn std::error::Error>> {
    let loader = ModelLoader::from_dir(model_dir)?;
    loader.load_gpt2_with_config(config)
}
