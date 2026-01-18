//! GPT-2 Configuration
//!
//! Contains the model configuration loaded from config.json.

use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::Path;

/// GPT-2 model configuration
#[derive(Debug, Clone)]
pub struct GPT2Config {
    /// Vocabulary size (default: 50257)
    pub vocab_size: usize,
    /// Maximum sequence length
    pub context_window_size: usize,
    /// Embedding dimension
    pub embedding_dimension: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Layer normalization epsilon
    pub layer_norm_epsilon: f32,
}

impl Default for GPT2Config {
    fn default() -> Self {
        Self {
            vocab_size: 50257,
            context_window_size: 1024,
            embedding_dimension: 768,
            num_layers: 12,
            num_heads: 12,
            layer_norm_epsilon: 1e-5,
        }
    }
}

impl GPT2Config {
    /// Load configuration from a model directory
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let config_path = model_dir.join("config.json");
        let content = fs::read_to_string(&config_path)?;
        let json: Value = serde_json::from_str(&content)?;

        // Parse with fallbacks for field names
        let vocab_size = json.get("vocab_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(50257);

        // n_positions and n_ctx are the same thing - use n_positions first
        let context_window_size = json.get("n_positions")
            .or_else(|| json.get("n_ctx"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(1024);

        let embedding_dimension = json.get("n_embd")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(768);

        let num_layers = json.get("n_layer")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(12);

        let num_heads = json.get("n_head")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(12);

        let layer_norm_epsilon = json.get("layer_norm_epsilon")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1e-5);

        Ok(Self {
            vocab_size,
            context_window_size,
            embedding_dimension,
            num_layers,
            num_heads,
            layer_norm_epsilon,
        })
    }

    /// Get the dimension of each attention head
    pub fn head_dimension(&self) -> usize {
        self.embedding_dimension / self.num_heads
    }

    /// Get the hidden dimension in MLP (4x embedding dimension)
    pub fn mlp_hidden_dimension(&self) -> usize {
        4 * self.embedding_dimension
    }
}
