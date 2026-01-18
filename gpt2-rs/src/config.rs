use serde::{Deserialize, Serialize};

/// Configuration for GPT-2 small (117M parameters)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GPT2Config {
    /// Vocabulary size
    pub vocab_size: usize,
    /// Maximum sequence length
    pub context_window_size: usize,
    /// Embedding dimension
    pub embedding_dimension: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Epsilon for layer normalization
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
    /// Create a new GPT-2 configuration
    pub fn new() -> Self {
        Self::default()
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
