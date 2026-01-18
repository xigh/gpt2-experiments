//! Feed-Forward Network (MLP)
//!
//! Two-layer MLP with GELU activation.

use crate::config::GPT2Config;
use crate::tensor::{gelu, matmul, Tensor, TensorError};

/// MLP (Feed-Forward Network)
pub struct MLP {
    /// First linear layer weight [embed_dim, 4*embed_dim]
    pub fc1_weight: Tensor,
    /// First linear layer bias [4*embed_dim]
    pub fc1_bias: Tensor,
    /// Second linear layer weight [4*embed_dim, embed_dim]
    pub fc2_weight: Tensor,
    /// Second linear layer bias [embed_dim]
    pub fc2_bias: Tensor,
    /// Embedding dimension
    pub embed_dim: usize,
    /// Hidden dimension (4 * embed_dim)
    pub hidden_dim: usize,
}

impl MLP {
    pub fn new(
        fc1_weight: Tensor,
        fc1_bias: Tensor,
        fc2_weight: Tensor,
        fc2_bias: Tensor,
        config: &GPT2Config,
    ) -> Self {
        Self {
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            embed_dim: config.embedding_dimension,
            hidden_dim: config.mlp_hidden_dimension(),
        }
    }

    pub fn num_parameters(&self) -> usize {
        self.fc1_weight.size()
            + self.fc1_bias.size()
            + self.fc2_weight.size()
            + self.fc2_bias.size()
    }

    /// Forward pass: x -> Linear -> GELU -> Linear
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // First linear: [seq_len, embed_dim] @ [embed_dim, hidden_dim]
        let mut hidden = matmul(x, &self.fc1_weight)?;

        // Add bias
        for i in 0..hidden.data.len() {
            hidden.data[i] += self.fc1_bias.data[i % self.hidden_dim];
        }

        // GELU activation
        let activated = gelu(&hidden);

        // Second linear: [seq_len, hidden_dim] @ [hidden_dim, embed_dim]
        let mut output = matmul(&activated, &self.fc2_weight)?;

        // Add bias
        for i in 0..output.data.len() {
            output.data[i] += self.fc2_bias.data[i % self.embed_dim];
        }

        Ok(output)
    }
}
