//! Async MLP with Tokio

use std::sync::Arc;

use crate::config::GPT2Config;
use crate::tensor::{gelu, matmul_async, Tensor, TensorError};

/// MLP layer
pub struct MLP {
    pub fc1_weight: Arc<Tensor>,
    pub fc1_bias: Arc<Tensor>,
    pub fc2_weight: Arc<Tensor>,
    pub fc2_bias: Arc<Tensor>,
    pub hidden_dim: usize,
    pub embed_dim: usize,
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
            fc1_weight: Arc::new(fc1_weight),
            fc1_bias: Arc::new(fc1_bias),
            fc2_weight: Arc::new(fc2_weight),
            fc2_bias: Arc::new(fc2_bias),
            hidden_dim: config.mlp_hidden_dimension(),
            embed_dim: config.embedding_dimension,
        }
    }

    pub fn num_parameters(&self) -> usize {
        self.fc1_weight.size()
            + self.fc1_bias.size()
            + self.fc2_weight.size()
            + self.fc2_bias.size()
    }

    pub async fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // FC1 (async)
        let x_arc = Arc::new(x.clone());
        let fc1 = matmul_async(x_arc, self.fc1_weight.clone()).await?;

        let mut fc1_data = fc1.data;
        for i in 0..seq_len {
            let base = i * self.hidden_dim;
            for j in 0..self.hidden_dim {
                fc1_data[base + j] += self.fc1_bias.data[j];
            }
        }
        let fc1_biased = Tensor::from_data(fc1_data, vec![seq_len, self.hidden_dim])?;

        // GELU
        let activated = gelu(&fc1_biased);

        // FC2 (async)
        let activated_arc = Arc::new(activated);
        let fc2 = matmul_async(activated_arc, self.fc2_weight.clone()).await?;

        let mut output_data = fc2.data;
        for i in 0..seq_len {
            let base = i * self.embed_dim;
            for j in 0..self.embed_dim {
                output_data[base + j] += self.fc2_bias.data[j];
            }
        }

        Tensor::from_data(output_data, vec![seq_len, self.embed_dim])
    }
}
