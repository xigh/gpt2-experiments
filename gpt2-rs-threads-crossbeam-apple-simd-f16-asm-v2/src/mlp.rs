//! MLP (Feed-Forward Network) with f16 SIMD

use crate::config::GPT2Config;
use crate::tensor::{add_bias_inplace, gelu, matmul, Tensor, TensorError};

/// MLP layer (f16 weights)
pub struct MLP {
    pub fc1_weight: Tensor,
    pub fc1_bias: Tensor,
    pub fc2_weight: Tensor,
    pub fc2_bias: Tensor,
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
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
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

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // FC1
        let fc1 = matmul(x, &self.fc1_weight)?;
        let mut fc1_data = fc1.data;
        for i in 0..seq_len {
            let base = i * self.hidden_dim;
            let row = &mut fc1_data[base..base + self.hidden_dim];
            add_bias_inplace(row, &self.fc1_bias.data);
        }
        let fc1_biased = Tensor::from_data(fc1_data, vec![seq_len, self.hidden_dim])?;

        // GELU
        let activated = gelu(&fc1_biased);

        // FC2
        let fc2 = matmul(&activated, &self.fc2_weight)?;
        let mut output_data = fc2.data;
        for i in 0..seq_len {
            let base = i * self.embed_dim;
            let row = &mut output_data[base..base + self.embed_dim];
            add_bias_inplace(row, &self.fc2_bias.data);
        }

        Tensor::from_data(output_data, vec![seq_len, self.embed_dim])
    }
}
