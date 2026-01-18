//! MLP (Feed-Forward Network) with Rayon parallelization

use rayon::prelude::*;

use crate::config::GPT2Config;
use crate::tensor::{gelu, matmul, Tensor, TensorError};

/// MLP layer (2-layer feed-forward network with GELU)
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

        // FC1: [seq_len, embed_dim] @ [embed_dim, hidden_dim] -> [seq_len, hidden_dim]
        let fc1 = matmul(x, &self.fc1_weight)?;

        // Add bias (parallel)
        let fc1_data: Vec<f32> = fc1
            .data
            .par_chunks(self.hidden_dim)
            .flat_map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v + self.fc1_bias.data[i])
                    .collect::<Vec<f32>>()
            })
            .collect();
        let fc1_biased = Tensor::from_data(fc1_data, vec![seq_len, self.hidden_dim])?;

        // GELU activation (parallel)
        let activated = gelu(&fc1_biased);

        // FC2: [seq_len, hidden_dim] @ [hidden_dim, embed_dim] -> [seq_len, embed_dim]
        let fc2 = matmul(&activated, &self.fc2_weight)?;

        // Add bias (parallel)
        let output_data: Vec<f32> = fc2
            .data
            .par_chunks(self.embed_dim)
            .flat_map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v + self.fc2_bias.data[i])
                    .collect::<Vec<f32>>()
            })
            .collect();

        Tensor::from_data(output_data, vec![seq_len, self.embed_dim])
    }
}
