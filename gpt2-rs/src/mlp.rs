use crate::config::GPT2Config;
use crate::tensor::*;
use tracing::trace;

/// Multi-Layer Perceptron (Feed-Forward Network) for GPT-2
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
    /// Create new MLP layer
    pub fn new(
        fc1_weight: Tensor,
        fc1_bias: Tensor,
        fc2_weight: Tensor,
        fc2_bias: Tensor,
        config: &GPT2Config,
    ) -> Result<Self, TensorError> {
        let embed_dim = config.embedding_dimension;
        let hidden_dim = config.mlp_hidden_dimension();

        // Validate shapes
        if fc1_weight.shape != vec![embed_dim, hidden_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "fc1_weight shape must be [{}, {}], got {:?}",
                embed_dim, hidden_dim, fc1_weight.shape
            )));
        }

        if fc1_bias.shape != vec![hidden_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "fc1_bias shape must be [{}], got {:?}",
                hidden_dim, fc1_bias.shape
            )));
        }

        if fc2_weight.shape != vec![hidden_dim, embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "fc2_weight shape must be [{}, {}], got {:?}",
                hidden_dim, embed_dim, fc2_weight.shape
            )));
        }

        if fc2_bias.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "fc2_bias shape must be [{}], got {:?}",
                embed_dim, fc2_bias.shape
            )));
        }

        Ok(Self {
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            embed_dim,
            hidden_dim,
        })
    }

    /// Forward pass
    ///
    /// Args:
    ///   x: Input tensor [seq_len, embed_dim] or [batch_size, seq_len, embed_dim]
    ///
    /// Returns:
    ///   Output tensor with same shape as input
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let original_shape = x.shape.clone();

        // Handle both 2D and 3D inputs
        let (batch_size, seq_len) = match x.ndim() {
            2 => (1, x.shape[0]), // Treat as batch_size=1
            3 => (x.shape[0], x.shape[1]),
            _ => {
                return Err(TensorError::ShapeMismatch(
                    "MLP input must be 2D or 3D".to_string(),
                ));
            }
        };

        trace!(
            "mlp forward ndim={} shape={:?} embed_dim={} hidden_dim={}",
            x.ndim(),
            x.shape,
            self.embed_dim,
            self.hidden_dim
        );

        // Reshape to 2D for matrix operations: [batch_size * seq_len, embed_dim]
        let x_2d = if x.ndim() == 2 {
            x.clone() // Already 2D
        } else {
            x.reshape(vec![batch_size * seq_len, self.embed_dim])?
        };

        // Step 1: First linear layer + GeLU activation
        // [batch_size * seq_len, embed_dim] * [embed_dim, hidden_dim] -> [batch_size * seq_len, hidden_dim]
        let mut hidden = matmul(&x_2d, &self.fc1_weight)?;
        trace!("mlp fc1 output shape={:?}", hidden.shape);

        // Add bias: [batch_size * seq_len, hidden_dim] + [hidden_dim]
        for i in 0..hidden.data.len() {
            hidden.data[i] += self.fc1_bias.data[i % self.hidden_dim];
        }

        // Apply GeLU activation
        let activated = gelu(&hidden);
        trace!("mlp gelu output shape={:?}", activated.shape);

        // Step 2: Second linear layer
        // [batch_size * seq_len, hidden_dim] * [hidden_dim, embed_dim] -> [batch_size * seq_len, embed_dim]
        let mut output = matmul(&activated, &self.fc2_weight)?;
        trace!("mlp fc2 output shape={:?}", output.shape);

        // Add bias: [batch_size * seq_len, embed_dim] + [embed_dim]
        for i in 0..output.data.len() {
            output.data[i] += self.fc2_bias.data[i % self.embed_dim];
        }

        // Reshape back to original shape
        if original_shape.len() == 2 {
            Ok(output)
        } else {
            output.reshape_owned(vec![batch_size, seq_len, self.embed_dim])
        }
    }

    /// Get the number of parameters in this MLP
    pub fn num_parameters(&self) -> usize {
        self.fc1_weight.size + self.fc1_bias.size + self.fc2_weight.size + self.fc2_bias.size
    }

    /// Get the size in bytes of this MLP (assuming f32)
    pub fn size_bytes(&self) -> usize {
        self.num_parameters() * 4 // 4 bytes per f32
    }
}
