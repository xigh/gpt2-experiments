//! Transformer Layer

use crate::attention::MultiHeadAttention;
use crate::kv_cache::KVCache;
use crate::mlp::MLP;
use crate::tensor::{layer_norm, Tensor, TensorError};

/// A single transformer layer (Pre-LayerNorm architecture)
pub struct TransformerLayer {
    pub ln1_weight: Tensor,
    pub ln1_bias: Tensor,
    pub attention: MultiHeadAttention,
    pub ln2_weight: Tensor,
    pub ln2_bias: Tensor,
    pub mlp: MLP,
    pub layer_idx: usize,
    pub layer_norm_epsilon: f32,
}

impl TransformerLayer {
    pub fn new(
        ln1_weight: Tensor,
        ln1_bias: Tensor,
        attention: MultiHeadAttention,
        ln2_weight: Tensor,
        ln2_bias: Tensor,
        mlp: MLP,
        layer_idx: usize,
        layer_norm_epsilon: f32,
    ) -> Self {
        Self {
            ln1_weight,
            ln1_bias,
            attention,
            ln2_weight,
            ln2_bias,
            mlp,
            layer_idx,
            layer_norm_epsilon,
        }
    }

    pub fn num_parameters(&self) -> usize {
        self.ln1_weight.size()
            + self.ln1_bias.size()
            + self.attention.num_parameters()
            + self.ln2_weight.size()
            + self.ln2_bias.size()
            + self.mlp.num_parameters()
    }

    /// Forward pass with KV cache
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
    ) -> Result<Tensor, TensorError> {
        // Pre-LayerNorm architecture
        // x = x + attention(layer_norm(x))
        // x = x + mlp(layer_norm(x))

        let seq_len = x.shape[0];
        let embed_dim = x.shape[1];

        // Attention block
        let ln1_out = layer_norm(x, &self.ln1_weight, &self.ln1_bias, self.layer_norm_epsilon)?;
        let attn_out = self.attention.forward_with_cache(&ln1_out, cache, self.layer_idx)?;

        // Residual connection
        let mut x_data: Vec<f32> = x
            .data
            .iter()
            .zip(attn_out.data.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        let x_after_attn = Tensor::from_data(x_data.clone(), vec![seq_len, embed_dim])?;

        // MLP block
        let ln2_out = layer_norm(
            &x_after_attn,
            &self.ln2_weight,
            &self.ln2_bias,
            self.layer_norm_epsilon,
        )?;
        let mlp_out = self.mlp.forward(&ln2_out)?;

        // Residual connection
        for i in 0..x_data.len() {
            x_data[i] += mlp_out.data[i];
        }

        Tensor::from_data(x_data, vec![seq_len, embed_dim])
    }
}
