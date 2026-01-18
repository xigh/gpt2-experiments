//! Transformer Layer
//!
//! Pre-LayerNorm architecture: LN -> Attention -> Residual -> LN -> MLP -> Residual

use crate::attention::MultiHeadAttention;
use crate::kv_cache::KVCache;
use crate::mlp::MLP;
use crate::tensor::{add, layer_norm, Tensor, TensorError};

/// Single transformer layer
pub struct TransformerLayer {
    /// First layer normalization
    pub ln1_weight: Tensor,
    pub ln1_bias: Tensor,
    /// Attention
    pub attention: MultiHeadAttention,
    /// Second layer normalization
    pub ln2_weight: Tensor,
    pub ln2_bias: Tensor,
    /// Feed-forward network
    pub mlp: MLP,
    /// Layer index
    pub layer_idx: usize,
    /// Layer norm epsilon
    pub ln_eps: f32,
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
        ln_eps: f32,
    ) -> Self {
        Self {
            ln1_weight,
            ln1_bias,
            attention,
            ln2_weight,
            ln2_bias,
            mlp,
            layer_idx,
            ln_eps,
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

    /// Forward pass without cache
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        // Pre-LayerNorm + Attention + Residual
        let norm1 = layer_norm(x, &self.ln1_weight, &self.ln1_bias, self.ln_eps)?;
        let attn_out = self.attention.forward(&norm1)?;
        let residual1 = add(x, &attn_out)?;

        // Pre-LayerNorm + MLP + Residual
        let norm2 = layer_norm(&residual1, &self.ln2_weight, &self.ln2_bias, self.ln_eps)?;
        let mlp_out = self.mlp.forward(&norm2)?;
        let output = add(&residual1, &mlp_out)?;

        Ok(output)
    }

    /// Forward pass with KV cache
    pub fn forward_with_cache(&self, x: &Tensor, cache: &mut KVCache) -> Result<Tensor, TensorError> {
        // Pre-LayerNorm + Attention with cache + Residual
        let norm1 = layer_norm(x, &self.ln1_weight, &self.ln1_bias, self.ln_eps)?;
        let attn_out = self.attention.forward_with_cache(&norm1, cache, self.layer_idx)?;
        let residual1 = add(x, &attn_out)?;

        // Pre-LayerNorm + MLP + Residual
        let norm2 = layer_norm(&residual1, &self.ln2_weight, &self.ln2_bias, self.ln_eps)?;
        let mlp_out = self.mlp.forward(&norm2)?;
        let output = add(&residual1, &mlp_out)?;

        Ok(output)
    }
}
