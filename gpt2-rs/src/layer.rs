use crate::attention::MultiHeadAttention;
use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::mlp::MLP;
use crate::tensor::{add, layer_norm, Tensor, TensorError};
use tracing::{debug, Level};

/// Transformer Layer Block for GPT-2
///
/// GPT-2 uses Pre-LayerNorm architecture:
/// 1. LayerNorm -> Attention -> Residual
/// 2. LayerNorm -> MLP -> Residual
pub struct TransformerLayer {
    /// First layer normalization (pre-attention)
    pub layer_norm1_weight: Tensor,
    /// First layer normalization bias
    pub layer_norm1_bias: Tensor,
    /// Multi-head attention
    pub attention: MultiHeadAttention,
    /// Second layer normalization (pre-MLP)
    pub layer_norm2_weight: Tensor,
    /// Second layer normalization bias
    pub layer_norm2_bias: Tensor,
    /// Feed-forward network
    pub mlp: MLP,
    /// Layer index (for debugging)
    pub layer_idx: usize,
}

impl TransformerLayer {
    /// Create new transformer layer
    pub fn new(
        layer_norm1_weight: Tensor,
        layer_norm1_bias: Tensor,
        attention: MultiHeadAttention,
        layer_norm2_weight: Tensor,
        layer_norm2_bias: Tensor,
        mlp: MLP,
        layer_idx: usize,
    ) -> Result<Self, TensorError> {
        let embed_dim = attention.embed_dim;

        // Validate layer norm shapes
        if layer_norm1_weight.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm1_weight shape must be [{}], got {:?}",
                embed_dim, layer_norm1_weight.shape
            )));
        }

        if layer_norm1_bias.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm1_bias shape must be [{}], got {:?}",
                embed_dim, layer_norm1_bias.shape
            )));
        }

        if layer_norm2_weight.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm2_weight shape must be [{}], got {:?}",
                embed_dim, layer_norm2_weight.shape
            )));
        }

        if layer_norm2_bias.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm2_bias shape must be [{}], got {:?}",
                embed_dim, layer_norm2_bias.shape
            )));
        }

        Ok(Self {
            layer_norm1_weight,
            layer_norm1_bias,
            attention,
            layer_norm2_weight,
            layer_norm2_bias,
            mlp,
            layer_idx,
        })
    }

    /// Forward pass with Pre-LayerNorm architecture
    ///
    /// Args:
    ///   x: Input tensor [seq_len, embed_dim] or [batch_size, seq_len, embed_dim]
    ///
    /// Returns:
    ///   Output tensor with same shape as input
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let layer_start = if tracing::enabled!(Level::DEBUG) {
            debug!("layer {} start (shape {:?})", self.layer_idx, x.shape);
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Step 1: Pre-LayerNorm + Attention + Residual
        let norm1_out = layer_norm(x, &self.layer_norm1_weight, &self.layer_norm1_bias, 1e-5)?;
        let attn_out = self.attention.forward(&norm1_out)?;
        let residual1 = add(x, &attn_out)?;

        // Step 2: Pre-LayerNorm + MLP + Residual
        let norm2_out = layer_norm(
            &residual1,
            &self.layer_norm2_weight,
            &self.layer_norm2_bias,
            1e-5,
        )?;
        let mlp_out = self.mlp.forward(&norm2_out)?;
        let output = add(&residual1, &mlp_out)?;

        if let Some(start) = layer_start {
            debug!("layer {} done: {:?}", self.layer_idx, start.elapsed());
        }

        Ok(output)
    }

    /// Forward pass with KV-cache support
    ///
    /// Args:
    ///   x: Input tensor [seq_len, embed_dim] (only new tokens if cache is populated)
    ///   cache: KV-cache to read from and update
    ///
    /// Returns:
    ///   Output tensor with same shape as input
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
    ) -> Result<Tensor, TensorError> {
        let layer_start = if tracing::enabled!(Level::DEBUG) {
            debug!(
                "layer {} start with cache (shape {:?})",
                self.layer_idx, x.shape
            );
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Step 1: Pre-LayerNorm + Attention (with cache) + Residual
        let norm1_out = layer_norm(x, &self.layer_norm1_weight, &self.layer_norm1_bias, 1e-5)?;
        let attn_out = self.attention.forward_with_cache(&norm1_out, cache, self.layer_idx)?;
        let residual1 = add(x, &attn_out)?;

        // Step 2: Pre-LayerNorm + MLP + Residual
        let norm2_out = layer_norm(
            &residual1,
            &self.layer_norm2_weight,
            &self.layer_norm2_bias,
            1e-5,
        )?;
        let mlp_out = self.mlp.forward(&norm2_out)?;
        let output = add(&residual1, &mlp_out)?;

        if let Some(start) = layer_start {
            debug!(
                "layer {} done with cache: {:?}",
                self.layer_idx,
                start.elapsed()
            );
        }

        Ok(output)
    }

    /// Get layer index
    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    /// Get embedding dimension
    pub fn embed_dim(&self) -> usize {
        self.attention.embed_dim
    }

    /// Get total number of parameters in this layer
    pub fn num_parameters(&self) -> usize {
        self.layer_norm1_weight.size + self.layer_norm1_bias.size +
        self.attention.embed_dim * self.attention.embed_dim * 3 + // QKV weights
        self.attention.embed_dim * 3 + // QKV biases
        self.attention.embed_dim * self.attention.embed_dim + // Out weight
        self.attention.embed_dim + // Out bias
        self.layer_norm2_weight.size + self.layer_norm2_bias.size +
        self.mlp.num_parameters()
    }

    /// Get size in bytes of this layer
    pub fn size_bytes(&self) -> usize {
        self.num_parameters() * 4 // 4 bytes per f32
    }
}

/// Stack of transformer layers
pub struct TransformerStack {
    /// Individual transformer layers
    pub layers: Vec<TransformerLayer>,
    /// Configuration
    pub config: GPT2Config,
}

impl TransformerStack {
    /// Create new transformer stack
    pub fn new(layers: Vec<TransformerLayer>, config: GPT2Config) -> Result<Self, TensorError> {
        // Validate that we have the correct number of layers
        if layers.len() != config.num_layers {
            return Err(TensorError::ShapeMismatch(format!(
                "Expected {} layers, got {}",
                config.num_layers,
                layers.len()
            )));
        }

        // Validate all layers have the same embedding dimension
        let expected_dim = config.embedding_dimension;
        for (i, layer) in layers.iter().enumerate() {
            if layer.embed_dim() != expected_dim {
                return Err(TensorError::ShapeMismatch(format!(
                    "Layer {} has embed_dim {}, expected {}",
                    i,
                    layer.embed_dim(),
                    expected_dim
                )));
            }
        }

        Ok(Self { layers, config })
    }

    /// Forward pass through all layers
    ///
    /// Args:
    ///   x: Input tensor [seq_len, embed_dim] or [batch_size, seq_len, embed_dim]
    ///
    /// Returns:
    ///   Output tensor with same shape as input
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let mut current = x.clone();

        for (_i, layer) in self.layers.iter().enumerate() {
            current = layer.forward(&current)?;
        }

        Ok(current)
    }

    /// Forward pass through all layers with KV-cache support
    ///
    /// Args:
    ///   x: Input tensor [seq_len, embed_dim] (only new tokens if cache is populated)
    ///   cache: KV-cache to read from and update
    ///
    /// Returns:
    ///   Output tensor with same shape as input
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
    ) -> Result<Tensor, TensorError> {
        let mut current = x.clone();

        for layer in self.layers.iter() {
            current = layer.forward_with_cache(&current, cache)?;
        }

        Ok(current)
    }

    /// Get number of layers
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Get total number of parameters in the stack
    pub fn num_parameters(&self) -> usize {
        self.layers.iter().map(|layer| layer.num_parameters()).sum()
    }

    /// Get total size in bytes of the stack
    pub fn size_bytes(&self) -> usize {
        self.layers.iter().map(|layer| layer.size_bytes()).sum()
    }

    /// Get a reference to a specific layer
    pub fn get_layer(&self, layer_idx: usize) -> Option<&TransformerLayer> {
        self.layers.get(layer_idx)
    }
}
