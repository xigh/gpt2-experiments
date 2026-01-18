//! KV Cache for efficient autoregressive generation
//!
//! Stores Key and Value projections to avoid recomputation.

use crate::tensor::Tensor;

/// KV Cache
pub struct KVCache {
    /// Cached keys per layer: [seq_len, embed_dim]
    keys: Vec<Tensor>,
    /// Cached values per layer: [seq_len, embed_dim]
    values: Vec<Tensor>,
    /// Current sequence length
    seq_len: usize,
    /// Number of layers
    num_layers: usize,
    /// Embedding dimension
    embed_dim: usize,
}

impl KVCache {
    /// Create a new empty cache
    pub fn new(num_layers: usize, embed_dim: usize) -> Self {
        let keys = (0..num_layers)
            .map(|_| Tensor::zeros(vec![0, embed_dim]))
            .collect();
        let values = (0..num_layers)
            .map(|_| Tensor::zeros(vec![0, embed_dim]))
            .collect();

        Self {
            keys,
            values,
            seq_len: 0,
            num_layers,
            embed_dim,
        }
    }

    /// Append new keys and values for a layer
    pub fn append(&mut self, layer_idx: usize, new_k: Tensor, new_v: Tensor) {
        let new_len = new_k.shape[0];

        if self.seq_len == 0 {
            // First append
            self.keys[layer_idx] = new_k;
            self.values[layer_idx] = new_v;
        } else {
            // Concatenate
            let mut k_data = self.keys[layer_idx].data.clone();
            k_data.extend_from_slice(&new_k.data);
            self.keys[layer_idx] = Tensor::from_data(
                k_data,
                vec![self.seq_len + new_len, self.embed_dim],
            ).unwrap();

            let mut v_data = self.values[layer_idx].data.clone();
            v_data.extend_from_slice(&new_v.data);
            self.values[layer_idx] = Tensor::from_data(
                v_data,
                vec![self.seq_len + new_len, self.embed_dim],
            ).unwrap();
        }
    }

    /// Update sequence length after full forward pass
    pub fn update_seq_len(&mut self, new_tokens: usize) {
        self.seq_len += new_tokens;
    }

    /// Get cached keys for a layer
    pub fn get_keys(&self, layer_idx: usize) -> &Tensor {
        &self.keys[layer_idx]
    }

    /// Get cached values for a layer
    pub fn get_values(&self, layer_idx: usize) -> &Tensor {
        &self.values[layer_idx]
    }

    /// Get current cached sequence length
    pub fn cached_len(&self) -> usize {
        self.seq_len
    }

    /// Check if cache is empty
    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }
}
