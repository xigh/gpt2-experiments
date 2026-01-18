use crate::config::GPT2Config;
use crate::tensor::Tensor;

/// KV-Cache for efficient autoregressive generation
///
/// Stores the Key and Value projections for each transformer layer,
/// avoiding redundant computation during text generation.
///
/// During generation:
/// - First pass (prefill): process entire prompt, cache all K,V
/// - Subsequent passes: only process new token, append to cache
pub struct KVCache {
    /// Cached keys for each layer: [seq_len_cached, embed_dim]
    pub keys: Vec<Tensor>,
    /// Cached values for each layer: [seq_len_cached, embed_dim]
    pub values: Vec<Tensor>,
    /// Current sequence length in the cache
    pub seq_len: usize,
    /// Number of layers
    pub num_layers: usize,
    /// Embedding dimension
    pub embed_dim: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
}

impl KVCache {
    /// Create a new empty KV-cache
    pub fn new(config: &GPT2Config) -> Self {
        let num_layers = config.num_layers;
        let embed_dim = config.embedding_dimension;
        let max_seq_len = config.context_window_size;

        // Initialize empty tensors for each layer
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
            max_seq_len,
        }
    }

    /// Append new keys and values for a specific layer
    ///
    /// Args:
    ///   layer_idx: Index of the transformer layer
    ///   new_k: New keys to append [new_seq_len, embed_dim]
    ///   new_v: New values to append [new_seq_len, embed_dim]
    pub fn append(&mut self, layer_idx: usize, new_k: &Tensor, new_v: &Tensor) {
        debug_assert!(layer_idx < self.num_layers);
        debug_assert_eq!(new_k.shape.len(), 2);
        debug_assert_eq!(new_v.shape.len(), 2);
        debug_assert_eq!(new_k.shape[1], self.embed_dim);
        debug_assert_eq!(new_v.shape[1], self.embed_dim);

        let new_seq_len = new_k.shape[0];

        if self.seq_len == 0 {
            // First append: just clone the tensors
            self.keys[layer_idx] = new_k.clone();
            self.values[layer_idx] = new_v.clone();
        } else {
            // Concatenate along sequence dimension
            let old_k = &self.keys[layer_idx];
            let old_v = &self.values[layer_idx];

            // Concatenate keys
            let mut k_data = old_k.data.clone();
            k_data.extend_from_slice(&new_k.data);
            self.keys[layer_idx] =
                Tensor::from_data(k_data, vec![self.seq_len + new_seq_len, self.embed_dim])
                    .expect("Invalid shape for keys");

            // Concatenate values
            let mut v_data = old_v.data.clone();
            v_data.extend_from_slice(&new_v.data);
            self.values[layer_idx] =
                Tensor::from_data(v_data, vec![self.seq_len + new_seq_len, self.embed_dim])
                    .expect("Invalid shape for values");
        }

        // Update seq_len only after processing all layers (done externally)
    }

    /// Update the cached sequence length after a full forward pass
    pub fn update_seq_len(&mut self, new_tokens: usize) {
        self.seq_len += new_tokens;
    }

    /// Get cached keys for a specific layer
    pub fn get_keys(&self, layer_idx: usize) -> &Tensor {
        &self.keys[layer_idx]
    }

    /// Get cached values for a specific layer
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

    /// Reset the cache (for a new generation)
    pub fn reset(&mut self) {
        for i in 0..self.num_layers {
            self.keys[i] = Tensor::zeros(vec![0, self.embed_dim]);
            self.values[i] = Tensor::zeros(vec![0, self.embed_dim]);
        }
        self.seq_len = 0;
    }

    /// Check if adding new_len tokens would exceed max length
    pub fn would_overflow(&self, new_len: usize) -> bool {
        self.seq_len + new_len > self.max_seq_len
    }
}
