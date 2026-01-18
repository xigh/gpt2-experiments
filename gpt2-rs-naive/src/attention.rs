//! Causal Multi-Head Attention
//!
//! Naive implementation without optimizations.

use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::tensor::{matmul, softmax, Tensor, TensorError};

/// Multi-Head Attention layer
pub struct MultiHeadAttention {
    /// QKV projection weight [embed_dim, 3*embed_dim]
    pub qkv_weight: Tensor,
    /// QKV projection bias [3*embed_dim]
    pub qkv_bias: Tensor,
    /// Output projection weight [embed_dim, embed_dim]
    pub out_weight: Tensor,
    /// Output projection bias [embed_dim]
    pub out_bias: Tensor,
    /// Number of attention heads
    pub num_heads: usize,
    /// Dimension per head
    pub head_dim: usize,
    /// Total embedding dimension
    pub embed_dim: usize,
}

impl MultiHeadAttention {
    pub fn new(
        qkv_weight: Tensor,
        qkv_bias: Tensor,
        out_weight: Tensor,
        out_bias: Tensor,
        config: &GPT2Config,
    ) -> Self {
        Self {
            qkv_weight,
            qkv_bias,
            out_weight,
            out_bias,
            num_heads: config.num_heads,
            head_dim: config.head_dimension(),
            embed_dim: config.embedding_dimension,
        }
    }

    pub fn num_parameters(&self) -> usize {
        self.qkv_weight.size()
            + self.qkv_bias.size()
            + self.out_weight.size()
            + self.out_bias.size()
    }

    /// Forward pass without cache
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // Project to Q, K, V
        let qkv = self.project_qkv(x)?;

        // Compute attention scores
        let scores = self.compute_attention_scores(&qkv, seq_len)?;

        // Apply causal mask and softmax
        let attn_weights = self.apply_causal_mask_and_softmax(scores, seq_len)?;

        // Apply attention to values
        let attn_output = self.apply_attention(&attn_weights, &qkv, seq_len)?;

        // Project output
        self.project_output(attn_output, seq_len)
    }

    /// Forward pass with KV cache
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
        layer_idx: usize,
    ) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // Project to Q, K, V for new tokens
        let qkv = self.project_qkv(x)?;

        // Extract K, V and update cache
        let (new_k, new_v) = self.extract_kv(&qkv, seq_len);
        cache.append(layer_idx, new_k, new_v);

        // Get full K, V from cache
        let full_k = cache.get_keys(layer_idx);
        let full_v = cache.get_values(layer_idx);
        let cached_len = full_k.shape[0];

        // Extract Q
        let q = self.extract_q(&qkv, seq_len);

        // Compute attention with cached K, V
        let scores = self.compute_cached_attention_scores(&q, full_k, seq_len, cached_len)?;

        // Apply causal mask and softmax
        let position_offset = cached_len - seq_len;
        let attn_weights = self.apply_cached_causal_mask_and_softmax(scores, seq_len, cached_len, position_offset)?;

        // Apply attention to cached values
        let attn_output = self.apply_cached_attention(&attn_weights, full_v, seq_len, cached_len)?;

        // Project output
        self.project_output(attn_output, seq_len)
    }

    fn project_qkv(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // x: [seq_len, embed_dim] @ qkv_weight: [embed_dim, 3*embed_dim]
        let qkv = matmul(x, &self.qkv_weight)?;

        // Add bias
        let mut qkv_data = qkv.data;
        for i in 0..qkv_data.len() {
            qkv_data[i] += self.qkv_bias.data[i % (3 * self.embed_dim)];
        }

        Tensor::from_data(qkv_data, vec![seq_len, 3 * self.embed_dim])
    }

    fn compute_attention_scores(&self, qkv: &Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut scores = Tensor::zeros(vec![self.num_heads, seq_len, seq_len]);

        for h in 0..self.num_heads {
            let head_base = h * self.head_dim;
            for i in 0..seq_len {
                let q_base = i * 3 * self.embed_dim + head_base;
                for j in 0..seq_len {
                    let k_base = j * 3 * self.embed_dim + self.embed_dim + head_base;
                    let mut sum = 0.0;
                    for d in 0..self.head_dim {
                        sum += qkv.data[q_base + d] * qkv.data[k_base + d];
                    }
                    scores.data[(h * seq_len + i) * seq_len + j] = sum * scale;
                }
            }
        }

        Ok(scores)
    }

    fn apply_causal_mask_and_softmax(&self, mut scores: Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        for h in 0..self.num_heads {
            for i in 0..seq_len {
                let row_base = (h * seq_len + i) * seq_len;

                // Find max (only for valid positions j <= i)
                let mut max_val = f32::NEG_INFINITY;
                for j in 0..=i {
                    if scores.data[row_base + j] > max_val {
                        max_val = scores.data[row_base + j];
                    }
                }

                // Compute exp and sum
                let mut sum = 0.0;
                for j in 0..=i {
                    let exp_val = (scores.data[row_base + j] - max_val).exp();
                    scores.data[row_base + j] = exp_val;
                    sum += exp_val;
                }

                // Normalize valid positions, zero out future
                for j in 0..=i {
                    scores.data[row_base + j] /= sum;
                }
                for j in (i + 1)..seq_len {
                    scores.data[row_base + j] = 0.0;
                }
            }
        }

        Ok(scores)
    }

    fn apply_attention(&self, attn_weights: &Tensor, qkv: &Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        let mut output = Tensor::zeros(vec![seq_len, self.embed_dim]);

        for h in 0..self.num_heads {
            let head_base = h * self.head_dim;
            for i in 0..seq_len {
                let w_row_base = (h * seq_len + i) * seq_len;
                for d in 0..self.head_dim {
                    let mut sum = 0.0;
                    for j in 0..seq_len {
                        let v_base = j * 3 * self.embed_dim + 2 * self.embed_dim + head_base;
                        sum += attn_weights.data[w_row_base + j] * qkv.data[v_base + d];
                    }
                    output.data[i * self.embed_dim + head_base + d] = sum;
                }
            }
        }

        Ok(output)
    }

    fn project_output(&self, attn_output: Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        // attn_output: [seq_len, embed_dim] @ out_weight: [embed_dim, embed_dim]
        let projected = matmul(&attn_output, &self.out_weight)?;

        // Add bias
        let mut output_data = projected.data;
        for i in 0..output_data.len() {
            output_data[i] += self.out_bias.data[i % self.embed_dim];
        }

        Tensor::from_data(output_data, vec![seq_len, self.embed_dim])
    }

    // --- Cached attention methods ---

    fn extract_kv(&self, qkv: &Tensor, seq_len: usize) -> (Tensor, Tensor) {
        let mut k_data = vec![0.0; seq_len * self.embed_dim];
        let mut v_data = vec![0.0; seq_len * self.embed_dim];

        for s in 0..seq_len {
            let qkv_base = s * 3 * self.embed_dim;
            let out_base = s * self.embed_dim;
            for d in 0..self.embed_dim {
                k_data[out_base + d] = qkv.data[qkv_base + self.embed_dim + d];
                v_data[out_base + d] = qkv.data[qkv_base + 2 * self.embed_dim + d];
            }
        }

        let k = Tensor::from_data(k_data, vec![seq_len, self.embed_dim]).unwrap();
        let v = Tensor::from_data(v_data, vec![seq_len, self.embed_dim]).unwrap();
        (k, v)
    }

    fn extract_q(&self, qkv: &Tensor, seq_len: usize) -> Tensor {
        let mut q_data = vec![0.0; seq_len * self.embed_dim];

        for s in 0..seq_len {
            let qkv_base = s * 3 * self.embed_dim;
            let out_base = s * self.embed_dim;
            for d in 0..self.embed_dim {
                q_data[out_base + d] = qkv.data[qkv_base + d];
            }
        }

        Tensor::from_data(q_data, vec![seq_len, self.embed_dim]).unwrap()
    }

    fn compute_cached_attention_scores(
        &self,
        q: &Tensor,
        k: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut scores = Tensor::zeros(vec![self.num_heads, query_len, cached_len]);

        for h in 0..self.num_heads {
            let head_base = h * self.head_dim;
            for i in 0..query_len {
                let q_base = i * self.embed_dim + head_base;
                for j in 0..cached_len {
                    let k_base = j * self.embed_dim + head_base;
                    let mut sum = 0.0;
                    for d in 0..self.head_dim {
                        sum += q.data[q_base + d] * k.data[k_base + d];
                    }
                    scores.data[(h * query_len + i) * cached_len + j] = sum * scale;
                }
            }
        }

        Ok(scores)
    }

    fn apply_cached_causal_mask_and_softmax(
        &self,
        mut scores: Tensor,
        query_len: usize,
        cached_len: usize,
        position_offset: usize,
    ) -> Result<Tensor, TensorError> {
        for h in 0..self.num_heads {
            for i in 0..query_len {
                let abs_pos = position_offset + i;
                let row_base = (h * query_len + i) * cached_len;
                let valid_len = (abs_pos + 1).min(cached_len);

                // Find max
                let mut max_val = f32::NEG_INFINITY;
                for j in 0..valid_len {
                    if scores.data[row_base + j] > max_val {
                        max_val = scores.data[row_base + j];
                    }
                }

                // Compute exp and sum
                let mut sum = 0.0;
                for j in 0..valid_len {
                    let exp_val = (scores.data[row_base + j] - max_val).exp();
                    scores.data[row_base + j] = exp_val;
                    sum += exp_val;
                }

                // Normalize
                for j in 0..valid_len {
                    scores.data[row_base + j] /= sum;
                }

                // Zero out invalid positions
                for j in valid_len..cached_len {
                    scores.data[row_base + j] = 0.0;
                }
            }
        }

        Ok(scores)
    }

    fn apply_cached_attention(
        &self,
        attn_weights: &Tensor,
        v: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let mut output = Tensor::zeros(vec![query_len, self.embed_dim]);

        for h in 0..self.num_heads {
            let head_base = h * self.head_dim;
            for i in 0..query_len {
                let w_row_base = (h * query_len + i) * cached_len;
                for d in 0..self.head_dim {
                    let mut sum = 0.0;
                    for j in 0..cached_len {
                        let v_base = j * self.embed_dim + head_base;
                        sum += attn_weights.data[w_row_base + j] * v.data[v_base + d];
                    }
                    output.data[i * self.embed_dim + head_base + d] = sum;
                }
            }
        }

        Ok(output)
    }
}
