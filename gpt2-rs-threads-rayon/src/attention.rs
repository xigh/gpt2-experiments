//! Causal Multi-Head Attention with Rayon parallelization

use rayon::prelude::*;

use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::tensor::{matmul, Tensor, TensorError};

/// Multi-Head Attention layer
pub struct MultiHeadAttention {
    pub qkv_weight: Tensor,
    pub qkv_bias: Tensor,
    pub out_weight: Tensor,
    pub out_bias: Tensor,
    pub num_heads: usize,
    pub head_dim: usize,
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

    /// Forward pass with KV cache
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
        layer_idx: usize,
    ) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // Project to Q, K, V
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

        // Compute attention with cached K, V (parallel over heads)
        let scores = self.compute_cached_attention_scores_parallel(&q, full_k, seq_len, cached_len)?;

        // Apply causal mask and softmax
        let position_offset = cached_len - seq_len;
        let attn_weights = self.apply_cached_causal_mask_and_softmax_parallel(scores, seq_len, cached_len, position_offset)?;

        // Apply attention to cached values
        let attn_output = self.apply_cached_attention_parallel(&attn_weights, full_v, seq_len, cached_len)?;

        // Project output
        self.project_output(attn_output, seq_len)
    }

    fn project_qkv(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // x: [seq_len, embed_dim] @ qkv_weight: [embed_dim, 3*embed_dim]
        let qkv = matmul(x, &self.qkv_weight)?;

        // Add bias (parallel)
        let qkv_data: Vec<f32> = qkv
            .data
            .par_chunks(3 * self.embed_dim)
            .flat_map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v + self.qkv_bias.data[i])
                    .collect::<Vec<f32>>()
            })
            .collect();

        Tensor::from_data(qkv_data, vec![seq_len, 3 * self.embed_dim])
    }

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

    /// Parallel attention scores computation over heads
    fn compute_cached_attention_scores_parallel(
        &self,
        q: &Tensor,
        k: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        // Parallel over heads
        let scores_data: Vec<f32> = (0..self.num_heads)
            .into_par_iter()
            .flat_map(|h| {
                let head_base = h * self.head_dim;
                let mut head_scores = vec![0.0; query_len * cached_len];

                for i in 0..query_len {
                    let q_base = i * self.embed_dim + head_base;
                    for j in 0..cached_len {
                        let k_base = j * self.embed_dim + head_base;
                        let mut sum = 0.0;
                        for d in 0..self.head_dim {
                            sum += q.data[q_base + d] * k.data[k_base + d];
                        }
                        head_scores[i * cached_len + j] = sum * scale;
                    }
                }
                head_scores
            })
            .collect();

        Tensor::from_data(scores_data, vec![self.num_heads, query_len, cached_len])
    }

    /// Parallel causal mask and softmax over heads
    fn apply_cached_causal_mask_and_softmax_parallel(
        &self,
        scores: Tensor,
        query_len: usize,
        cached_len: usize,
        position_offset: usize,
    ) -> Result<Tensor, TensorError> {
        let head_size = query_len * cached_len;

        // Parallel over heads
        let result_data: Vec<f32> = (0..self.num_heads)
            .into_par_iter()
            .flat_map(|h| {
                let head_offset = h * head_size;
                let mut head_data = vec![0.0; head_size];

                for i in 0..query_len {
                    let abs_pos = position_offset + i;
                    let row_base = i * cached_len;
                    let valid_len = (abs_pos + 1).min(cached_len);

                    // Find max
                    let mut max_val = f32::NEG_INFINITY;
                    for j in 0..valid_len {
                        let val = scores.data[head_offset + row_base + j];
                        if val > max_val {
                            max_val = val;
                        }
                    }

                    // Compute exp and sum
                    let mut sum = 0.0;
                    for j in 0..valid_len {
                        let exp_val = (scores.data[head_offset + row_base + j] - max_val).exp();
                        head_data[row_base + j] = exp_val;
                        sum += exp_val;
                    }

                    // Normalize
                    for j in 0..valid_len {
                        head_data[row_base + j] /= sum;
                    }
                    // Future positions stay 0
                }
                head_data
            })
            .collect();

        Tensor::from_data(result_data, vec![self.num_heads, query_len, cached_len])
    }

    /// Parallel attention application over heads
    fn apply_cached_attention_parallel(
        &self,
        attn_weights: &Tensor,
        v: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        // Compute per head then interleave
        let per_head_outputs: Vec<Vec<f32>> = (0..self.num_heads)
            .into_par_iter()
            .map(|h| {
                let head_base = h * self.head_dim;
                let head_w_offset = h * query_len * cached_len;
                let mut head_output = vec![0.0; query_len * self.head_dim];

                for i in 0..query_len {
                    let w_row_base = head_w_offset + i * cached_len;
                    for d in 0..self.head_dim {
                        let mut sum = 0.0;
                        for j in 0..cached_len {
                            let v_idx = j * self.embed_dim + head_base + d;
                            sum += attn_weights.data[w_row_base + j] * v.data[v_idx];
                        }
                        head_output[i * self.head_dim + d] = sum;
                    }
                }
                head_output
            })
            .collect();

        // Interleave heads back to [seq_len, embed_dim]
        let mut output_data = vec![0.0; query_len * self.embed_dim];
        for h in 0..self.num_heads {
            let head_base = h * self.head_dim;
            for i in 0..query_len {
                for d in 0..self.head_dim {
                    output_data[i * self.embed_dim + head_base + d] =
                        per_head_outputs[h][i * self.head_dim + d];
                }
            }
        }

        Tensor::from_data(output_data, vec![query_len, self.embed_dim])
    }

    fn project_output(&self, attn_output: Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        let projected = matmul(&attn_output, &self.out_weight)?;

        // Add bias (parallel)
        let output_data: Vec<f32> = projected
            .data
            .par_chunks(self.embed_dim)
            .flat_map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v + self.out_bias.data[i])
                    .collect::<Vec<f32>>()
            })
            .collect();

        Tensor::from_data(output_data, vec![seq_len, self.embed_dim])
    }
}
