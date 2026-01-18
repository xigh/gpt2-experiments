//! Async Causal Multi-Head Attention with Tokio
//!
//! Uses tokio::join! to run Q, K, V projections in parallel.

use std::sync::Arc;

use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::tensor::{matmul_async, Tensor, TensorError};

/// Multi-Head Attention layer
pub struct MultiHeadAttention {
    // Separate Q, K, V weights for parallel execution
    pub q_weight: Arc<Tensor>,
    pub k_weight: Arc<Tensor>,
    pub v_weight: Arc<Tensor>,
    pub q_bias: Arc<Tensor>,
    pub k_bias: Arc<Tensor>,
    pub v_bias: Arc<Tensor>,
    pub out_weight: Arc<Tensor>,
    pub out_bias: Arc<Tensor>,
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
        let embed_dim = config.embedding_dimension;

        // Split qkv_weight [embed_dim, 3*embed_dim] into Q, K, V [embed_dim, embed_dim] each
        let mut q_data = vec![0.0; embed_dim * embed_dim];
        let mut k_data = vec![0.0; embed_dim * embed_dim];
        let mut v_data = vec![0.0; embed_dim * embed_dim];

        for i in 0..embed_dim {
            let src_base = i * 3 * embed_dim;
            let dst_base = i * embed_dim;
            for j in 0..embed_dim {
                q_data[dst_base + j] = qkv_weight.data[src_base + j];
                k_data[dst_base + j] = qkv_weight.data[src_base + embed_dim + j];
                v_data[dst_base + j] = qkv_weight.data[src_base + 2 * embed_dim + j];
            }
        }

        // Split qkv_bias [3*embed_dim] into Q, K, V [embed_dim] each
        let q_bias_data: Vec<f32> = qkv_bias.data[0..embed_dim].to_vec();
        let k_bias_data: Vec<f32> = qkv_bias.data[embed_dim..2*embed_dim].to_vec();
        let v_bias_data: Vec<f32> = qkv_bias.data[2*embed_dim..3*embed_dim].to_vec();

        Self {
            q_weight: Arc::new(Tensor::from_data(q_data, vec![embed_dim, embed_dim]).unwrap()),
            k_weight: Arc::new(Tensor::from_data(k_data, vec![embed_dim, embed_dim]).unwrap()),
            v_weight: Arc::new(Tensor::from_data(v_data, vec![embed_dim, embed_dim]).unwrap()),
            q_bias: Arc::new(Tensor::from_data(q_bias_data, vec![embed_dim]).unwrap()),
            k_bias: Arc::new(Tensor::from_data(k_bias_data, vec![embed_dim]).unwrap()),
            v_bias: Arc::new(Tensor::from_data(v_bias_data, vec![embed_dim]).unwrap()),
            out_weight: Arc::new(out_weight),
            out_bias: Arc::new(out_bias),
            num_heads: config.num_heads,
            head_dim: config.head_dimension(),
            embed_dim,
        }
    }

    pub fn num_parameters(&self) -> usize {
        self.q_weight.size()
            + self.k_weight.size()
            + self.v_weight.size()
            + self.q_bias.size()
            + self.k_bias.size()
            + self.v_bias.size()
            + self.out_weight.size()
            + self.out_bias.size()
    }

    pub async fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
        layer_idx: usize,
    ) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        // Project Q, K, V in parallel using tokio::join!
        let (q, new_k, new_v) = self.project_qkv_parallel(x).await?;

        // Update cache with new K, V
        cache.append(layer_idx, new_k, new_v);

        // Get full K, V from cache
        let full_k = cache.get_keys(layer_idx);
        let full_v = cache.get_values(layer_idx);
        let cached_len = full_k.shape[0];

        // Compute attention scores
        let scores = self.compute_attention_scores(&q, full_k, seq_len, cached_len);

        // Apply causal mask and softmax
        let position_offset = cached_len - seq_len;
        let attn_weights = self.apply_causal_mask_and_softmax(scores, seq_len, cached_len, position_offset);

        // Apply attention to values
        let attn_output = self.apply_attention(&attn_weights, full_v, seq_len, cached_len);

        // Project output (async matmul)
        self.project_output_async(attn_output, seq_len).await
    }

    /// Project Q, K, V in parallel using tokio::join!
    async fn project_qkv_parallel(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor), TensorError> {
        let seq_len = x.shape[0];

        // Clone x into 3 Arcs for parallel use
        let x_for_q = Arc::new(x.clone());
        let x_for_k = Arc::new(x.clone());
        let x_for_v = Arc::new(x.clone());

        // Run all 3 matmuls in parallel
        let (q_result, k_result, v_result) = tokio::join!(
            matmul_async(x_for_q, self.q_weight.clone()),
            matmul_async(x_for_k, self.k_weight.clone()),
            matmul_async(x_for_v, self.v_weight.clone())
        );

        let mut q = q_result?;
        let mut k = k_result?;
        let mut v = v_result?;

        // Add biases
        for i in 0..seq_len {
            let base = i * self.embed_dim;
            for j in 0..self.embed_dim {
                q.data[base + j] += self.q_bias.data[j];
                k.data[base + j] += self.k_bias.data[j];
                v.data[base + j] += self.v_bias.data[j];
            }
        }

        Ok((q, k, v))
    }

    fn compute_attention_scores(
        &self,
        q: &Tensor,
        k: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Tensor {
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

        scores
    }

    fn apply_causal_mask_and_softmax(
        &self,
        mut scores: Tensor,
        query_len: usize,
        cached_len: usize,
        position_offset: usize,
    ) -> Tensor {
        for h in 0..self.num_heads {
            for i in 0..query_len {
                let abs_pos = position_offset + i;
                let row_base = (h * query_len + i) * cached_len;
                let valid_len = (abs_pos + 1).min(cached_len);

                let mut max_val = f32::NEG_INFINITY;
                for j in 0..valid_len {
                    if scores.data[row_base + j] > max_val {
                        max_val = scores.data[row_base + j];
                    }
                }

                let mut sum = 0.0;
                for j in 0..valid_len {
                    let exp_val = (scores.data[row_base + j] - max_val).exp();
                    scores.data[row_base + j] = exp_val;
                    sum += exp_val;
                }

                for j in 0..valid_len {
                    scores.data[row_base + j] /= sum;
                }

                for j in valid_len..cached_len {
                    scores.data[row_base + j] = 0.0;
                }
            }
        }

        scores
    }

    fn apply_attention(
        &self,
        attn_weights: &Tensor,
        v: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Tensor {
        let mut output = Tensor::zeros(vec![query_len, self.embed_dim]);

        for h in 0..self.num_heads {
            let head_base = h * self.head_dim;
            for i in 0..query_len {
                let w_row_base = (h * query_len + i) * cached_len;
                for d in 0..self.head_dim {
                    let mut sum = 0.0;
                    for j in 0..cached_len {
                        let v_idx = j * self.embed_dim + head_base + d;
                        sum += attn_weights.data[w_row_base + j] * v.data[v_idx];
                    }
                    output.data[i * self.embed_dim + head_base + d] = sum;
                }
            }
        }

        output
    }

    async fn project_output_async(&self, attn_output: Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        let attn_arc = Arc::new(attn_output);
        let projected = matmul_async(attn_arc, self.out_weight.clone()).await?;

        let mut output_data = projected.data;
        for i in 0..seq_len {
            let base = i * self.embed_dim;
            for j in 0..self.embed_dim {
                output_data[base + j] += self.out_bias.data[j];
            }
        }

        Tensor::from_data(output_data, vec![seq_len, self.embed_dim])
    }
}
