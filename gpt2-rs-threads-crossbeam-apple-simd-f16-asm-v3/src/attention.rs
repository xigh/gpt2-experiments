//! Causal Multi-Head Attention with f16 SIMD and crossbeam parallelization

use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::tensor::{add_bias_inplace, dot_f16, matmul, Tensor, TensorError};
use crate::thread_pool::global_pool;
use half::f16;

/// Multi-Head Attention layer (f16 weights)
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

        // Compute attention with f16 dot products
        let scores = self.compute_attention_scores_parallel(&q, full_k, seq_len, cached_len)?;

        // Apply causal mask and softmax (in f32 for numerical stability, result in f16)
        let position_offset = cached_len - seq_len;
        let attn_weights = self.apply_causal_mask_and_softmax(scores, seq_len, cached_len, position_offset)?;

        // Apply attention to values
        let attn_output = self.apply_attention_parallel(&attn_weights, full_v, seq_len, cached_len)?;

        // Project output
        self.project_output(attn_output, seq_len)
    }

    fn project_qkv(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];
        let qkv = matmul(x, &self.qkv_weight)?;

        // Add bias
        let mut qkv_data = qkv.data;
        for i in 0..seq_len {
            let base = i * 3 * self.embed_dim;
            let row = &mut qkv_data[base..base + 3 * self.embed_dim];
            add_bias_inplace(row, &self.qkv_bias.data);
        }

        Tensor::from_data(qkv_data, vec![seq_len, 3 * self.embed_dim])
    }

    fn extract_kv(&self, qkv: &Tensor, seq_len: usize) -> (Tensor, Tensor) {
        let mut k_data = vec![f16::ZERO; seq_len * self.embed_dim];
        let mut v_data = vec![f16::ZERO; seq_len * self.embed_dim];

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
        let mut q_data = vec![f16::ZERO; seq_len * self.embed_dim];

        for s in 0..seq_len {
            let qkv_base = s * 3 * self.embed_dim;
            let out_base = s * self.embed_dim;
            for d in 0..self.embed_dim {
                q_data[out_base + d] = qkv.data[qkv_base + d];
            }
        }

        Tensor::from_data(q_data, vec![seq_len, self.embed_dim]).unwrap()
    }

    /// Parallel attention scores computation with f16 SIMD dot products
    fn compute_attention_scores_parallel(
        &self,
        q: &Tensor,
        k: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let scale = f16::from_f32(1.0 / (self.head_dim as f32).sqrt());
        let mut scores = Tensor::zeros(vec![self.num_heads, query_len, cached_len]);

        let pool = global_pool();

        if self.num_heads >= 2 && pool.num_threads() > 1 {
            let num_threads = pool.num_threads().min(self.num_heads);
            let heads_per_thread = (self.num_heads + num_threads - 1) / num_threads;

            let q_ptr = q.data.as_ptr() as usize;
            let k_ptr = k.data.as_ptr() as usize;
            let s_ptr = scores.data.as_mut_ptr() as usize;

            let num_heads = self.num_heads;
            let head_dim = self.head_dim;
            let embed_dim = self.embed_dim;

            let mut jobs_sent = 0;

            for thread_id in 0..num_threads {
                let start_head = thread_id * heads_per_thread;
                let end_head = ((thread_id + 1) * heads_per_thread).min(num_heads);

                if start_head >= end_head {
                    continue;
                }

                pool.execute(thread_id, move || {
                    let q = unsafe { std::slice::from_raw_parts(q_ptr as *const f16, query_len * embed_dim) };
                    let k = unsafe { std::slice::from_raw_parts(k_ptr as *const f16, cached_len * embed_dim) };
                    let s = unsafe { std::slice::from_raw_parts_mut(s_ptr as *mut f16, num_heads * query_len * cached_len) };

                    for h in start_head..end_head {
                        let head_base = h * head_dim;
                        for i in 0..query_len {
                            let q_start = i * embed_dim + head_base;
                            let q_slice = &q[q_start..q_start + head_dim];

                            for j in 0..cached_len {
                                let k_start = j * embed_dim + head_base;
                                let k_slice = &k[k_start..k_start + head_dim];

                                // f16 SIMD dot product
                                let dot = dot_f16(q_slice, k_slice);
                                let idx = (h * query_len + i) * cached_len + j;
                                s[idx] = f16::from_f32(dot.to_f32() * scale.to_f32());
                            }
                        }
                    }
                });
                jobs_sent += 1;
            }

            pool.wait(jobs_sent);
        } else {
            // Sequential fallback
            for h in 0..self.num_heads {
                let head_base = h * self.head_dim;
                for i in 0..query_len {
                    let q_start = i * self.embed_dim + head_base;
                    let q_slice = &q.data[q_start..q_start + self.head_dim];

                    for j in 0..cached_len {
                        let k_start = j * self.embed_dim + head_base;
                        let k_slice = &k.data[k_start..k_start + self.head_dim];

                        let dot = dot_f16(q_slice, k_slice);
                        scores.data[(h * query_len + i) * cached_len + j] =
                            f16::from_f32(dot.to_f32() * scale.to_f32());
                    }
                }
            }
        }

        Ok(scores)
    }

    fn apply_causal_mask_and_softmax(
        &self,
        mut scores: Tensor,
        query_len: usize,
        cached_len: usize,
        position_offset: usize,
    ) -> Result<Tensor, TensorError> {
        // Softmax in f32 for numerical stability
        for h in 0..self.num_heads {
            for i in 0..query_len {
                let abs_pos = position_offset + i;
                let row_base = (h * query_len + i) * cached_len;
                let valid_len = (abs_pos + 1).min(cached_len);

                // Find max (in f32)
                let mut max_val = f32::NEG_INFINITY;
                for j in 0..valid_len {
                    let val = scores.data[row_base + j].to_f32();
                    if val > max_val {
                        max_val = val;
                    }
                }

                // Compute exp and sum (in f32)
                let mut sum = 0.0f32;
                for j in 0..valid_len {
                    let exp_val = (scores.data[row_base + j].to_f32() - max_val).exp();
                    scores.data[row_base + j] = f16::from_f32(exp_val);
                    sum += exp_val;
                }

                // Normalize (store as f16)
                let inv_sum = 1.0 / sum;
                for j in 0..valid_len {
                    let val = scores.data[row_base + j].to_f32() * inv_sum;
                    scores.data[row_base + j] = f16::from_f32(val);
                }

                // Zero out future positions
                for j in valid_len..cached_len {
                    scores.data[row_base + j] = f16::ZERO;
                }
            }
        }

        Ok(scores)
    }

    /// Parallel attention application
    fn apply_attention_parallel(
        &self,
        attn_weights: &Tensor,
        v: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let mut output = Tensor::zeros(vec![query_len, self.embed_dim]);

        let pool = global_pool();

        if self.num_heads >= 2 && pool.num_threads() > 1 {
            let num_threads = pool.num_threads().min(self.num_heads);
            let heads_per_thread = (self.num_heads + num_threads - 1) / num_threads;

            let w_ptr = attn_weights.data.as_ptr() as usize;
            let v_ptr = v.data.as_ptr() as usize;
            let o_ptr = output.data.as_mut_ptr() as usize;

            let num_heads = self.num_heads;
            let head_dim = self.head_dim;
            let embed_dim = self.embed_dim;

            let mut jobs_sent = 0;

            for thread_id in 0..num_threads {
                let start_head = thread_id * heads_per_thread;
                let end_head = ((thread_id + 1) * heads_per_thread).min(num_heads);

                if start_head >= end_head {
                    continue;
                }

                pool.execute(thread_id, move || {
                    let w = unsafe { std::slice::from_raw_parts(w_ptr as *const f16, num_heads * query_len * cached_len) };
                    let v = unsafe { std::slice::from_raw_parts(v_ptr as *const f16, cached_len * embed_dim) };
                    let o = unsafe { std::slice::from_raw_parts_mut(o_ptr as *mut f16, query_len * embed_dim) };

                    for h in start_head..end_head {
                        let head_base = h * head_dim;
                        for i in 0..query_len {
                            let w_row_base = (h * query_len + i) * cached_len;
                            for d in 0..head_dim {
                                let mut sum = 0.0f32;
                                for j in 0..cached_len {
                                    let v_idx = j * embed_dim + head_base + d;
                                    sum += w[w_row_base + j].to_f32() * v[v_idx].to_f32();
                                }
                                let out_idx = i * embed_dim + head_base + d;
                                o[out_idx] = f16::from_f32(sum);
                            }
                        }
                    }
                });
                jobs_sent += 1;
            }

            pool.wait(jobs_sent);
        } else {
            for h in 0..self.num_heads {
                let head_base = h * self.head_dim;
                for i in 0..query_len {
                    let w_row_base = (h * query_len + i) * cached_len;
                    for d in 0..self.head_dim {
                        let mut sum = 0.0f32;
                        for j in 0..cached_len {
                            let v_idx = j * self.embed_dim + head_base + d;
                            sum += attn_weights.data[w_row_base + j].to_f32() * v.data[v_idx].to_f32();
                        }
                        output.data[i * self.embed_dim + head_base + d] = f16::from_f32(sum);
                    }
                }
            }
        }

        Ok(output)
    }

    fn project_output(&self, attn_output: Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        let projected = matmul(&attn_output, &self.out_weight)?;

        let mut output_data = projected.data;
        for i in 0..seq_len {
            let base = i * self.embed_dim;
            let row = &mut output_data[base..base + self.embed_dim];
            add_bias_inplace(row, &self.out_bias.data);
        }

        Tensor::from_data(output_data, vec![seq_len, self.embed_dim])
    }
}
