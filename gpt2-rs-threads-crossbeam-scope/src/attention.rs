//! Causal Multi-Head Attention with crossbeam::scope

use crossbeam::scope;

use crate::config::GPT2Config;
use crate::cpu::optimal_thread_count;
use crate::kv_cache::KVCache;
use crate::tensor::{matmul, Tensor, TensorError};

fn num_threads() -> usize {
    optimal_thread_count()
}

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

    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
        layer_idx: usize,
    ) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];

        let qkv = self.project_qkv(x)?;

        let (new_k, new_v) = self.extract_kv(&qkv, seq_len);
        cache.append(layer_idx, new_k, new_v);

        let full_k = cache.get_keys(layer_idx);
        let full_v = cache.get_values(layer_idx);
        let cached_len = full_k.shape[0];

        let q = self.extract_q(&qkv, seq_len);

        let scores = self.compute_attention_scores_parallel(&q, full_k, seq_len, cached_len)?;

        let position_offset = cached_len - seq_len;
        let attn_weights = self.apply_causal_mask_and_softmax(scores, seq_len, cached_len, position_offset)?;

        let attn_output = self.apply_attention_parallel(&attn_weights, full_v, seq_len, cached_len)?;

        self.project_output(attn_output, seq_len)
    }

    fn project_qkv(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let seq_len = x.shape[0];
        let qkv = matmul(x, &self.qkv_weight)?;

        let mut qkv_data = qkv.data;
        for i in 0..seq_len {
            let base = i * 3 * self.embed_dim;
            for j in 0..3 * self.embed_dim {
                qkv_data[base + j] += self.qkv_bias.data[j];
            }
        }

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

    /// Parallel attention scores using crossbeam::scope
    fn compute_attention_scores_parallel(
        &self,
        q: &Tensor,
        k: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut scores = Tensor::zeros(vec![self.num_heads, query_len, cached_len]);

        if self.num_heads >= 2 {
            let num_threads = num_threads().min(self.num_heads);
            let heads_per_thread = (self.num_heads + num_threads - 1) / num_threads;
            let head_size = query_len * cached_len;

            scope(|s| {
                let chunks: Vec<&mut [f32]> = scores
                    .data
                    .chunks_mut(heads_per_thread * head_size)
                    .collect();

                for (thread_id, chunk) in chunks.into_iter().enumerate() {
                    let start_head = thread_id * heads_per_thread;
                    let chunk_heads = chunk.len() / head_size;

                    if chunk_heads == 0 {
                        continue;
                    }

                    let q_data = &q.data;
                    let k_data = &k.data;
                    let head_dim = self.head_dim;
                    let embed_dim = self.embed_dim;

                    s.spawn(move |_| {
                        for h_local in 0..chunk_heads {
                            let h = start_head + h_local;
                            let head_base = h * head_dim;
                            let chunk_offset = h_local * head_size;

                            for i in 0..query_len {
                                let q_base = i * embed_dim + head_base;
                                for j in 0..cached_len {
                                    let k_base = j * embed_dim + head_base;
                                    let mut sum = 0.0;
                                    for d in 0..head_dim {
                                        sum += q_data[q_base + d] * k_data[k_base + d];
                                    }
                                    chunk[chunk_offset + i * cached_len + j] = sum * scale;
                                }
                            }
                        }
                    });
                }
            })
            .unwrap();
        } else {
            // Sequential for single head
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
        for h in 0..self.num_heads {
            for i in 0..query_len {
                let abs_pos = position_offset + i;
                let row_base = (h * query_len + i) * cached_len;
                let valid_len = (abs_pos + 1).min(cached_len);

                let mut max_val = f32::NEG_INFINITY;
                for j in 0..valid_len {
                    let val = scores.data[row_base + j];
                    if val > max_val {
                        max_val = val;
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

        Ok(scores)
    }

    /// Parallel attention application using crossbeam::scope
    fn apply_attention_parallel(
        &self,
        attn_weights: &Tensor,
        v: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let mut output = Tensor::zeros(vec![query_len, self.embed_dim]);

        if self.num_heads >= 2 {
            let num_threads = num_threads().min(self.num_heads);
            let heads_per_thread = (self.num_heads + num_threads - 1) / num_threads;

            // Collect results from each thread
            let mut thread_results: Vec<Vec<f32>> = vec![vec![]; num_threads];

            scope(|s| {
                for (thread_id, result_slot) in thread_results.iter_mut().enumerate() {
                    let start_head = thread_id * heads_per_thread;
                    let end_head = ((thread_id + 1) * heads_per_thread).min(self.num_heads);

                    if start_head >= end_head {
                        continue;
                    }

                    let w_data = &attn_weights.data;
                    let v_data = &v.data;
                    let head_dim = self.head_dim;
                    let embed_dim = self.embed_dim;
                    let num_heads = self.num_heads;

                    s.spawn(move |_| {
                        let mut local_output = vec![0.0; query_len * embed_dim];

                        for h in start_head..end_head {
                            let head_base = h * head_dim;
                            for i in 0..query_len {
                                let w_row_base = (h * query_len + i) * cached_len;
                                for d in 0..head_dim {
                                    let mut sum = 0.0;
                                    for j in 0..cached_len {
                                        let v_idx = j * embed_dim + head_base + d;
                                        sum += w_data[w_row_base + j] * v_data[v_idx];
                                    }
                                    local_output[i * embed_dim + head_base + d] = sum;
                                }
                            }
                        }

                        *result_slot = local_output;
                    });
                }
            })
            .unwrap();

            // Merge results
            for thread_result in &thread_results {
                if thread_result.is_empty() {
                    continue;
                }
                for i in 0..output.data.len() {
                    output.data[i] += thread_result[i];
                }
            }
        } else {
            // Sequential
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
        }

        Ok(output)
    }

    fn project_output(&self, attn_output: Tensor, seq_len: usize) -> Result<Tensor, TensorError> {
        let projected = matmul(&attn_output, &self.out_weight)?;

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
