//! GPT-2 Model with f16 storage and f32 SIMD compute

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::layer::TransformerLayer;
use crate::tensor::{layer_norm, matmul, transpose, Tensor, TensorError};
use half::f16;

/// GPT-2 Model with f16 weights
pub struct GPT2Model {
    pub token_embedding: Tensor,
    pub token_embedding_t: Tensor,
    pub position_embedding: Tensor,
    pub layers: Vec<TransformerLayer>,
    pub ln_f_weight: Tensor,
    pub ln_f_bias: Tensor,
    pub config: GPT2Config,
}

impl GPT2Model {
    pub fn new(
        token_embedding: Tensor,
        position_embedding: Tensor,
        layers: Vec<TransformerLayer>,
        ln_f_weight: Tensor,
        ln_f_bias: Tensor,
        config: GPT2Config,
    ) -> Result<Self, TensorError> {
        let token_embedding_t = transpose(&token_embedding)?;

        Ok(Self {
            token_embedding,
            token_embedding_t,
            position_embedding,
            layers,
            ln_f_weight,
            ln_f_bias,
            config,
        })
    }

    pub fn forward_with_cache(
        &self,
        input_ids: &[u32],
        cache: &mut KVCache,
        position_offset: usize,
    ) -> Result<Tensor, TensorError> {
        let embeddings = self.get_embeddings(input_ids, position_offset)?;

        let mut hidden = embeddings;
        for layer in &self.layers {
            hidden = layer.forward_with_cache(&hidden, cache)?;
        }

        let normalized = layer_norm(
            &hidden,
            &self.ln_f_weight,
            &self.ln_f_bias,
            self.config.layer_norm_epsilon,
        )?;

        matmul(&normalized, &self.token_embedding_t)
    }

    /// Get embeddings with f32 SIMD addition
    #[cfg(target_arch = "aarch64")]
    fn get_embeddings(&self, input_ids: &[u32], position_offset: usize) -> Result<Tensor, TensorError> {
        let seq_len = input_ids.len();
        let embed_dim = self.config.embedding_dimension;
        let mut data = vec![f16::ZERO; seq_len * embed_dim];

        for (i, &token_id) in input_ids.iter().enumerate() {
            let token_idx = token_id as usize;
            let pos_idx = position_offset + i;

            let tok_base = token_idx * embed_dim;
            let pos_base = pos_idx * embed_dim;
            let out_base = i * embed_dim;

            // f32 SIMD: process 4 elements at a time
            let mut d = 0;
            while d + 4 <= embed_dim {
                unsafe {
                    // Load f16, convert to f32
                    let t0 = self.token_embedding.data[tok_base + d].to_f32();
                    let t1 = self.token_embedding.data[tok_base + d + 1].to_f32();
                    let t2 = self.token_embedding.data[tok_base + d + 2].to_f32();
                    let t3 = self.token_embedding.data[tok_base + d + 3].to_f32();
                    let tok_vec = vld1q_f32([t0, t1, t2, t3].as_ptr());

                    let p0 = self.position_embedding.data[pos_base + d].to_f32();
                    let p1 = self.position_embedding.data[pos_base + d + 1].to_f32();
                    let p2 = self.position_embedding.data[pos_base + d + 2].to_f32();
                    let p3 = self.position_embedding.data[pos_base + d + 3].to_f32();
                    let pos_vec = vld1q_f32([p0, p1, p2, p3].as_ptr());

                    let sum_vec = vaddq_f32(tok_vec, pos_vec);

                    // Store back to f16
                    let mut out = [0.0f32; 4];
                    vst1q_f32(out.as_mut_ptr(), sum_vec);
                    data[out_base + d] = f16::from_f32(out[0]);
                    data[out_base + d + 1] = f16::from_f32(out[1]);
                    data[out_base + d + 2] = f16::from_f32(out[2]);
                    data[out_base + d + 3] = f16::from_f32(out[3]);
                }
                d += 4;
            }

            // Scalar remainder
            while d < embed_dim {
                let tok_val = self.token_embedding.data[tok_base + d].to_f32();
                let pos_val = self.position_embedding.data[pos_base + d].to_f32();
                data[out_base + d] = f16::from_f32(tok_val + pos_val);
                d += 1;
            }
        }

        Tensor::from_data(data, vec![seq_len, embed_dim])
    }

    /// Fallback for non-aarch64
    #[cfg(not(target_arch = "aarch64"))]
    fn get_embeddings(&self, input_ids: &[u32], position_offset: usize) -> Result<Tensor, TensorError> {
        let seq_len = input_ids.len();
        let embed_dim = self.config.embedding_dimension;
        let mut data = vec![f16::ZERO; seq_len * embed_dim];

        for (i, &token_id) in input_ids.iter().enumerate() {
            let token_idx = token_id as usize;
            let pos_idx = position_offset + i;

            for d in 0..embed_dim {
                let tok_val = self.token_embedding.data[token_idx * embed_dim + d].to_f32();
                let pos_val = self.position_embedding.data[pos_idx * embed_dim + d].to_f32();
                data[i * embed_dim + d] = f16::from_f32(tok_val + pos_val);
            }
        }

        Tensor::from_data(data, vec![seq_len, embed_dim])
    }

    pub fn generate(
        &self,
        input_ids: &[u32],
        max_new_tokens: usize,
        mut on_token: impl FnMut(u32, usize) -> bool,
    ) -> Result<Vec<u32>, TensorError> {
        let mut generated = input_ids.to_vec();
        let mut cache = KVCache::new(self.config.num_layers, self.config.embedding_dimension);

        for step in 0..max_new_tokens {
            let (tokens, offset) = if cache.is_empty() {
                (input_ids.to_vec(), 0)
            } else {
                (vec![*generated.last().unwrap()], cache.cached_len())
            };

            let logits = self.forward_with_cache(&tokens, &mut cache, offset)?;
            cache.update_seq_len(tokens.len());

            // Greedy decoding (convert logits to f32 for argmax)
            let last_logits_start = (logits.shape[0] - 1) * self.config.vocab_size;
            let last_logits = &logits.data[last_logits_start..last_logits_start + self.config.vocab_size];

            let next_token = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.to_f32().partial_cmp(&b.1.to_f32()).unwrap())
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);

            generated.push(next_token);

            let stop = on_token(next_token, step + 1);
            if stop || next_token == 50256 {
                break;
            }
        }

        Ok(generated)
    }

    pub fn num_parameters(&self) -> usize {
        let layers_params: usize = self.layers.iter().map(|l| l.num_parameters()).sum();
        self.token_embedding.size()
            + self.position_embedding.size()
            + layers_params
            + self.ln_f_weight.size()
            + self.ln_f_bias.size()
    }

    /// Size in bytes (f16 = 2 bytes per element)
    pub fn size_bytes(&self) -> usize {
        self.num_parameters() * 2
    }
}
