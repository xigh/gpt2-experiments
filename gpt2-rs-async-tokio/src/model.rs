//! Async GPT-2 Model

use std::sync::Arc;

use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::layer::TransformerLayer;
use crate::tensor::{layer_norm, matmul_async, transpose, Tensor, TensorError};

/// GPT-2 Model
pub struct GPT2Model {
    pub token_embedding: Arc<Tensor>,
    pub token_embedding_t: Arc<Tensor>,
    pub position_embedding: Arc<Tensor>,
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
            token_embedding: Arc::new(token_embedding),
            token_embedding_t: Arc::new(token_embedding_t),
            position_embedding: Arc::new(position_embedding),
            layers,
            ln_f_weight,
            ln_f_bias,
            config,
        })
    }

    pub async fn forward_with_cache(
        &self,
        input_ids: &[u32],
        cache: &mut KVCache,
        position_offset: usize,
    ) -> Result<Tensor, TensorError> {
        let embeddings = self.get_embeddings(input_ids, position_offset)?;

        let mut hidden = embeddings;
        for layer in &self.layers {
            hidden = layer.forward_with_cache(&hidden, cache).await?;
        }

        let normalized = layer_norm(
            &hidden,
            &self.ln_f_weight,
            &self.ln_f_bias,
            self.config.layer_norm_epsilon,
        )?;

        // LM head (async)
        let normalized_arc = Arc::new(normalized);
        matmul_async(normalized_arc, self.token_embedding_t.clone()).await
    }

    fn get_embeddings(&self, input_ids: &[u32], position_offset: usize) -> Result<Tensor, TensorError> {
        let seq_len = input_ids.len();
        let embed_dim = self.config.embedding_dimension;
        let mut data = vec![0.0; seq_len * embed_dim];

        for (i, &token_id) in input_ids.iter().enumerate() {
            let token_idx = token_id as usize;
            let pos_idx = position_offset + i;

            for d in 0..embed_dim {
                let tok_val = self.token_embedding.data[token_idx * embed_dim + d];
                let pos_val = self.position_embedding.data[pos_idx * embed_dim + d];
                data[i * embed_dim + d] = tok_val + pos_val;
            }
        }

        Tensor::from_data(data, vec![seq_len, embed_dim])
    }

    pub async fn generate(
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

            let logits = self.forward_with_cache(&tokens, &mut cache, offset).await?;
            cache.update_seq_len(tokens.len());

            // Greedy decoding
            let last_logits_start = (logits.shape[0] - 1) * self.config.vocab_size;
            let last_logits = &logits.data[last_logits_start..last_logits_start + self.config.vocab_size];

            let next_token = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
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

    pub fn size_bytes(&self) -> usize {
        self.num_parameters() * 4
    }
}
