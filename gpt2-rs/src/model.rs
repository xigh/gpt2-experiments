use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::layer::TransformerStack;
use crate::tensor::*;
use tracing::{debug, info, Level};

/// Complete GPT-2 Model
///
/// Architecture:
/// 1. Token embeddings + Positional embeddings
/// 2. Stack of transformer layers
/// 3. Final layer normalization
/// 4. Language modeling head (tied embeddings)
pub struct GPT2Model {
    /// Token embedding weights [vocab_size, embed_dim]
    pub token_embedding_weight: Tensor,
    /// Transposed token embedding weights [embed_dim, vocab_size] (cached)
    pub token_embedding_weight_t: Tensor,
    /// Positional embedding weights [context_window_size, embed_dim]
    pub positional_embedding_weight: Tensor,
    /// Transformer layers
    pub transformer_stack: TransformerStack,
    /// Final layer normalization weight
    pub layer_norm_weight: Tensor,
    /// Final layer normalization bias
    pub layer_norm_bias: Tensor,
    /// Model configuration
    pub config: GPT2Config,
}

impl GPT2Model {
    /// Create new GPT-2 model
    pub fn new(
        token_embedding_weight: Tensor,
        positional_embedding_weight: Tensor,
        transformer_stack: TransformerStack,
        layer_norm_weight: Tensor,
        layer_norm_bias: Tensor,
        config: GPT2Config,
    ) -> Result<Self, TensorError> {
        let vocab_size = config.vocab_size;
        let embed_dim = config.embedding_dimension;
        let context_window_size = config.context_window_size;

        // Validate shapes
        if token_embedding_weight.shape != vec![vocab_size, embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "token_embedding_weight shape must be [{}, {}], got {:?}",
                vocab_size, embed_dim, token_embedding_weight.shape
            )));
        }

        if positional_embedding_weight.shape != vec![context_window_size, embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "positional_embedding_weight shape must be [{}, {}], got {:?}",
                context_window_size, embed_dim, positional_embedding_weight.shape
            )));
        }

        if layer_norm_weight.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm_weight shape must be [{}], got {:?}",
                embed_dim, layer_norm_weight.shape
            )));
        }

        if layer_norm_bias.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm_bias shape must be [{}], got {:?}",
                embed_dim, layer_norm_bias.shape
            )));
        }

        // Cache transposed token embeddings for lm head.
        let token_embedding_weight_t = transpose(&token_embedding_weight)?;

        Ok(Self {
            token_embedding_weight,
            token_embedding_weight_t,
            positional_embedding_weight,
            transformer_stack,
            layer_norm_weight,
            layer_norm_bias,
            config,
        })
    }

    /// Forward pass
    ///
    /// Args:
    ///   input_ids: Token IDs [seq_len] or [batch_size, seq_len]
    ///
    /// Returns:
    ///   Logits [seq_len, vocab_size] or [batch_size, seq_len, vocab_size]
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor, TensorError> {
        let original_shape = input_ids.shape.clone();

        // Handle both 1D and 2D inputs
        let (batch_size, seq_len) = match input_ids.ndim() {
            1 => (1, input_ids.shape[0]), // Treat as batch_size=1
            2 => (input_ids.shape[0], input_ids.shape[1]),
            _ => {
                return Err(TensorError::ShapeMismatch(
                    "Input must be 1D or 2D tensor of token IDs".to_string(),
                ));
            }
        };

        // Validate sequence length
        if seq_len > self.config.context_window_size {
            return Err(TensorError::ShapeMismatch(format!(
                "Sequence length {} exceeds context window {}",
                seq_len, self.config.context_window_size
            )));
        }

        // Step 1: Token embeddings
        // [batch_size, seq_len] -> [batch_size, seq_len, embed_dim]
        let token_embeddings = self.get_token_embeddings(input_ids)?;

        // Step 2: Positional embeddings
        // [seq_len, embed_dim] -> [batch_size, seq_len, embed_dim]
        let positional_embeddings = self.get_positional_embeddings(seq_len, batch_size)?;

        // Step 3: Combine embeddings
        // [batch_size, seq_len, embed_dim]
        let embeddings = add(&token_embeddings, &positional_embeddings)?;

        // Step 4: Pass through transformer layers
        // [batch_size, seq_len, embed_dim]
        let hidden_states = self.transformer_stack.forward(&embeddings)?;

        // Step 5: Final layer normalization
        // [batch_size, seq_len, embed_dim]
        let normalized = layer_norm(
            &hidden_states,
            &self.layer_norm_weight,
            &self.layer_norm_bias,
            1e-5,
        )?;

        // Step 6: Language modeling head (tied embeddings)
        // [batch_size, seq_len, embed_dim] -> [batch_size, seq_len, vocab_size]
        let logits = self.language_modeling_head(&normalized)?;

        // Reshape back to original shape (with vocab_size dimension)
        if original_shape.len() == 1 {
            logits.reshape_owned(vec![seq_len, self.config.vocab_size])
        } else {
            Ok(logits)
        }
    }

    /// Forward pass with KV-cache support
    ///
    /// Args:
    ///   input_ids: Token IDs [seq_len] - only new tokens if cache is populated
    ///   cache: KV-cache to read from and update
    ///   position_offset: Position offset for positional embeddings (= cached sequence length)
    ///
    /// Returns:
    ///   Logits [seq_len, vocab_size] for the new tokens only
    pub fn forward_with_cache(
        &self,
        input_ids: &Tensor,
        cache: &mut KVCache,
        position_offset: usize,
    ) -> Result<Tensor, TensorError> {
        let seq_len = match input_ids.ndim() {
            1 => input_ids.shape[0],
            2 => input_ids.shape[1],
            _ => {
                return Err(TensorError::ShapeMismatch(
                    "Input must be 1D or 2D tensor of token IDs".to_string(),
                ));
            }
        };

        // Validate total sequence length
        let total_len = position_offset + seq_len;
        if total_len > self.config.context_window_size {
            return Err(TensorError::ShapeMismatch(format!(
                "Total sequence length {} exceeds context window {}",
                total_len, self.config.context_window_size
            )));
        }

        // Step 1: Token embeddings (only for new tokens)
        let token_embeddings = self.get_token_embeddings(input_ids)?;

        // Step 2: Positional embeddings (with offset)
        let positional_embeddings =
            self.get_positional_embeddings_with_offset(seq_len, 1, position_offset)?;

        // Step 3: Combine embeddings
        let embeddings = add(&token_embeddings, &positional_embeddings)?;

        // Step 4: Pass through transformer layers with cache
        let hidden_states = self.transformer_stack.forward_with_cache(&embeddings, cache)?;

        // Step 5: Final layer normalization
        let normalized = layer_norm(
            &hidden_states,
            &self.layer_norm_weight,
            &self.layer_norm_bias,
            1e-5,
        )?;

        // Step 6: Language modeling head
        let logits = self.language_modeling_head(&normalized)?;

        // Return logits for new tokens
        logits.reshape_owned(vec![seq_len, self.config.vocab_size])
    }

    /// Get token embeddings for input IDs
    fn get_token_embeddings(&self, input_ids: &Tensor) -> Result<Tensor, TensorError> {
        let (batch_size, seq_len) = match input_ids.ndim() {
            1 => (1, input_ids.shape[0]),
            2 => (input_ids.shape[0], input_ids.shape[1]),
            _ => unreachable!(),
        };

        // Look up embeddings for each token
        let flat_len = batch_size * seq_len;
        let mut embedding_data = vec![0.0; flat_len * self.config.embedding_dimension];

        for (i, &token_id) in input_ids.data.iter().enumerate() {
            let token_id = token_id as usize;
            if token_id < self.config.vocab_size {
                let start_idx = token_id * self.config.embedding_dimension;
                let _end_idx = start_idx + self.config.embedding_dimension;

                for j in 0..self.config.embedding_dimension {
                    embedding_data[i * self.config.embedding_dimension + j] =
                        self.token_embedding_weight.data[start_idx + j];
                }
            }
        }

        let flat_embeddings = Tensor::from_data(
            embedding_data,
            vec![flat_len, self.config.embedding_dimension],
        )?;

        // Reshape back to [batch_size, seq_len, embed_dim]
        if input_ids.ndim() == 2 {
            flat_embeddings.reshape_owned(vec![
                batch_size,
                seq_len,
                self.config.embedding_dimension,
            ])
        } else {
            flat_embeddings.reshape_owned(vec![1, seq_len, self.config.embedding_dimension])
        }
    }

    /// Get positional embeddings
    fn get_positional_embeddings(
        &self,
        seq_len: usize,
        batch_size: usize,
    ) -> Result<Tensor, TensorError> {
        self.get_positional_embeddings_with_offset(seq_len, batch_size, 0)
    }

    /// Get positional embeddings with position offset (for KV-cache)
    fn get_positional_embeddings_with_offset(
        &self,
        seq_len: usize,
        batch_size: usize,
        offset: usize,
    ) -> Result<Tensor, TensorError> {
        // positional_embedding_weight: [context_window_size, embed_dim]
        // We need [batch_size, seq_len, embed_dim] starting from position `offset`

        let mut embedding_data = vec![0.0; batch_size * seq_len * self.config.embedding_dimension];

        for b in 0..batch_size {
            for s in 0..seq_len {
                let pos = offset + s; // Actual position in the sequence
                for d in 0..self.config.embedding_dimension {
                    let src_idx = pos * self.config.embedding_dimension + d;
                    let dst_idx = ((b * seq_len + s) * self.config.embedding_dimension) + d;
                    embedding_data[dst_idx] = self.positional_embedding_weight.data[src_idx];
                }
            }
        }

        Tensor::from_data(
            embedding_data,
            vec![batch_size, seq_len, self.config.embedding_dimension],
        )
    }

    /// Language modeling head using tied embeddings
    fn language_modeling_head(&self, hidden_states: &Tensor) -> Result<Tensor, TensorError> {
        // hidden_states: [batch_size, seq_len, embed_dim]
        // We need to multiply by token_embedding_weight transpose
        // [batch_size*seq_len, embed_dim] * [embed_dim, vocab_size] -> [batch_size*seq_len, vocab_size]

        let (batch_size, seq_len) = (hidden_states.shape[0], hidden_states.shape[1]);

        // Reshape for matrix multiplication
        let hidden_2d =
            hidden_states.reshape(vec![batch_size * seq_len, self.config.embedding_dimension])?;

        // Matrix multiplication
        let logits_2d = matmul(&hidden_2d, &self.token_embedding_weight_t)?;

        // Reshape back
        logits_2d.reshape_owned(vec![batch_size, seq_len, self.config.vocab_size])
    }

    /// Generate text autoregressively
    ///
    /// Args:
    ///   input_ids: Starting token IDs [seq_len]
    ///   max_new_tokens: Maximum number of new tokens to generate
    ///
    /// Returns:
    ///   Generated token IDs including input
    pub fn generate(
        &self,
        input_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, TensorError> {
        self.generate_with_callback(input_ids, max_new_tokens, |_id, _step| false)
    }

    /// Generate text autoregressively with a callback on each new token
    pub fn generate_with_callback<F>(
        &self,
        input_ids: &[u32],
        max_new_tokens: usize,
        mut on_token: F,
    ) -> Result<Vec<u32>, TensorError>
    where
        F: FnMut(u32, usize) -> bool,
    {
        self.generate_inner(input_ids, max_new_tokens, &mut on_token, None)
    }

    /// Generate text autoregressively with a callback and per-token timing
    pub fn generate_with_callback_profile<F>(
        &self,
        input_ids: &[u32],
        max_new_tokens: usize,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Vec<std::time::Duration>), TensorError>
    where
        F: FnMut(u32, usize) -> bool,
    {
        let mut durations = Vec::with_capacity(max_new_tokens);
        let generated = self.generate_inner(
            input_ids,
            max_new_tokens,
            &mut on_token,
            Some(&mut durations),
        )?;
        Ok((generated, durations))
    }

    fn generate_inner<F>(
        &self,
        input_ids: &[u32],
        max_new_tokens: usize,
        on_token: &mut F,
        mut profile: Option<&mut Vec<std::time::Duration>>,
    ) -> Result<Vec<u32>, TensorError>
    where
        F: FnMut(u32, usize) -> bool,
    {
        let mut generated = input_ids.to_vec();
        let prompt_len = input_ids.len();

        // Validate input length
        if prompt_len > self.config.context_window_size {
            return Err(TensorError::ShapeMismatch(format!(
                "Input length {} exceeds context window {}",
                prompt_len, self.config.context_window_size
            )));
        }

        // Initialize KV-cache
        let mut cache = KVCache::new(&self.config);

        for step in 0..max_new_tokens {
            info!(
                "generate step {}/{} (context len {}, cached {})",
                step + 1,
                max_new_tokens,
                generated.len(),
                cache.cached_len()
            );
            let debug_step_start = if tracing::enabled!(Level::DEBUG) {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let profile_step_start = if profile.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };

            // Determine which tokens to process
            let (tokens_to_process, position_offset) = if cache.is_empty() {
                // First step: process entire prompt
                (input_ids.to_vec(), 0)
            } else {
                // Subsequent steps: only process the last generated token
                (vec![*generated.last().unwrap()], cache.cached_len())
            };

            // Check for context window overflow
            if cache.would_overflow(tokens_to_process.len()) {
                // TODO: Could implement sliding window here
                return Err(TensorError::ShapeMismatch(format!(
                    "Sequence length {} would exceed context window {}",
                    cache.cached_len() + tokens_to_process.len(),
                    self.config.context_window_size
                )));
            }

            // Convert to tensor
            let input_tensor = Tensor::from_slice_u32(&tokens_to_process);

            // Forward pass with cache
            let forward_start = if tracing::enabled!(Level::DEBUG) {
                Some(std::time::Instant::now())
            } else {
                None
            };

            // Compute logits using cache
            let logits = self.forward_with_cache(&input_tensor, &mut cache, position_offset)?;

            // Update cache sequence length after forward pass
            cache.update_seq_len(tokens_to_process.len());

            if let Some(start) = forward_start {
                debug!(
                    "forward_with_cache: {:?} (new_tokens {}, cached {})",
                    start.elapsed(),
                    tokens_to_process.len(),
                    cache.cached_len()
                );
            }

            // Get next token logits (last position of output)
            let seq_len = logits.shape[0];
            let next_token_logits = &logits.data
                [(seq_len - 1) * self.config.vocab_size..seq_len * self.config.vocab_size];

            // Greedy decoding: select the token with highest probability
            let sample_start = if tracing::enabled!(Level::DEBUG) {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let next_token = self.sample_from_distribution(next_token_logits)?;
            let stop = on_token(next_token, step + 1);
            if let Some(start) = sample_start {
                debug!("sample: {:?}", start.elapsed());
            }

            // Add to generated sequence
            generated.push(next_token);

            if let Some(ref mut durations) = profile {
                if let Some(start) = profile_step_start {
                    durations.push(start.elapsed());
                }
            }

            // Optional: break on end-of-sequence token (GPT-2 typically uses 50256)
            if stop || next_token == 50256 {
                break;
            }
            if let Some(start) = debug_step_start {
                debug!("step total: {:?}", start.elapsed());
            }
        }

        Ok(generated)
    }

    /// Get the most likely next token (greedy decoding)
    fn sample_from_distribution(&self, logits: &[f32]) -> Result<u32, TensorError> {
        // Greedy: return argmax
        let (max_idx, _max_val) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .ok_or_else(|| TensorError::ShapeMismatch("Empty logits".to_string()))?;

        Ok(max_idx as u32)
    }

    /// Get total number of parameters in the model
    pub fn num_parameters(&self) -> usize {
        self.token_embedding_weight.size + // Token embeddings
        self.positional_embedding_weight.size + // Positional embeddings
        self.transformer_stack.num_parameters() + // Transformer layers
        self.layer_norm_weight.size + // Final layer norm
        self.layer_norm_bias.size // Final layer norm bias
    }

    /// Get total size in bytes of the model
    pub fn size_bytes(&self) -> usize {
        self.num_parameters() * 4 // 4 bytes per f32
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    /// Get context window size
    pub fn context_window_size(&self) -> usize {
        self.config.context_window_size
    }
}
