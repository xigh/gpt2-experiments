use crate::config::GPT2Config;
use crate::kv_cache::KVCache;
use crate::tensor::{matmul, transpose_with_perm, Tensor, TensorError};
use tracing::trace;

/// Causal Multi-Head Self Attention for GPT-2
pub struct MultiHeadAttention {
    /// QKV projection weight [embed_dim, 3*embed_dim]
    pub qkv_weight: Tensor,
    /// QKV projection bias [3*embed_dim]
    pub qkv_bias: Tensor,
    /// Output projection weight [embed_dim, embed_dim]
    pub out_weight: Tensor,
    /// Output projection bias [embed_dim]
    pub out_bias: Tensor,
    /// Number of heads
    pub num_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Embedding dimension
    pub embed_dim: usize,
}

impl MultiHeadAttention {
    /// Create new attention layer
    pub fn new(
        qkv_weight: Tensor,
        qkv_bias: Tensor,
        out_weight: Tensor,
        out_bias: Tensor,
        config: &GPT2Config,
    ) -> Result<Self, TensorError> {
        let embed_dim = config.embedding_dimension;
        let num_heads = config.num_heads;
        let head_dim = config.head_dimension();

        // Validate shapes
        if qkv_weight.shape != vec![embed_dim, 3 * embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "qkv_weight shape must be [{}, {}], got {:?}",
                embed_dim,
                3 * embed_dim,
                qkv_weight.shape
            )));
        }

        if qkv_bias.shape != vec![3 * embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "qkv_bias shape must be [{}], got {:?}",
                3 * embed_dim,
                qkv_bias.shape
            )));
        }

        if out_weight.shape != vec![embed_dim, embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "out_weight shape must be [{}, {}], got {:?}",
                embed_dim, embed_dim, out_weight.shape
            )));
        }

        if out_bias.shape != vec![embed_dim] {
            return Err(TensorError::ShapeMismatch(format!(
                "out_bias shape must be [{}], got {:?}",
                embed_dim, out_bias.shape
            )));
        }

        Ok(Self {
            qkv_weight,
            qkv_bias,
            out_weight,
            out_bias,
            num_heads,
            head_dim,
            embed_dim,
        })
    }

    /// Forward pass
    ///
    /// Args:
    ///   x: Input tensor [seq_len, embed_dim] or [batch_size, seq_len, embed_dim]
    ///
    /// Returns:
    ///   Output tensor with same shape as input
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let original_shape = x.shape.clone();

        // Handle both 2D and 3D inputs
        let (_batch_size, seq_len) = match x.ndim() {
            2 => (1, x.shape[0]), // Treat as batch_size=1
            3 => (x.shape[0], x.shape[1]),
            _ => {
                return Err(TensorError::ShapeMismatch(
                    "Attention input must be 2D or 3D".to_string(),
                ));
            }
        };

        // Reshape to 3D if needed: [batch_size, seq_len, embed_dim]
        let x_3d = if x.ndim() == 2 {
            x.reshape(vec![1, seq_len, self.embed_dim])?
        } else {
            x.clone()
        };

        // Step 1: Project to Q, K, V
        // [batch_size, seq_len, embed_dim] -> [batch_size, seq_len, 3*embed_dim]
        let qkv = self.project_qkv(&x_3d)?;

        // Step 2: Compute attention scores directly from packed QKV
        // [batch_size, num_heads, seq_len, seq_len]
        let attn_scores = self.compute_attention_scores_from_qkv(&qkv)?;

        // Step 3: Apply causal mask and softmax
        let attn_weights = self.apply_causal_mask_and_softmax(attn_scores)?;

        // Step 4: Apply attention to values (V from packed QKV)
        // [batch_size, num_heads, seq_len, head_dim] -> [batch_size, seq_len, num_heads, head_dim]
        let attn_output = self.apply_attention_from_qkv(&attn_weights, &qkv)?;

        // Step 5: Merge heads and project output
        // [batch_size, seq_len, embed_dim]
        let output = self.merge_and_project(attn_output)?;

        // Reshape back to original shape
        if original_shape.len() == 2 {
            output.reshape_owned(vec![seq_len, self.embed_dim])
        } else {
            Ok(output)
        }
    }

    /// Project input to Q, K, V
    fn project_qkv(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        // x: [batch_size, seq_len, embed_dim]
        // qkv_weight: [embed_dim, 3*embed_dim]
        // qkv_bias: [3*embed_dim]

        let batch_size = x.shape[0];
        let seq_len = x.shape[1];

        // Reshape for matrix multiplication
        let x_2d = x.reshape(vec![batch_size * seq_len, self.embed_dim])?;

        // Matrix multiply: [batch_size*seq_len, embed_dim] * [embed_dim, 3*embed_dim]
        // -> [batch_size*seq_len, 3*embed_dim]
        let qkv_2d = matmul(&x_2d, &self.qkv_weight)?;

        // Add bias and reshape back
        let mut qkv_data = qkv_2d.into_data();
        for i in 0..qkv_data.len() {
            qkv_data[i] += self.qkv_bias.data[i % (3 * self.embed_dim)];
        }

        let qkv = Tensor::from_data(qkv_data, vec![batch_size * seq_len, 3 * self.embed_dim])?;
        qkv.reshape_owned(vec![batch_size, seq_len, 3 * self.embed_dim])
    }

    /// Compute attention scores directly from packed QKV
    fn compute_attention_scores_from_qkv(&self, qkv: &Tensor) -> Result<Tensor, TensorError> {
        // qkv: [batch_size, seq_len, 3*embed_dim]
        // -> scores: [batch_size, num_heads, seq_len, seq_len]
        let batch_size = qkv.shape[0];
        let seq_len = qkv.shape[1];
        let embed_dim = self.embed_dim;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;

        trace!(
            "attn_scores batch={} heads={} seq_len={} head_dim={}",
            batch_size,
            num_heads,
            seq_len,
            head_dim
        );

        let mut scores = Tensor::zeros(vec![batch_size, num_heads, seq_len, seq_len]);
        let scale = 1.0 / (head_dim as f32).sqrt();

        if batch_size == 1 {
            for h in 0..num_heads {
                let head_base = h * head_dim;
                for i in 0..seq_len {
                    let q_base = (i * 3 * embed_dim) + head_base;
                    let row_base = (h * seq_len + i) * seq_len;
                    for j in 0..seq_len {
                        let k_base = (j * 3 * embed_dim) + embed_dim + head_base;
                        let mut sum = 0.0;
                        for d in 0..head_dim {
                            let qv = unsafe { *qkv.data.get_unchecked(q_base + d) };
                            let kv = unsafe { *qkv.data.get_unchecked(k_base + d) };
                            sum += qv * kv;
                        }
                        unsafe {
                            *scores.data.get_unchecked_mut(row_base + j) = sum * scale;
                        }
                    }
                }
            }
        } else {
            for b in 0..batch_size {
                for h in 0..num_heads {
                    let head_base = h * head_dim;
                    for i in 0..seq_len {
                        let q_base = ((b * seq_len + i) * 3 * embed_dim) + head_base;
                        let row_base = ((b * num_heads + h) * seq_len + i) * seq_len;
                        for j in 0..seq_len {
                            let k_base =
                                ((b * seq_len + j) * 3 * embed_dim) + embed_dim + head_base;
                            let mut sum = 0.0;
                            for d in 0..head_dim {
                                let qv = unsafe { *qkv.data.get_unchecked(q_base + d) };
                                let kv = unsafe { *qkv.data.get_unchecked(k_base + d) };
                                sum += qv * kv;
                            }
                            unsafe {
                                *scores.data.get_unchecked_mut(row_base + j) = sum * scale;
                            }
                        }
                    }
                }
            }
        }

        Ok(scores)
    }

    /// Apply causal mask and softmax
    fn apply_causal_mask_and_softmax(&self, scores: Tensor) -> Result<Tensor, TensorError> {
        // scores: [batch_size, num_heads, seq_len, seq_len]
        let batch_size = scores.shape[0];
        let num_heads = scores.shape[1];
        let seq_len = scores.shape[2];

        trace!(
            "causal_mask batch={} heads={} seq_len={}",
            batch_size,
            num_heads,
            seq_len
        );

        let mut scores = scores;

        // Causal softmax: only j <= i participate, j > i set to 0.
        for b in 0..batch_size {
            for h in 0..num_heads {
                let bh_base = (b * num_heads + h) * seq_len;
                for i in 0..seq_len {
                    let row_base = (bh_base + i) * seq_len;
                    let mut max_val = f32::NEG_INFINITY;
                    for j in 0..=i {
                        let v = unsafe { *scores.data.get_unchecked(row_base + j) };
                        if v > max_val {
                            max_val = v;
                        }
                    }

                    let mut sum = 0.0;
                    for j in 0..=i {
                        let exp_val =
                            (unsafe { *scores.data.get_unchecked(row_base + j) } - max_val).exp();
                        unsafe {
                            *scores.data.get_unchecked_mut(row_base + j) = exp_val;
                        }
                        sum += exp_val;
                    }

                    let inv_sum = 1.0 / sum;
                    for j in 0..=i {
                        let idx = row_base + j;
                        unsafe {
                            *scores.data.get_unchecked_mut(idx) *= inv_sum;
                        }
                    }
                    for j in (i + 1)..seq_len {
                        unsafe {
                            *scores.data.get_unchecked_mut(row_base + j) = 0.0;
                        }
                    }
                }
            }
        }

        Ok(scores)
    }

    /// Apply attention weights to values from packed QKV
    fn apply_attention_from_qkv(
        &self,
        attn_weights: &Tensor,
        qkv: &Tensor,
    ) -> Result<Tensor, TensorError> {
        // attn_weights: [batch_size, num_heads, seq_len, seq_len]
        // qkv: [batch_size, seq_len, 3*embed_dim]
        // -> [batch_size, num_heads, seq_len, head_dim]

        let batch_size = attn_weights.shape[0];
        let num_heads = attn_weights.shape[1];
        let seq_len = attn_weights.shape[2];
        let head_dim = self.head_dim;
        let embed_dim = self.embed_dim;

        trace!(
            "apply_attention batch={} heads={} seq_len={} head_dim={}",
            batch_size,
            num_heads,
            seq_len,
            head_dim
        );

        let mut output = Tensor::zeros(vec![batch_size, num_heads, seq_len, head_dim]);

        if batch_size == 1 {
            for h in 0..num_heads {
                let head_base = h * head_dim;
                for i in 0..seq_len {
                    let row_base = (h * seq_len + i) * seq_len;
                    for d in 0..head_dim {
                        let mut sum = 0.0;
                        for j in 0..seq_len {
                            let w_idx = row_base + j;
                            let v_base = (j * 3 * embed_dim) + 2 * embed_dim + head_base;
                            sum += unsafe { *attn_weights.data.get_unchecked(w_idx) }
                                * unsafe { *qkv.data.get_unchecked(v_base + d) };
                        }
                        let out_idx = (h * seq_len + i) * head_dim + d;
                        unsafe {
                            *output.data.get_unchecked_mut(out_idx) = sum;
                        }
                    }
                }
            }
        } else {
            for b in 0..batch_size {
                for h in 0..num_heads {
                    let head_base = h * head_dim;
                    for i in 0..seq_len {
                        let row_base = ((b * num_heads + h) * seq_len + i) * seq_len;
                        for d in 0..head_dim {
                            let mut sum = 0.0;
                            for j in 0..seq_len {
                                let w_idx = row_base + j;
                                let v_base =
                                    ((b * seq_len + j) * 3 * embed_dim) + 2 * embed_dim + head_base;
                                sum += unsafe { *attn_weights.data.get_unchecked(w_idx) }
                                    * unsafe { *qkv.data.get_unchecked(v_base + d) };
                            }
                            let out_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d;
                            unsafe {
                                *output.data.get_unchecked_mut(out_idx) = sum;
                            }
                        }
                    }
                }
            }
        }

        Ok(output)
    }

    /// Merge heads and apply output projection
    fn merge_and_project(&self, attn_output: Tensor) -> Result<Tensor, TensorError> {
        // attn_output: [batch_size, num_heads, seq_len, head_dim]
        let batch_size = attn_output.shape[0];
        let seq_len = attn_output.shape[2];

        trace!(
            "merge_heads batch={} seq_len={} embed_dim={}",
            batch_size,
            seq_len,
            self.embed_dim
        );

        // Transpose to merge heads: [batch_size, num_heads, seq_len, head_dim] -> [batch_size, seq_len, num_heads, head_dim]
        let transposed = transpose_with_perm(&attn_output, &[0, 2, 1, 3])?;

        // Reshape to flatten heads: [batch_size, seq_len, embed_dim]
        let merged = transposed.reshape_owned(vec![batch_size, seq_len, self.embed_dim])?;

        // Reshape for matrix multiplication
        let merged_2d = merged.reshape_owned(vec![batch_size * seq_len, self.embed_dim])?;

        // Apply output projection: [batch_size*seq_len, embed_dim] * [embed_dim, embed_dim]
        let projected = matmul(&merged_2d, &self.out_weight)?;

        // Add bias
        let mut output_data = projected.into_data();
        for i in 0..output_data.len() {
            output_data[i] += self.out_bias.data[i % self.embed_dim];
        }

        let output = Tensor::from_data(output_data, vec![batch_size * seq_len, self.embed_dim])?;
        output.reshape_owned(vec![batch_size, seq_len, self.embed_dim])
    }

    /// Forward pass with KV-cache support
    ///
    /// Args:
    ///   x: Input tensor [seq_len, embed_dim] (only new tokens if cache is populated)
    ///   cache: KV-cache to read from and update
    ///   layer_idx: Index of this layer in the transformer stack
    ///
    /// Returns:
    ///   Output tensor [seq_len, embed_dim] (same as input seq_len)
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: &mut KVCache,
        layer_idx: usize,
    ) -> Result<Tensor, TensorError> {
        let original_shape = x.shape.clone();

        // Handle both 2D and 3D inputs (we work with batch_size=1 for generation)
        let (_batch_size, seq_len) = match x.ndim() {
            2 => (1, x.shape[0]),
            3 => (x.shape[0], x.shape[1]),
            _ => {
                return Err(TensorError::ShapeMismatch(
                    "Attention input must be 2D or 3D".to_string(),
                ));
            }
        };

        // Reshape to 3D if needed: [batch_size, seq_len, embed_dim]
        let x_3d = if x.ndim() == 2 {
            x.reshape(vec![1, seq_len, self.embed_dim])?
        } else {
            x.clone()
        };

        // Step 1: Project to Q, K, V for new tokens only
        let qkv = self.project_qkv(&x_3d)?;

        // Step 2: Extract K, V from packed QKV and update cache
        let (new_k, new_v) = self.extract_kv(&qkv)?;
        cache.append(layer_idx, &new_k, &new_v);

        // Step 3: Get full K, V from cache (includes new tokens)
        let full_k = cache.get_keys(layer_idx);
        let full_v = cache.get_values(layer_idx);
        let cached_len = full_k.shape[0];

        // Step 4: Extract Q from packed QKV (only for new tokens)
        let q = self.extract_q(&qkv)?;

        // Step 5: Compute attention scores: Q (new) @ K^T (all cached)
        // Q: [seq_len, num_heads, head_dim]
        // K: [cached_len, num_heads, head_dim]
        // scores: [num_heads, seq_len, cached_len]
        let attn_scores = self.compute_attention_scores_cached(&q, full_k, seq_len, cached_len)?;

        // Step 6: Apply causal mask and softmax
        // For cached attention, we need to account for the position offset
        let position_offset = cached_len - seq_len;
        let attn_weights = self.apply_causal_mask_and_softmax_cached(attn_scores, position_offset)?;

        // Step 7: Apply attention to values
        // attn_weights: [num_heads, seq_len, cached_len]
        // V: [cached_len, num_heads, head_dim]
        // output: [seq_len, num_heads, head_dim]
        let attn_output = self.apply_attention_cached(&attn_weights, full_v, seq_len, cached_len)?;

        // Step 8: Merge heads and project output
        let output = self.merge_and_project_cached(attn_output, seq_len)?;

        // Reshape back to original shape
        if original_shape.len() == 2 {
            output.reshape_owned(vec![seq_len, self.embed_dim])
        } else {
            Ok(output)
        }
    }

    /// Extract K, V from packed QKV tensor
    /// qkv: [batch_size, seq_len, 3*embed_dim]
    /// Returns: (K, V) each [seq_len, embed_dim]
    fn extract_kv(&self, qkv: &Tensor) -> Result<(Tensor, Tensor), TensorError> {
        let batch_size = qkv.shape[0];
        let seq_len = qkv.shape[1];
        debug_assert_eq!(batch_size, 1, "Cache only supports batch_size=1");

        let mut k_data = vec![0.0f32; seq_len * self.embed_dim];
        let mut v_data = vec![0.0f32; seq_len * self.embed_dim];

        for s in 0..seq_len {
            let qkv_base = s * 3 * self.embed_dim;
            let k_base = qkv_base + self.embed_dim;
            let v_base = qkv_base + 2 * self.embed_dim;
            let out_base = s * self.embed_dim;

            for d in 0..self.embed_dim {
                k_data[out_base + d] = qkv.data[k_base + d];
                v_data[out_base + d] = qkv.data[v_base + d];
            }
        }

        let k = Tensor::from_data(k_data, vec![seq_len, self.embed_dim])?;
        let v = Tensor::from_data(v_data, vec![seq_len, self.embed_dim])?;
        Ok((k, v))
    }

    /// Extract Q from packed QKV tensor
    /// qkv: [batch_size, seq_len, 3*embed_dim]
    /// Returns: Q [seq_len, embed_dim]
    fn extract_q(&self, qkv: &Tensor) -> Result<Tensor, TensorError> {
        let batch_size = qkv.shape[0];
        let seq_len = qkv.shape[1];
        debug_assert_eq!(batch_size, 1, "Cache only supports batch_size=1");

        let mut q_data = vec![0.0f32; seq_len * self.embed_dim];

        for s in 0..seq_len {
            let qkv_base = s * 3 * self.embed_dim;
            let out_base = s * self.embed_dim;

            for d in 0..self.embed_dim {
                q_data[out_base + d] = qkv.data[qkv_base + d];
            }
        }

        Tensor::from_data(q_data, vec![seq_len, self.embed_dim])
    }

    /// Compute attention scores with cached K
    /// Q: [query_len, embed_dim]
    /// K: [cached_len, embed_dim]
    /// Returns: scores [num_heads, query_len, cached_len]
    fn compute_attention_scores_cached(
        &self,
        q: &Tensor,
        k: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        trace!(
            "attn_scores_cached heads={} query_len={} cached_len={} head_dim={}",
            num_heads,
            query_len,
            cached_len,
            head_dim
        );

        let mut scores = Tensor::zeros(vec![num_heads, query_len, cached_len]);

        for h in 0..num_heads {
            let head_base = h * head_dim;
            for i in 0..query_len {
                let q_base = i * self.embed_dim + head_base;
                let row_base = (h * query_len + i) * cached_len;
                for j in 0..cached_len {
                    let k_base = j * self.embed_dim + head_base;
                    let mut sum = 0.0;
                    for d in 0..head_dim {
                        let qv = unsafe { *q.data.get_unchecked(q_base + d) };
                        let kv = unsafe { *k.data.get_unchecked(k_base + d) };
                        sum += qv * kv;
                    }
                    unsafe {
                        *scores.data.get_unchecked_mut(row_base + j) = sum * scale;
                    }
                }
            }
        }

        Ok(scores)
    }

    /// Apply causal mask and softmax for cached attention
    /// scores: [num_heads, query_len, cached_len]
    /// position_offset: the position of the first query token in the full sequence
    fn apply_causal_mask_and_softmax_cached(
        &self,
        scores: Tensor,
        position_offset: usize,
    ) -> Result<Tensor, TensorError> {
        let num_heads = scores.shape[0];
        let query_len = scores.shape[1];
        let cached_len = scores.shape[2];

        trace!(
            "causal_mask_cached heads={} query_len={} cached_len={} offset={}",
            num_heads,
            query_len,
            cached_len,
            position_offset
        );

        let mut scores = scores;

        for h in 0..num_heads {
            for i in 0..query_len {
                // Absolute position of this query in the full sequence
                let abs_pos = position_offset + i;
                let row_base = (h * query_len + i) * cached_len;

                // Can attend to positions 0..=abs_pos
                let valid_len = (abs_pos + 1).min(cached_len);

                // Find max for numerical stability
                let mut max_val = f32::NEG_INFINITY;
                for j in 0..valid_len {
                    let v = unsafe { *scores.data.get_unchecked(row_base + j) };
                    if v > max_val {
                        max_val = v;
                    }
                }

                // Compute exp and sum
                let mut sum = 0.0;
                for j in 0..valid_len {
                    let exp_val =
                        (unsafe { *scores.data.get_unchecked(row_base + j) } - max_val).exp();
                    unsafe {
                        *scores.data.get_unchecked_mut(row_base + j) = exp_val;
                    }
                    sum += exp_val;
                }

                // Normalize
                let inv_sum = 1.0 / sum;
                for j in 0..valid_len {
                    unsafe {
                        *scores.data.get_unchecked_mut(row_base + j) *= inv_sum;
                    }
                }

                // Zero out future positions (shouldn't happen with proper masking, but safety)
                for j in valid_len..cached_len {
                    unsafe {
                        *scores.data.get_unchecked_mut(row_base + j) = 0.0;
                    }
                }
            }
        }

        Ok(scores)
    }

    /// Apply attention weights to cached values
    /// attn_weights: [num_heads, query_len, cached_len]
    /// v: [cached_len, embed_dim]
    /// Returns: [query_len, num_heads, head_dim]
    fn apply_attention_cached(
        &self,
        attn_weights: &Tensor,
        v: &Tensor,
        query_len: usize,
        cached_len: usize,
    ) -> Result<Tensor, TensorError> {
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;

        trace!(
            "apply_attention_cached heads={} query_len={} cached_len={} head_dim={}",
            num_heads,
            query_len,
            cached_len,
            head_dim
        );

        // Output shape: [num_heads, query_len, head_dim] to match expected format
        let mut output = Tensor::zeros(vec![1, num_heads, query_len, head_dim]);

        for h in 0..num_heads {
            let head_base = h * head_dim;
            for i in 0..query_len {
                let w_row_base = (h * query_len + i) * cached_len;
                for d in 0..head_dim {
                    let mut sum = 0.0;
                    for j in 0..cached_len {
                        let w_idx = w_row_base + j;
                        let v_base = j * self.embed_dim + head_base;
                        sum += unsafe { *attn_weights.data.get_unchecked(w_idx) }
                            * unsafe { *v.data.get_unchecked(v_base + d) };
                    }
                    let out_idx = (h * query_len + i) * head_dim + d;
                    unsafe {
                        *output.data.get_unchecked_mut(out_idx) = sum;
                    }
                }
            }
        }

        Ok(output)
    }

    /// Merge heads and project output for cached attention
    /// attn_output: [1, num_heads, query_len, head_dim]
    /// Returns: [1, query_len, embed_dim]
    fn merge_and_project_cached(
        &self,
        attn_output: Tensor,
        query_len: usize,
    ) -> Result<Tensor, TensorError> {
        trace!(
            "merge_heads_cached query_len={} embed_dim={}",
            query_len,
            self.embed_dim
        );

        // Transpose to merge heads: [1, num_heads, query_len, head_dim] -> [1, query_len, num_heads, head_dim]
        let transposed = transpose_with_perm(&attn_output, &[0, 2, 1, 3])?;

        // Reshape to flatten heads: [1, query_len, embed_dim]
        let merged = transposed.reshape_owned(vec![1, query_len, self.embed_dim])?;

        // Reshape for matrix multiplication
        let merged_2d = merged.reshape_owned(vec![query_len, self.embed_dim])?;

        // Apply output projection: [query_len, embed_dim] * [embed_dim, embed_dim]
        let projected = matmul(&merged_2d, &self.out_weight)?;

        // Add bias
        let mut output_data = projected.into_data();
        for i in 0..output_data.len() {
            output_data[i] += self.out_bias.data[i % self.embed_dim];
        }

        let output = Tensor::from_data(output_data, vec![query_len, self.embed_dim])?;
        output.reshape_owned(vec![1, query_len, self.embed_dim])
    }
}
