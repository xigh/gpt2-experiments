//! Tensor operations with Tokio async/spawn_blocking
//!
//! CPU-intensive operations are offloaded to Tokio's blocking thread pool.

use std::fmt;
use std::sync::Arc;

/// Error types for tensor operations
#[derive(Debug, Clone)]
pub enum TensorError {
    ShapeMismatch(String),
    JoinError(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeMismatch(msg) => write!(f, "Shape mismatch: {}", msg),
            TensorError::JoinError(msg) => write!(f, "Join error: {}", msg),
        }
    }
}

impl std::error::Error for TensorError {}

/// A simple tensor structure
#[derive(Debug, Clone)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn from_data(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let expected_size: usize = shape.iter().product();
        if data.len() != expected_size {
            return Err(TensorError::ShapeMismatch(format!(
                "Data length {} doesn't match shape {:?}",
                data.len(),
                shape
            )));
        }
        Ok(Self { data, shape })
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size = shape.iter().product();
        Self {
            data: vec![0.0; size],
            shape,
        }
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }
}

/// Async matrix multiplication using spawn_blocking
pub async fn matmul_async(a: Arc<Tensor>, b: Arc<Tensor>) -> Result<Tensor, TensorError> {
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(TensorError::ShapeMismatch(
            "Both tensors must be 2D for matmul".to_string(),
        ));
    }

    let m = a.shape[0];
    let k = a.shape[1];
    let k2 = b.shape[0];
    let n = b.shape[1];

    if k != k2 {
        return Err(TensorError::ShapeMismatch(format!(
            "Inner dimensions must match: {} != {}",
            k, k2
        )));
    }

    // Offload to blocking thread pool
    let result = tokio::task::spawn_blocking(move || {
        matmul_impl(&a.data, &b.data, m, k, n)
    })
    .await
    .map_err(|e| TensorError::JoinError(e.to_string()))?;

    result
}

/// Synchronous matmul (for use within spawn_blocking or when async not needed)
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(TensorError::ShapeMismatch(
            "Both tensors must be 2D for matmul".to_string(),
        ));
    }

    let m = a.shape[0];
    let k = a.shape[1];
    let k2 = b.shape[0];
    let n = b.shape[1];

    if k != k2 {
        return Err(TensorError::ShapeMismatch(format!(
            "Inner dimensions must match: {} != {}",
            k, k2
        )));
    }

    matmul_impl(&a.data, &b.data, m, k, n)
}

fn matmul_impl(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    const BLOCK: usize = 64;

    for i0 in (0..m).step_by(BLOCK) {
        let i_max = (i0 + BLOCK).min(m);
        for k0 in (0..k).step_by(BLOCK) {
            let k_max = (k0 + BLOCK).min(k);
            for j0 in (0..n).step_by(BLOCK) {
                let j_max = (j0 + BLOCK).min(n);

                for i in i0..i_max {
                    for kk in k0..k_max {
                        let a_val = unsafe { *a.get_unchecked(i * k + kk) };
                        let b_row = kk * n;
                        let out_row = i * n;
                        for j in j0..j_max {
                            unsafe {
                                *result.data.get_unchecked_mut(out_row + j) +=
                                    a_val * *b.get_unchecked(b_row + j);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(result)
}

/// Layer normalization
pub fn layer_norm(
    tensor: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    epsilon: f32,
) -> Result<Tensor, TensorError> {
    let last_dim = *tensor.shape.last().unwrap_or(&1);
    let num_vectors = tensor.data.len() / last_dim;

    let mut result = Tensor::zeros(tensor.shape.clone());

    for i in 0..num_vectors {
        let offset = i * last_dim;

        let mut sum = 0.0f32;
        for j in 0..last_dim {
            sum += tensor.data[offset + j];
        }
        let mean = sum / last_dim as f32;

        let mut var_sum = 0.0f32;
        for j in 0..last_dim {
            let diff = tensor.data[offset + j] - mean;
            var_sum += diff * diff;
        }
        let variance = var_sum / last_dim as f32;
        let inv_std = 1.0 / (variance + epsilon).sqrt();

        for j in 0..last_dim {
            let normalized = (tensor.data[offset + j] - mean) * inv_std;
            result.data[offset + j] = normalized * weight.data[j] + bias.data[j];
        }
    }

    Ok(result)
}

/// GELU activation
pub fn gelu(tensor: &Tensor) -> Tensor {
    let mut result = Tensor::zeros(tensor.shape.clone());

    for i in 0..tensor.data.len() {
        let x = tensor.data[i];
        let x_cubed = x * x * x;
        let tanh_arg = 0.7978845608 * (x + 0.044715 * x_cubed);
        result.data[i] = 0.5 * x * (1.0 + tanh_arg.tanh());
    }

    result
}

/// Transpose a 2D tensor
pub fn transpose(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if tensor.shape.len() != 2 {
        return Err(TensorError::ShapeMismatch(
            "Can only transpose 2D tensors".to_string(),
        ));
    }

    let rows = tensor.shape[0];
    let cols = tensor.shape[1];
    let mut result = Tensor::zeros(vec![cols, rows]);

    for i in 0..rows {
        for j in 0..cols {
            result.data[j * rows + i] = tensor.data[i * cols + j];
        }
    }

    Ok(result)
}
