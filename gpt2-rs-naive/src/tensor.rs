//! Naive Tensor Operations
//!
//! Simple, unoptimized tensor operations for baseline benchmarking.
//! No SIMD, no threading, no memory pooling.

use std::fmt;

/// Error types for tensor operations
#[derive(Debug)]
pub enum TensorError {
    ShapeMismatch(String),
    IndexOutOfBounds(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeMismatch(msg) => write!(f, "Shape mismatch: {}", msg),
            TensorError::IndexOutOfBounds(msg) => write!(f, "Index out of bounds: {}", msg),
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
    /// Create a new tensor filled with zeros
    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        Self {
            data: vec![0.0; size],
            shape,
        }
    }

    /// Create a tensor from existing data
    pub fn from_data(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let size: usize = shape.iter().product();
        if data.len() != size {
            return Err(TensorError::ShapeMismatch(format!(
                "Data length {} doesn't match shape {:?} (size {})",
                data.len(), shape, size
            )));
        }
        Ok(Self { data, shape })
    }

    /// Get number of dimensions
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Get total number of elements
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Reshape the tensor (consumes self)
    pub fn reshape(mut self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let new_size: usize = new_shape.iter().product();
        if new_size != self.size() {
            return Err(TensorError::ShapeMismatch(format!(
                "Cannot reshape from size {} to size {}",
                self.size(), new_size
            )));
        }
        self.shape = new_shape;
        Ok(self)
    }
}

/// Naive matrix multiplication: C = A @ B
/// A: [M, K], B: [K, N] -> C: [M, N]
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(TensorError::ShapeMismatch(
            "Both tensors must be 2D for matmul".to_string(),
        ));
    }

    let (m, k_a) = (a.shape[0], a.shape[1]);
    let (k_b, n) = (b.shape[0], b.shape[1]);

    if k_a != k_b {
        return Err(TensorError::ShapeMismatch(format!(
            "Inner dimensions must match: {} != {}", k_a, k_b
        )));
    }

    let k = k_a;
    let mut result = Tensor::zeros(vec![m, n]);

    // Naive O(M*N*K) matmul - no optimizations
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for kk in 0..k {
                sum += a.data[i * k + kk] * b.data[kk * n + j];
            }
            result.data[i * n + j] = sum;
        }
    }

    Ok(result)
}

/// Element-wise addition
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.shape != b.shape {
        return Err(TensorError::ShapeMismatch(
            "Tensors must have the same shape for addition".to_string(),
        ));
    }

    let mut result = Tensor::zeros(a.shape.clone());
    for i in 0..a.size() {
        result.data[i] = a.data[i] + b.data[i];
    }
    Ok(result)
}

/// Softmax along last dimension
pub fn softmax(tensor: &Tensor) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(tensor.shape.clone());
    let last_dim = *tensor.shape.last().unwrap_or(&1);
    let outer = tensor.size() / last_dim;

    for i in 0..outer {
        let offset = i * last_dim;

        // Find max for numerical stability
        let mut max_val = f32::NEG_INFINITY;
        for j in 0..last_dim {
            if tensor.data[offset + j] > max_val {
                max_val = tensor.data[offset + j];
            }
        }

        // Compute exp and sum
        let mut sum = 0.0;
        for j in 0..last_dim {
            let exp_val = (tensor.data[offset + j] - max_val).exp();
            result.data[offset + j] = exp_val;
            sum += exp_val;
        }

        // Normalize
        for j in 0..last_dim {
            result.data[offset + j] /= sum;
        }
    }

    Ok(result)
}

/// GELU activation (tanh approximation)
pub fn gelu(tensor: &Tensor) -> Tensor {
    let mut result = Tensor::zeros(tensor.shape.clone());
    for i in 0..tensor.size() {
        let x = tensor.data[i];
        let x_cubed = x * x * x;
        let tanh_arg = 0.7978845608 * (x + 0.044715 * x_cubed);
        result.data[i] = 0.5 * x * (1.0 + tanh_arg.tanh());
    }
    result
}

/// Layer normalization
pub fn layer_norm(
    tensor: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    epsilon: f32,
) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(tensor.shape.clone());
    let last_dim = *tensor.shape.last().unwrap_or(&1);
    let outer = tensor.size() / last_dim;

    for i in 0..outer {
        let offset = i * last_dim;

        // Compute mean
        let mut sum = 0.0;
        for j in 0..last_dim {
            sum += tensor.data[offset + j];
        }
        let mean = sum / last_dim as f32;

        // Compute variance
        let mut var_sum = 0.0;
        for j in 0..last_dim {
            let diff = tensor.data[offset + j] - mean;
            var_sum += diff * diff;
        }
        let variance = var_sum / last_dim as f32;
        let inv_std = 1.0 / (variance + epsilon).sqrt();

        // Normalize and apply weight/bias
        for j in 0..last_dim {
            let normalized = (tensor.data[offset + j] - mean) * inv_std;
            result.data[offset + j] = normalized * weight.data[j] + bias.data[j];
        }
    }

    Ok(result)
}

/// Transpose a 2D tensor
pub fn transpose(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if tensor.ndim() != 2 {
        return Err(TensorError::ShapeMismatch(
            "Can only transpose 2D tensors".to_string(),
        ));
    }

    let (rows, cols) = (tensor.shape[0], tensor.shape[1]);
    let mut result = Tensor::zeros(vec![cols, rows]);

    for i in 0..rows {
        for j in 0..cols {
            result.data[j * rows + i] = tensor.data[i * cols + j];
        }
    }

    Ok(result)
}
