//! Tensor operations with Rayon parallelization
//!
//! Parallel implementations using rayon for multi-threaded execution.

use rayon::prelude::*;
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
    pub fn from_data(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let expected_size: usize = shape.iter().product();
        if data.len() != expected_size {
            return Err(TensorError::ShapeMismatch(format!(
                "Data length {} doesn't match shape {:?} (expected {})",
                data.len(),
                shape,
                expected_size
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

/// Matrix multiplication with rayon parallelization
/// C = A @ B where A is [M, K] and B is [K, N]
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

    // Parallel over rows of C
    let result_data: Vec<f32> = (0..m)
        .into_par_iter()
        .flat_map(|i| {
            let mut row = vec![0.0; n];
            let a_row_start = i * k;

            for kk in 0..k {
                let a_val = a.data[a_row_start + kk];
                let b_row_start = kk * n;
                for j in 0..n {
                    row[j] += a_val * b.data[b_row_start + j];
                }
            }
            row
        })
        .collect();

    Tensor::from_data(result_data, vec![m, n])
}

/// Layer normalization with rayon parallelization
pub fn layer_norm(
    tensor: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    epsilon: f32,
) -> Result<Tensor, TensorError> {
    let last_dim = *tensor.shape.last().unwrap_or(&1);
    let num_vectors = tensor.data.len() / last_dim;

    // Parallel over vectors
    let result_data: Vec<f32> = (0..num_vectors)
        .into_par_iter()
        .flat_map(|i| {
            let offset = i * last_dim;
            let slice = &tensor.data[offset..offset + last_dim];

            // Compute mean
            let sum: f32 = slice.iter().sum();
            let mean = sum / last_dim as f32;

            // Compute variance
            let var_sum: f32 = slice.iter().map(|&x| (x - mean) * (x - mean)).sum();
            let variance = var_sum / last_dim as f32;
            let inv_std = 1.0 / (variance + epsilon).sqrt();

            // Normalize and apply weight/bias
            slice
                .iter()
                .enumerate()
                .map(|(j, &x)| {
                    let normalized = (x - mean) * inv_std;
                    normalized * weight.data[j] + bias.data[j]
                })
                .collect::<Vec<f32>>()
        })
        .collect();

    Tensor::from_data(result_data, tensor.shape.clone())
}

/// GELU activation with rayon parallelization
pub fn gelu(tensor: &Tensor) -> Tensor {
    let data: Vec<f32> = tensor
        .data
        .par_iter()
        .map(|&x| {
            let x_cubed = x * x * x;
            let tanh_arg = 0.7978845608 * (x + 0.044715 * x_cubed);
            0.5 * x * (1.0 + tanh_arg.tanh())
        })
        .collect();

    Tensor {
        data,
        shape: tensor.shape.clone(),
    }
}

/// Element-wise addition
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.shape != b.shape {
        return Err(TensorError::ShapeMismatch(
            "Shapes must match for addition".to_string(),
        ));
    }

    let data: Vec<f32> = a
        .data
        .par_iter()
        .zip(b.data.par_iter())
        .map(|(&x, &y)| x + y)
        .collect();

    Tensor::from_data(data, a.shape.clone())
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

    // Parallel transpose
    let data: Vec<f32> = (0..cols)
        .into_par_iter()
        .flat_map(|j| {
            (0..rows)
                .map(|i| tensor.data[i * cols + j])
                .collect::<Vec<f32>>()
        })
        .collect();

    Tensor::from_data(data, vec![cols, rows])
}

/// Softmax (sequential - typically small dimension)
pub fn softmax(tensor: &Tensor) -> Result<Tensor, TensorError> {
    let last_dim = *tensor.shape.last().unwrap_or(&1);
    let num_vectors = tensor.data.len() / last_dim;

    let result_data: Vec<f32> = (0..num_vectors)
        .into_par_iter()
        .flat_map(|i| {
            let offset = i * last_dim;
            let slice = &tensor.data[offset..offset + last_dim];

            // Find max for numerical stability
            let max_val = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

            // Compute exp and sum
            let exp_vals: Vec<f32> = slice.iter().map(|&x| (x - max_val).exp()).collect();
            let sum: f32 = exp_vals.iter().sum();

            // Normalize
            exp_vals.into_iter().map(|x| x / sum).collect::<Vec<f32>>()
        })
        .collect();

    Tensor::from_data(result_data, tensor.shape.clone())
}
