//! Tensor operations with crossbeam thread pool parallelization

use crate::thread_pool::global_pool;
use std::fmt;

/// Error types for tensor operations
#[derive(Debug)]
pub enum TensorError {
    ShapeMismatch(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeMismatch(msg) => write!(f, "Shape mismatch: {}", msg),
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

/// Matrix multiplication with automatic parallelization
/// Uses thread pool when M >= 2, sequential otherwise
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

    let pool = global_pool();

    // Threshold: parallel only when M >= 2
    if m >= 2 && pool.num_threads() > 1 {
        matmul_parallel(&a.data, &b.data, m, k, n, pool)
    } else {
        matmul_sequential(&a.data, &b.data, m, k, n)
    }
}

/// Sequential matmul with block tiling for cache efficiency
fn matmul_sequential(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Tensor, TensorError> {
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

/// Parallel matmul distributing rows across thread pool
fn matmul_parallel(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    pool: &crate::thread_pool::ThreadPool,
) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    let num_threads = pool.num_threads().min(m);
    let rows_per_thread = (m + num_threads - 1) / num_threads;

    // Raw pointers to bypass lifetime constraints
    let a_ptr = a.as_ptr() as usize;
    let b_ptr = b.as_ptr() as usize;
    let c_ptr = result.data.as_mut_ptr() as usize;

    let mut jobs_sent = 0;

    for thread_id in 0..num_threads {
        let start_row = thread_id * rows_per_thread;
        let end_row = ((thread_id + 1) * rows_per_thread).min(m);

        if start_row >= end_row {
            continue;
        }

        let chunk_rows = end_row - start_row;

        pool.execute(thread_id, move || {
            // Reconstruct slices from raw pointers
            let a = unsafe { std::slice::from_raw_parts(a_ptr as *const f32, m * k) };
            let b = unsafe { std::slice::from_raw_parts(b_ptr as *const f32, k * n) };
            let c = unsafe {
                std::slice::from_raw_parts_mut(
                    (c_ptr as *mut f32).add(start_row * n),
                    chunk_rows * n,
                )
            };

            const BLOCK: usize = 64;

            for i0 in (0..chunk_rows).step_by(BLOCK) {
                let i_max = (i0 + BLOCK).min(chunk_rows);
                for k0 in (0..k).step_by(BLOCK) {
                    let k_max = (k0 + BLOCK).min(k);
                    for j0 in (0..n).step_by(BLOCK) {
                        let j_max = (j0 + BLOCK).min(n);

                        for i in i0..i_max {
                            let global_i = start_row + i;
                            for kk in k0..k_max {
                                let a_val = unsafe { *a.get_unchecked(global_i * k + kk) };
                                let b_row = kk * n;
                                let out_row = i * n;
                                for j in j0..j_max {
                                    unsafe {
                                        *c.get_unchecked_mut(out_row + j) +=
                                            a_val * *b.get_unchecked(b_row + j);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
        jobs_sent += 1;
    }

    pool.wait(jobs_sent);

    Ok(result)
}

/// Layer normalization (sequential - typically operates on small dimensions)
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

        // Compute mean
        let mut sum = 0.0f32;
        for j in 0..last_dim {
            sum += unsafe { *tensor.data.get_unchecked(offset + j) };
        }
        let mean = sum / last_dim as f32;

        // Compute variance
        let mut var_sum = 0.0f32;
        for j in 0..last_dim {
            let x = unsafe { *tensor.data.get_unchecked(offset + j) };
            let diff = x - mean;
            var_sum += diff * diff;
        }
        let variance = var_sum / last_dim as f32;
        let inv_std = 1.0 / (variance + epsilon).sqrt();

        // Normalize and apply weight/bias
        for j in 0..last_dim {
            let x = unsafe { *tensor.data.get_unchecked(offset + j) };
            let normalized = (x - mean) * inv_std;
            unsafe {
                *result.data.get_unchecked_mut(offset + j) =
                    normalized * *weight.data.get_unchecked(j) + *bias.data.get_unchecked(j);
            }
        }
    }

    Ok(result)
}

/// GELU activation (sequential for simplicity, usually fast enough)
pub fn gelu(tensor: &Tensor) -> Tensor {
    let mut result = Tensor::zeros(tensor.shape.clone());

    for i in 0..tensor.data.len() {
        let x = unsafe { *tensor.data.get_unchecked(i) };
        let x_cubed = x * x * x;
        let tanh_arg = 0.7978845608 * (x + 0.044715 * x_cubed);
        unsafe {
            *result.data.get_unchecked_mut(i) = 0.5 * x * (1.0 + tanh_arg.tanh());
        }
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
            unsafe {
                *result.data.get_unchecked_mut(j * rows + i) =
                    *tensor.data.get_unchecked(i * cols + j);
            }
        }
    }

    Ok(result)
}
