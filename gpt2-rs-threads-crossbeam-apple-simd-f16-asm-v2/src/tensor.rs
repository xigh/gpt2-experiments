//! Tensor operations with hand-optimized ARM64 assembly kernels
//!
//! - Storage: f16 (50% memory reduction)
//! - Compute: Hand-optimized assembly with native f16 NEON
//! - No nightly Rust required!

use crate::thread_pool::global_pool;
use half::f16 as HalfF16;
use std::fmt;

// FFI declarations for assembly kernels
#[cfg(target_arch = "aarch64")]
extern "C" {
    /// Hand-optimized dot product with 4x unrolling
    /// Returns f32 in s0 for better precision
    fn f16_dot_product_asm(
        a_ptr: *const HalfF16,
        b_ptr: *const HalfF16,
        n: usize,
    ) -> f32;

    /// Hand-optimized matmul: C += A * B
    /// Uses native f16 NEON with 32-column micro-kernel
    fn f16_matmul_kernel(
        c_ptr: *mut HalfF16,
        a_ptr: *const HalfF16,
        b_ptr: *const HalfF16,
        m: usize,
        k: usize,
        n: usize,
    );

    /// Hand-optimized vector add: a += b
    /// Uses native f16 NEON with 4x unrolling
    fn f16_vector_add_asm(
        a_ptr: *mut HalfF16,
        b_ptr: *const HalfF16,
        n: usize,
    );
}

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

/// A tensor storing data in f16 for memory efficiency
#[derive(Debug, Clone)]
pub struct Tensor {
    pub data: Vec<HalfF16>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn from_data(data: Vec<HalfF16>, shape: Vec<usize>) -> Result<Self, TensorError> {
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
            data: vec![HalfF16::ZERO; size],
            shape,
        }
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }

    pub fn size_bytes(&self) -> usize {
        self.data.len() * 2
    }
}

/// Matrix multiplication using hand-optimized assembly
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

    if m >= 2 && pool.num_threads() > 1 {
        matmul_parallel(&a.data, &b.data, m, k, n, pool)
    } else {
        matmul_sequential(&a.data, &b.data, m, k, n)
    }
}

/// Sequential matmul using hand-optimized assembly kernel
#[cfg(target_arch = "aarch64")]
fn matmul_sequential(a: &[HalfF16], b: &[HalfF16], m: usize, k: usize, n: usize) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    unsafe {
        f16_matmul_kernel(
            result.data.as_mut_ptr(),
            a.as_ptr(),
            b.as_ptr(),
            m,
            k,
            n,
        );
    }

    Ok(result)
}

#[cfg(not(target_arch = "aarch64"))]
fn matmul_sequential(a: &[HalfF16], b: &[HalfF16], m: usize, k: usize, n: usize) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    for i in 0..m {
        for kk in 0..k {
            let a_val = a[i * k + kk].to_f32();
            for j in 0..n {
                let idx = i * n + j;
                result.data[idx] = HalfF16::from_f32(result.data[idx].to_f32() + a_val * b[kk * n + j].to_f32());
            }
        }
    }

    Ok(result)
}

/// Parallel matmul using hand-optimized assembly kernel
#[cfg(target_arch = "aarch64")]
fn matmul_parallel(
    a: &[HalfF16],
    b: &[HalfF16],
    m: usize,
    k: usize,
    n: usize,
    pool: &crate::thread_pool::ThreadPool,
) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    let num_threads = pool.num_threads().min(m);
    let rows_per_thread = (m + num_threads - 1) / num_threads;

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
            unsafe {
                // Call assembly kernel for this thread's chunk of rows
                // A: start at row start_row, chunk_rows rows
                // B: full matrix
                // C: start at row start_row, chunk_rows rows
                f16_matmul_kernel(
                    (c_ptr as *mut HalfF16).add(start_row * n),
                    (a_ptr as *const HalfF16).add(start_row * k),
                    b_ptr as *const HalfF16,
                    chunk_rows,
                    k,
                    n,
                );
            }
        });
        jobs_sent += 1;
    }

    pool.wait(jobs_sent);

    Ok(result)
}

#[cfg(not(target_arch = "aarch64"))]
fn matmul_parallel(
    a: &[HalfF16],
    b: &[HalfF16],
    m: usize,
    k: usize,
    n: usize,
    pool: &crate::thread_pool::ThreadPool,
) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    let num_threads = pool.num_threads().min(m);
    let rows_per_thread = (m + num_threads - 1) / num_threads;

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
            let a = unsafe { std::slice::from_raw_parts(a_ptr as *const HalfF16, m * k) };
            let b = unsafe { std::slice::from_raw_parts(b_ptr as *const HalfF16, k * n) };
            let c = unsafe {
                std::slice::from_raw_parts_mut(
                    (c_ptr as *mut HalfF16).add(start_row * n),
                    chunk_rows * n,
                )
            };

            for i in 0..chunk_rows {
                let global_i = start_row + i;
                for kk in 0..k {
                    let a_val = a[global_i * k + kk].to_f32();
                    for j in 0..n {
                        let idx = i * n + j;
                        c[idx] = HalfF16::from_f32(c[idx].to_f32() + a_val * b[kk * n + j].to_f32());
                    }
                }
            }
        });
        jobs_sent += 1;
    }

    pool.wait(jobs_sent);

    Ok(result)
}

/// Layer normalization (f32 compute for numerical stability in mean/variance)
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

        // Compute mean in f32 for precision
        let sum: f32 = tensor.data[offset..offset + last_dim]
            .iter()
            .map(|x| x.to_f32())
            .sum();
        let mean = sum / last_dim as f32;

        // Compute variance in f32
        let var_sum: f32 = tensor.data[offset..offset + last_dim]
            .iter()
            .map(|x| {
                let diff = x.to_f32() - mean;
                diff * diff
            })
            .sum();
        let variance = var_sum / last_dim as f32;
        let inv_std = 1.0 / (variance + epsilon).sqrt();

        // Apply normalization
        for j in 0..last_dim {
            let x = tensor.data[offset + j].to_f32();
            let w = weight.data[j].to_f32();
            let b = bias.data[j].to_f32();
            let normalized = (x - mean) * inv_std;
            result.data[offset + j] = HalfF16::from_f32(normalized * w + b);
        }
    }

    Ok(result)
}

/// GELU activation
pub fn gelu(tensor: &Tensor) -> Tensor {
    let mut result = Tensor::zeros(tensor.shape.clone());

    for i in 0..tensor.data.len() {
        let x = tensor.data[i].to_f32();
        let x_cubed = x * x * x;
        let tanh_arg = 0.7978845608 * (x + 0.044715 * x_cubed);
        result.data[i] = HalfF16::from_f32(0.5 * x * (1.0 + tanh_arg.tanh()));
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

/// Add bias in-place (scalar, not performance critical)
/// Add bias in-place using hand-optimized assembly kernel
#[cfg(target_arch = "aarch64")]
pub fn add_bias_inplace(tensor: &mut [HalfF16], bias: &[HalfF16]) {
    debug_assert_eq!(tensor.len(), bias.len());
    unsafe {
        f16_vector_add_asm(tensor.as_mut_ptr(), bias.as_ptr(), tensor.len());
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn add_bias_inplace(tensor: &mut [HalfF16], bias: &[HalfF16]) {
    debug_assert_eq!(tensor.len(), bias.len());
    for i in 0..tensor.len() {
        tensor[i] = HalfF16::from_f32(tensor[i].to_f32() + bias[i].to_f32());
    }
}

/// Add two slices in-place: a += b
pub fn add_inplace(a: &mut [HalfF16], b: &[HalfF16]) {
    add_bias_inplace(a, b);
}

/// Dot product with hand-optimized assembly kernel
/// Uses 4x loop unrolling and native f16 NEON FMA
#[cfg(target_arch = "aarch64")]
pub fn dot_f16(a: &[HalfF16], b: &[HalfF16]) -> HalfF16 {
    debug_assert_eq!(a.len(), b.len());

    let sum = unsafe {
        f16_dot_product_asm(a.as_ptr(), b.as_ptr(), a.len())
    };

    HalfF16::from_f32(sum)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn dot_f16(a: &[HalfF16], b: &[HalfF16]) -> HalfF16 {
    debug_assert_eq!(a.len(), b.len());
    let sum: f32 = a.iter().zip(b.iter()).map(|(x, y)| x.to_f32() * y.to_f32()).sum();
    HalfF16::from_f32(sum)
}
