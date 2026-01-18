//! Tensor operations with hybrid approach:
//! - Assembly kernels for vector operations (add, dot)
//! - Rust NEON intrinsics for matmul (more complex, validated)
//!
//! Storage: f16 (50% memory reduction)
//! Compute: f16 NEON SIMD (8 elements/op)

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

use crate::thread_pool::global_pool;
use half::f16;
use std::fmt;

// FFI declarations for assembly kernels (simple operations)
#[cfg(target_arch = "aarch64")]
extern "C" {
    /// Dot product of two vectors - result written to out_ptr
    fn f16_dot_product(
        out_ptr: *mut f16,    // result written here
        a_ptr: *const f16,
        b_ptr: *const f16,
        n: usize,
    );

    /// Vector addition: a += b
    fn f16_vector_add_inplace(
        a_ptr: *mut f16,
        b_ptr: *const f16,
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
    pub data: Vec<f16>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn from_data(data: Vec<f16>, shape: Vec<usize>) -> Result<Self, TensorError> {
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
            data: vec![f16::ZERO; size],
            shape,
        }
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }
}

/// Matrix multiplication with Rust NEON intrinsics (validated, stable)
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

/// Sequential matmul with f32 NEON SIMD (stable, validated)
#[cfg(target_arch = "aarch64")]
fn matmul_sequential(a: &[f16], b: &[f16], m: usize, k: usize, n: usize) -> Result<Tensor, TensorError> {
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
                        let a_val = a[i * k + kk].to_f32();
                        let a_vec = unsafe { vdupq_n_f32(a_val) };
                        let b_row = kk * n;
                        let out_row = i * n;

                        // f32 SIMD: process 4 columns at a time
                        let mut j = j0;
                        while j + 4 <= j_max {
                            unsafe {
                                // Load B values and convert to f32
                                let b0 = b[b_row + j].to_f32();
                                let b1 = b[b_row + j + 1].to_f32();
                                let b2 = b[b_row + j + 2].to_f32();
                                let b3 = b[b_row + j + 3].to_f32();
                                let b_vec = vld1q_f32([b0, b1, b2, b3].as_ptr());

                                // Load C values and convert to f32
                                let c0 = result.data[out_row + j].to_f32();
                                let c1 = result.data[out_row + j + 1].to_f32();
                                let c2 = result.data[out_row + j + 2].to_f32();
                                let c3 = result.data[out_row + j + 3].to_f32();
                                let c_vec = vld1q_f32([c0, c1, c2, c3].as_ptr());

                                // FMA: c += a * b
                                let result_vec = vfmaq_f32(c_vec, a_vec, b_vec);

                                // Store back to f16
                                let mut out = [0.0f32; 4];
                                vst1q_f32(out.as_mut_ptr(), result_vec);
                                result.data[out_row + j] = f16::from_f32(out[0]);
                                result.data[out_row + j + 1] = f16::from_f32(out[1]);
                                result.data[out_row + j + 2] = f16::from_f32(out[2]);
                                result.data[out_row + j + 3] = f16::from_f32(out[3]);
                            }
                            j += 4;
                        }

                        // Scalar remainder
                        while j < j_max {
                            let b_val = b[b_row + j].to_f32();
                            let c_val = result.data[out_row + j].to_f32();
                            result.data[out_row + j] = f16::from_f32(c_val + a_val * b_val);
                            j += 1;
                        }
                    }
                }
            }
        }
    }

    Ok(result)
}

#[cfg(not(target_arch = "aarch64"))]
fn matmul_sequential(a: &[f16], b: &[f16], m: usize, k: usize, n: usize) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    for i in 0..m {
        for kk in 0..k {
            let a_val = a[i * k + kk].to_f32();
            for j in 0..n {
                let idx = i * n + j;
                result.data[idx] = f16::from_f32(result.data[idx].to_f32() + a_val * b[kk * n + j].to_f32());
            }
        }
    }

    Ok(result)
}

/// Parallel matmul with f32 NEON SIMD
#[cfg(target_arch = "aarch64")]
fn matmul_parallel(
    a: &[f16],
    b: &[f16],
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
            let a = unsafe { std::slice::from_raw_parts(a_ptr as *const f16, m * k) };
            let b = unsafe { std::slice::from_raw_parts(b_ptr as *const f16, k * n) };
            let c = unsafe {
                std::slice::from_raw_parts_mut(
                    (c_ptr as *mut f16).add(start_row * n),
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
                                let a_val = a[global_i * k + kk].to_f32();
                                let a_vec = unsafe { vdupq_n_f32(a_val) };
                                let b_row = kk * n;
                                let out_row = i * n;

                                let mut j = j0;
                                while j + 4 <= j_max {
                                    unsafe {
                                        let b0 = b[b_row + j].to_f32();
                                        let b1 = b[b_row + j + 1].to_f32();
                                        let b2 = b[b_row + j + 2].to_f32();
                                        let b3 = b[b_row + j + 3].to_f32();
                                        let b_vec = vld1q_f32([b0, b1, b2, b3].as_ptr());

                                        let c0 = c[out_row + j].to_f32();
                                        let c1 = c[out_row + j + 1].to_f32();
                                        let c2 = c[out_row + j + 2].to_f32();
                                        let c3 = c[out_row + j + 3].to_f32();
                                        let c_vec = vld1q_f32([c0, c1, c2, c3].as_ptr());

                                        let result_vec = vfmaq_f32(c_vec, a_vec, b_vec);

                                        let mut out = [0.0f32; 4];
                                        vst1q_f32(out.as_mut_ptr(), result_vec);
                                        c[out_row + j] = f16::from_f32(out[0]);
                                        c[out_row + j + 1] = f16::from_f32(out[1]);
                                        c[out_row + j + 2] = f16::from_f32(out[2]);
                                        c[out_row + j + 3] = f16::from_f32(out[3]);
                                    }
                                    j += 4;
                                }

                                while j < j_max {
                                    let b_val = b[b_row + j].to_f32();
                                    let c_val = c[out_row + j].to_f32();
                                    c[out_row + j] = f16::from_f32(c_val + a_val * b_val);
                                    j += 1;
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

#[cfg(not(target_arch = "aarch64"))]
fn matmul_parallel(
    a: &[f16],
    b: &[f16],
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
            let a = unsafe { std::slice::from_raw_parts(a_ptr as *const f16, m * k) };
            let b = unsafe { std::slice::from_raw_parts(b_ptr as *const f16, k * n) };
            let c = unsafe {
                std::slice::from_raw_parts_mut(
                    (c_ptr as *mut f16).add(start_row * n),
                    chunk_rows * n,
                )
            };

            for i in 0..chunk_rows {
                let global_i = start_row + i;
                for kk in 0..k {
                    let a_val = a[global_i * k + kk].to_f32();
                    for j in 0..n {
                        let idx = i * n + j;
                        c[idx] = f16::from_f32(c[idx].to_f32() + a_val * b[kk * n + j].to_f32());
                    }
                }
            }
        });
        jobs_sent += 1;
    }

    pool.wait(jobs_sent);

    Ok(result)
}

/// Layer normalization (f32 compute for numerical stability)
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

        let sum: f32 = tensor.data[offset..offset + last_dim]
            .iter()
            .map(|x| x.to_f32())
            .sum();
        let mean = sum / last_dim as f32;

        let var_sum: f32 = tensor.data[offset..offset + last_dim]
            .iter()
            .map(|x| {
                let diff = x.to_f32() - mean;
                diff * diff
            })
            .sum();
        let variance = var_sum / last_dim as f32;
        let inv_std = 1.0 / (variance + epsilon).sqrt();

        for j in 0..last_dim {
            let x = tensor.data[offset + j].to_f32();
            let w = weight.data[j].to_f32();
            let b = bias.data[j].to_f32();
            let normalized = (x - mean) * inv_std;
            result.data[offset + j] = f16::from_f32(normalized * w + b);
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
        result.data[i] = f16::from_f32(0.5 * x * (1.0 + tanh_arg.tanh()));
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

/// Add bias in-place using assembly kernel
#[cfg(target_arch = "aarch64")]
pub fn add_bias_inplace(tensor: &mut [f16], bias: &[f16]) {
    debug_assert_eq!(tensor.len(), bias.len());
    unsafe {
        f16_vector_add_inplace(
            tensor.as_mut_ptr(),
            bias.as_ptr(),
            tensor.len(),
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn add_bias_inplace(tensor: &mut [f16], bias: &[f16]) {
    debug_assert_eq!(tensor.len(), bias.len());
    for i in 0..tensor.len() {
        tensor[i] = f16::from_f32(tensor[i].to_f32() + bias[i].to_f32());
    }
}

/// Add two slices in-place: a += b
pub fn add_inplace(a: &mut [f16], b: &[f16]) {
    add_bias_inplace(a, b);
}

/// Dot product - Rust implementation (assembly has ABI issues)
#[cfg(target_arch = "aarch64")]
pub fn dot_f16(a: &[f16], b: &[f16]) -> f16 {
    debug_assert_eq!(a.len(), b.len());
    let sum: f32 = a.iter().zip(b.iter()).map(|(x, y)| x.to_f32() * y.to_f32()).sum();
    f16::from_f32(sum)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn dot_f16(a: &[f16], b: &[f16]) -> f16 {
    debug_assert_eq!(a.len(), b.len());
    let sum: f32 = a.iter().zip(b.iter()).map(|(x, y)| x.to_f32() * y.to_f32()).sum();
    f16::from_f32(sum)
}
