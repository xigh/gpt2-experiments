use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::mem::ManuallyDrop;
use std::sync::{Mutex, OnceLock};
use std::thread;

use crossbeam::channel::{self, Receiver, Sender};

thread_local! {
    static TENSOR_POOL: RefCell<Vec<Vec<f32>>> = RefCell::new(Vec::new());
    static TENSOR_POOL_STATS: RefCell<PoolStats> = RefCell::new(PoolStats::new());
}

static MATMUL_STATS: OnceLock<Mutex<HashMap<(usize, usize, usize), usize>>> = OnceLock::new();

// =============================================================================
// Thread Pool pour matmul parallèle
// =============================================================================

type Job = Box<dyn FnOnce() + Send>;

struct ThreadPool {
    senders: Vec<Sender<Job>>,
    done_rx: Receiver<()>,
    num_threads: usize,
}

static THREAD_POOL: OnceLock<ThreadPool> = OnceLock::new();

impl ThreadPool {
    fn new(num_threads: usize) -> Self {
        let (done_tx, done_rx) = channel::unbounded();
        let mut senders = Vec::with_capacity(num_threads);

        for _ in 0..num_threads {
            let (tx, rx) = channel::unbounded::<Job>();
            let done = done_tx.clone();

            thread::spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                    let _ = done.send(());
                }
            });

            senders.push(tx);
        }

        Self {
            senders,
            done_rx,
            num_threads,
        }
    }

    fn execute<F: FnOnce() + Send + 'static>(&self, thread_id: usize, f: F) {
        let _ = self.senders[thread_id].send(Box::new(f));
    }

    fn wait(&self, count: usize) {
        for _ in 0..count {
            let _ = self.done_rx.recv();
        }
    }
}

fn get_thread_pool() -> &'static ThreadPool {
    THREAD_POOL.get_or_init(|| {
        let num_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        ThreadPool::new(num_threads)
    })
}

fn matmul_stats_map() -> &'static Mutex<HashMap<(usize, usize, usize), usize>> {
    MATMUL_STATS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[derive(Clone, Copy, Debug)]
pub struct PoolStats {
    pub hits: usize,
    pub misses: usize,
    pub returns: usize,
    pub pool_len: usize,
    pub pool_bytes: usize,
}

impl PoolStats {
    fn new() -> Self {
        Self {
            hits: 0,
            misses: 0,
            returns: 0,
            pool_len: 0,
            pool_bytes: 0,
        }
    }
}

fn take_buffer(size: usize) -> Vec<f32> {
    if size == 0 {
        return Vec::new();
    }
    TENSOR_POOL.with(|pool| {
        let mut pool = pool.borrow_mut();
        if let Some(pos) = pool.iter().position(|buf| buf.capacity() >= size) {
            let mut buf = pool.swap_remove(pos);
            buf.resize(size, 0.0);
            TENSOR_POOL_STATS.with(|stats| {
                let mut stats = stats.borrow_mut();
                stats.hits += 1;
            });
            buf
        } else {
            TENSOR_POOL_STATS.with(|stats| {
                let mut stats = stats.borrow_mut();
                stats.misses += 1;
            });
            vec![0.0; size]
        }
    })
}

/// Error types for tensor operations
#[derive(Debug)]
pub enum TensorError {
    /// Shape mismatch
    ShapeMismatch(String),
    /// Index out of bounds
    IndexOutOfBounds(String),
    /// Memory mapping error
    MemoryMapError(String),
    /// IO error
    IoError(std::io::Error),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeMismatch(msg) => write!(f, "Shape mismatch: {}", msg),
            TensorError::IndexOutOfBounds(msg) => write!(f, "Index out of bounds: {}", msg),
            TensorError::MemoryMapError(msg) => write!(f, "Memory map error: {}", msg),
            TensorError::IoError(err) => write!(f, "IO error: {}", err),
        }
    }
}

impl std::error::Error for TensorError {}

impl From<std::io::Error> for TensorError {
    fn from(err: std::io::Error) -> Self {
        TensorError::IoError(err)
    }
}

/// A simple tensor structure for GPT-2 inference
#[derive(Debug, Clone)]
pub struct Tensor {
    /// Data stored as f32
    pub data: Vec<f32>,
    /// Shape of the tensor
    pub shape: Vec<usize>,
    /// Number of elements
    pub size: usize,
}

impl Tensor {
    /// Create a new tensor with given shape
    pub fn new(shape: Vec<usize>) -> Self {
        let size = shape.iter().product();
        Self {
            data: take_buffer(size),
            shape,
            size,
        }
    }

    /// Create a tensor from existing data
    pub fn from_data(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let size = shape.iter().product();
        if data.len() != size {
            return Err(TensorError::ShapeMismatch(format!(
                "Data length {} doesn't match shape product {}",
                data.len(),
                size
            )));
        }
        Ok(Self { data, shape, size })
    }

    /// Get the number of dimensions
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Check if tensor is empty
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Reshape the tensor (if total size matches)
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let new_size: usize = new_shape.iter().product();
        if new_size != self.size {
            return Err(TensorError::ShapeMismatch(format!(
                "Cannot reshape from size {} to size {}",
                self.size, new_size
            )));
        }
        Ok(Self {
            data: self.data.clone(),
            shape: new_shape,
            size: self.size,
        })
    }

    /// Reshape the tensor without cloning data (consumes self)
    pub fn reshape_owned(mut self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let new_size: usize = new_shape.iter().product();
        if new_size != self.size {
            return Err(TensorError::ShapeMismatch(format!(
                "Cannot reshape from size {} to size {}",
                self.size, new_size
            )));
        }
        self.shape = new_shape;
        Ok(self)
    }

    /// Get a mutable reference to the data
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Consume the tensor and return its backing buffer.
    pub fn into_data(self) -> Vec<f32> {
        let mut this = ManuallyDrop::new(self);
        std::mem::take(&mut this.data)
    }

    /// Fill tensor with zeros
    pub fn zeros(shape: Vec<usize>) -> Self {
        Self::new(shape)
    }

    /// Fill tensor with ones
    pub fn ones(shape: Vec<usize>) -> Self {
        let size = shape.iter().product();
        Self {
            data: vec![1.0; size],
            shape,
            size,
        }
    }

    /// Create tensor from a slice (1D)
    pub fn from_slice(data: &[f32]) -> Self {
        let size = data.len();
        let mut buf = take_buffer(size);
        buf.copy_from_slice(data);
        Self {
            data: buf,
            shape: vec![size],
            size,
        }
    }

    /// Create tensor from a u32 slice (1D)
    pub fn from_slice_u32(data: &[u32]) -> Self {
        let size = data.len();
        let mut buf = take_buffer(size);
        for (i, &x) in data.iter().enumerate() {
            buf[i] = x as f32;
        }
        Self {
            data: buf,
            shape: vec![size],
            size,
        }
    }

    /// Get element at linear index
    pub fn get(&self, index: usize) -> Option<f32> {
        self.data.get(index).copied()
    }

    /// Set element at linear index
    pub fn set(&mut self, index: usize, value: f32) -> Result<(), TensorError> {
        if index >= self.size {
            return Err(TensorError::IndexOutOfBounds(format!(
                "Index {} out of bounds for size {}",
                index, self.size
            )));
        }
        self.data[index] = value;
        Ok(())
    }

    /// Print tensor info for debugging
    pub fn info(&self) -> String {
        format!(
            "Tensor(shape={:?}, size={}, ndim={})",
            self.shape,
            self.size,
            self.ndim()
        )
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if self.data.capacity() == 0 {
            return;
        }
        let mut buf = std::mem::take(&mut self.data);
        buf.clear();
        TENSOR_POOL.with(|pool| pool.borrow_mut().push(buf));
        TENSOR_POOL_STATS.with(|stats| {
            let mut stats = stats.borrow_mut();
            stats.returns += 1;
        });
    }
}

pub fn pool_stats() -> PoolStats {
    TENSOR_POOL.with(|pool| {
        let pool = pool.borrow();
        let pool_bytes: usize = pool.iter().map(|buf| buf.capacity() * 4).sum();
        TENSOR_POOL_STATS.with(|stats| {
            let mut stats = stats.borrow_mut();
            stats.pool_len = pool.len();
            stats.pool_bytes = pool_bytes;
            *stats
        })
    })
}

/// Matrix multiplication (C = A * B)
/// Utilise automatiquement la version parallèle si M >= 2 (seuil de rentabilité)
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    // Check dimensions: (m, k) * (k, n) -> (m, n)
    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(TensorError::ShapeMismatch(
            "Both tensors must be 2D for matrix multiplication".to_string(),
        ));
    }

    let (m, k_a) = (a.shape[0], a.shape[1]);
    let (k_b, n) = (b.shape[0], b.shape[1]);

    if k_a != k_b {
        return Err(TensorError::ShapeMismatch(format!(
            "Inner dimensions must match: {} != {}",
            k_a, k_b
        )));
    }

    if let Ok(mut stats) = matmul_stats_map().lock() {
        *stats.entry((m, k_a, n)).or_insert(0) += 1;
    }

    // Seuil de rentabilité: M >= 2 d'après bench_threading.rs
    // Pour M=1, l'overhead du pool (~36µs) > temps de calcul
    let pool = get_thread_pool();
    if m >= 2 && pool.num_threads > 1 {
        matmul_parallel_impl(&a.data, &b.data, m, k_a, n, pool)
    } else {
        matmul_sequential_impl(&a.data, &b.data, m, k_a, n)
    }
}

/// Matmul séquentiel (pour M=1 ou fallback)
fn matmul_sequential_impl(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    // BLOCK=128 optimal d'après benchmark (voir REPORT2.md)
    const BLOCK: usize = 128;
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

/// Matmul parallèle avec thread pool (pour M >= 2)
fn matmul_parallel_impl(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    pool: &ThreadPool,
) -> Result<Tensor, TensorError> {
    let mut result = Tensor::zeros(vec![m, n]);

    let num_threads = pool.num_threads.min(m); // Pas plus de threads que de lignes
    let rows_per_thread = (m + num_threads - 1) / num_threads;

    // Raw pointers pour contourner les lifetimes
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
            let a = unsafe { std::slice::from_raw_parts(a_ptr as *const f32, m * k) };
            let b = unsafe { std::slice::from_raw_parts(b_ptr as *const f32, k * n) };
            let c = unsafe {
                std::slice::from_raw_parts_mut(
                    (c_ptr as *mut f32).add(start_row * n),
                    chunk_rows * n,
                )
            };

            const BLOCK: usize = 128;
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

pub fn matmul_stats() -> Vec<(usize, usize, usize, usize)> {
    let stats = matmul_stats_map()
        .lock()
        .map(|map| {
            let mut entries: Vec<(usize, usize, usize, usize)> = map
                .iter()
                .map(|(&(m, k, n), &count)| (m, k, n, count))
                .collect();
            entries.sort_by(|a, b| b.3.cmp(&a.3));
            entries
        })
        .unwrap_or_default();
    stats
}

/// Element-wise addition
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.shape != b.shape {
        return Err(TensorError::ShapeMismatch(
            "Tensors must have the same shape for addition".to_string(),
        ));
    }

    let mut result = Tensor::zeros(a.shape.clone());
    for i in 0..a.size {
        unsafe {
            *result.data.get_unchecked_mut(i) = *a.data.get_unchecked(i) + *b.data.get_unchecked(i);
        }
    }

    Ok(result)
}

/// Element-wise subtraction
pub fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.shape != b.shape {
        return Err(TensorError::ShapeMismatch(
            "Tensors must have the same shape for subtraction".to_string(),
        ));
    }

    let mut result = Tensor::zeros(a.shape.clone());
    for i in 0..a.size {
        unsafe {
            *result.data.get_unchecked_mut(i) = *a.data.get_unchecked(i) - *b.data.get_unchecked(i);
        }
    }

    Ok(result)
}

/// Element-wise multiplication
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.shape != b.shape {
        return Err(TensorError::ShapeMismatch(
            "Tensors must have the same shape for multiplication".to_string(),
        ));
    }

    let mut result = Tensor::zeros(a.shape.clone());
    for i in 0..a.size {
        unsafe {
            *result.data.get_unchecked_mut(i) = *a.data.get_unchecked(i) * *b.data.get_unchecked(i);
        }
    }

    Ok(result)
}

/// Scalar multiplication
pub fn scalar_mul(tensor: &Tensor, scalar: f32) -> Tensor {
    let mut result = Tensor::zeros(tensor.shape.clone());
    for i in 0..tensor.size {
        unsafe {
            *result.data.get_unchecked_mut(i) = *tensor.data.get_unchecked(i) * scalar;
        }
    }
    result
}

/// Softmax function (along last dimension)
pub fn softmax(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if tensor.is_empty() {
        return Ok(Tensor::zeros(tensor.shape.clone()));
    }

    let mut result = Tensor::zeros(tensor.shape.clone());

    let last_dim = tensor.shape[tensor.ndim() - 1];
    let outer = tensor.size / last_dim;

    for i in 0..outer {
        let offset = i * last_dim;

        // Find max for numerical stability
        let mut max_val = f32::NEG_INFINITY;
        for j in 0..last_dim {
            let v = unsafe { *tensor.data.get_unchecked(offset + j) };
            if v > max_val {
                max_val = v;
            }
        }

        // Compute exp and sum
        let mut sum = 0.0;
        for j in 0..last_dim {
            let exp_val = (unsafe { *tensor.data.get_unchecked(offset + j) } - max_val).exp();
            unsafe {
                *result.data.get_unchecked_mut(offset + j) = exp_val;
            }
            sum += exp_val;
        }

        // Normalize
        let inv_sum = 1.0 / sum;
        for j in 0..last_dim {
            let idx = offset + j;
            unsafe {
                *result.data.get_unchecked_mut(idx) *= inv_sum;
            }
        }
    }

    Ok(result)
}

/// Gelu activation function
pub fn gelu(tensor: &Tensor) -> Tensor {
    let mut result = Tensor::zeros(tensor.shape.clone());

    for i in 0..tensor.size {
        let x = unsafe { *tensor.data.get_unchecked(i) };
        // Gelu approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        let x_cubed = x * x * x;
        let tanh_arg = 0.7978845608 * (x + 0.044715 * x_cubed);
        unsafe {
            *result.data.get_unchecked_mut(i) = 0.5 * x * (1.0 + tanh_arg.tanh());
        }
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
    if weight.shape != bias.shape {
        return Err(TensorError::ShapeMismatch(
            "Weight and bias must have the same shape".to_string(),
        ));
    }

    let mut result = Tensor::zeros(tensor.shape.clone());
    let last_dim = tensor.shape[tensor.ndim() - 1];

    if weight.shape != vec![last_dim] {
        return Err(TensorError::ShapeMismatch(format!(
            "Weight and bias must match last dimension {}, got {:?}",
            last_dim, weight.shape
        )));
    }

    match tensor.ndim() {
        1 => {
            // 1D layer norm
            let mut sum = 0.0;
            for i in 0..last_dim {
                sum += unsafe { *tensor.data.get_unchecked(i) };
            }
            let mean = sum / last_dim as f32;
            let mut var_sum = 0.0;
            for i in 0..last_dim {
                let x = unsafe { *tensor.data.get_unchecked(i) };
                let diff = x - mean;
                var_sum += diff * diff;
            }
            let variance = var_sum / last_dim as f32;
            let std_dev = (variance + epsilon).sqrt();
            let inv_std = 1.0 / std_dev;

            for i in 0..last_dim {
                let normalized = (unsafe { *tensor.data.get_unchecked(i) } - mean) * inv_std;
                unsafe {
                    *result.data.get_unchecked_mut(i) =
                        normalized * *weight.data.get_unchecked(i) + *bias.data.get_unchecked(i);
                }
            }
        }
        _ => {
            // Layer norm along last dimension for 2D+ tensors
            let outer = tensor.size / last_dim;

            for i in 0..outer {
                let offset = i * last_dim;

                // Compute mean and variance for this slice
                let mut sum = 0.0;
                for j in 0..last_dim {
                    sum += unsafe { *tensor.data.get_unchecked(offset + j) };
                }
                let mean = sum / last_dim as f32;
                let mut var_sum = 0.0;
                for j in 0..last_dim {
                    let x = unsafe { *tensor.data.get_unchecked(offset + j) };
                    let diff = x - mean;
                    var_sum += diff * diff;
                }
                let variance = var_sum / last_dim as f32;
                let std_dev = (variance + epsilon).sqrt();
                let inv_std = 1.0 / std_dev;

                for j in 0..last_dim {
                    let normalized =
                        (unsafe { *tensor.data.get_unchecked(offset + j) } - mean) * inv_std;
                    unsafe {
                        *result.data.get_unchecked_mut(offset + j) = normalized
                            * *weight.data.get_unchecked(j)
                            + *bias.data.get_unchecked(j);
                    }
                }
            }
        }
    }

    Ok(result)
}

/// Transpose a 2D matrix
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
            let src_idx = i * cols + j;
            let dst_idx = j * rows + i;
            unsafe {
                *result.data.get_unchecked_mut(dst_idx) = *tensor.data.get_unchecked(src_idx);
            }
        }
    }

    Ok(result)
}

/// Transpose tensor with specified permutation of dimensions
pub fn transpose_with_perm(tensor: &Tensor, perm: &[usize]) -> Result<Tensor, TensorError> {
    if tensor.ndim() != perm.len() {
        return Err(TensorError::ShapeMismatch(format!(
            "Permutation length {} must match tensor ndim {}",
            perm.len(),
            tensor.ndim()
        )));
    }

    // For now, only support specific transpositions needed for attention
    match (tensor.ndim(), perm) {
        (4, [0, 2, 1, 3]) => {
            // [batch_size, num_heads, seq_len, head_dim] -> [batch_size, seq_len, num_heads, head_dim]
            let (batch_size, num_heads, seq_len, head_dim) = (
                tensor.shape[0],
                tensor.shape[1],
                tensor.shape[2],
                tensor.shape[3],
            );

            let mut output_data = vec![0.0; tensor.size];

            for b in 0..batch_size {
                for s in 0..seq_len {
                    for h in 0..num_heads {
                        for d in 0..head_dim {
                            let src_idx = ((b * num_heads + h) * seq_len + s) * head_dim + d;
                            let dst_idx = ((b * seq_len + s) * num_heads + h) * head_dim + d;
                            output_data[dst_idx] = tensor.data[src_idx];
                        }
                    }
                }
            }

            Tensor::from_data(output_data, vec![batch_size, seq_len, num_heads, head_dim])
        }
        _ => Err(TensorError::ShapeMismatch(
            "Unsupported transpose permutation".to_string(),
        )),
    }
}
