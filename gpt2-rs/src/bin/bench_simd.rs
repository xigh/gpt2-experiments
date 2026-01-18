//! Benchmark SIMD pour le matmul GPT-2
//!
//! Ce benchmark compare les implémentations scalaire et SIMD pour:
//! - Dot product
//! - FMA row (c += a_val * b)
//! - Matmul complet
//!
//! Usage: cargo run --release --bin bench_simd

use std::time::Instant;

// ============================================================================
// CONFIGURATION
// ============================================================================

const WARMUP_ITERS: usize = 5;
const BENCH_ITERS: usize = 20;

// Dimensions GPT-2 typiques
const GPT2_DIMS: &[(usize, usize, usize)] = &[
    (8, 768, 2304),  // QKV projection
    (8, 768, 768),   // Attention output
    (8, 768, 3072),  // MLP fc1
    (8, 3072, 768),  // MLP fc2
    (8, 768, 50257), // LM head
];

// ============================================================================
// SCALAR IMPLEMENTATIONS (baseline)
// ============================================================================

/// Dot product scalaire
fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += unsafe { *a.get_unchecked(i) * *b.get_unchecked(i) };
    }
    sum
}

/// FMA row scalaire: c[j] += a_val * b[j]
fn fma_row_scalar(a_val: f32, b: &[f32], c: &mut [f32]) {
    debug_assert_eq!(b.len(), c.len());
    for j in 0..b.len() {
        unsafe {
            *c.get_unchecked_mut(j) += a_val * *b.get_unchecked(j);
        }
    }
}

/// Matmul scalaire avec tiling (baseline optimisé)
fn matmul_scalar(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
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
                                *c.get_unchecked_mut(out_row + j) +=
                                    a_val * *b.get_unchecked(b_row + j);
                            }
                        }
                    }
                }
            }
        }
    }
    c
}

// ============================================================================
// SIMD IMPLEMENTATIONS - AARCH64 (NEON)
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod simd_impl {
    use std::arch::aarch64::*;

    /// Dot product SIMD (NEON) - traite 4 floats par itération
    pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let chunks = n / 4;
        let remainder = n % 4;

        unsafe {
            // Accumulateurs SIMD (4 floats)
            let mut sum_vec = vdupq_n_f32(0.0);

            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();

            // Boucle principale (4 floats par itération)
            for i in 0..chunks {
                let offset = i * 4;
                let a_vec = vld1q_f32(a_ptr.add(offset));
                let b_vec = vld1q_f32(b_ptr.add(offset));
                sum_vec = vfmaq_f32(sum_vec, a_vec, b_vec);
            }

            // Réduction horizontale
            let mut sum = vaddvq_f32(sum_vec);

            // Cleanup (éléments restants)
            for i in (chunks * 4)..n {
                sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            }

            sum
        }
    }

    /// FMA row SIMD (NEON): c[j] += a_val * b[j]
    pub fn fma_row_simd(a_val: f32, b: &[f32], c: &mut [f32]) {
        debug_assert_eq!(b.len(), c.len());
        let n = b.len();
        let chunks = n / 4;

        unsafe {
            let a_vec = vdupq_n_f32(a_val);
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();

            // Boucle principale (4 floats par itération)
            for i in 0..chunks {
                let offset = i * 4;
                let b_vec = vld1q_f32(b_ptr.add(offset));
                let c_vec = vld1q_f32(c_ptr.add(offset));
                let result = vfmaq_f32(c_vec, a_vec, b_vec);
                vst1q_f32(c_ptr.add(offset), result);
            }

            // Cleanup
            for j in (chunks * 4)..n {
                *c.get_unchecked_mut(j) += a_val * *b.get_unchecked(j);
            }
        }
    }

    /// Matmul SIMD (NEON) avec tiling
    pub fn matmul_simd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        const BLOCK: usize = 128;

        for i0 in (0..m).step_by(BLOCK) {
            let i_max = (i0 + BLOCK).min(m);
            for k0 in (0..k).step_by(BLOCK) {
                let k_max = (k0 + BLOCK).min(k);
                for j0 in (0..n).step_by(BLOCK) {
                    let j_max = (j0 + BLOCK).min(n);
                    let j_len = j_max - j0;
                    let j_chunks = j_len / 4;

                    for i in i0..i_max {
                        for kk in k0..k_max {
                            let a_val = unsafe { *a.get_unchecked(i * k + kk) };
                            let b_row = kk * n + j0;
                            let out_row = i * n + j0;

                            unsafe {
                                let a_vec = vdupq_n_f32(a_val);
                                let b_ptr = b.as_ptr().add(b_row);
                                let c_ptr = c.as_mut_ptr().add(out_row);

                                // SIMD loop
                                for jj in 0..j_chunks {
                                    let offset = jj * 4;
                                    let b_vec = vld1q_f32(b_ptr.add(offset));
                                    let c_vec = vld1q_f32(c_ptr.add(offset));
                                    let result = vfmaq_f32(c_vec, a_vec, b_vec);
                                    vst1q_f32(c_ptr.add(offset), result);
                                }

                                // Cleanup
                                for j in (j_chunks * 4)..j_len {
                                    *c.get_unchecked_mut(out_row + j - j0 + j) +=
                                        a_val * *b.get_unchecked(b_row + j - j0 + j);
                                }
                            }
                        }
                    }
                }
            }
        }
        c
    }

    pub const SIMD_WIDTH: usize = 4;
    pub const SIMD_NAME: &str = "NEON (128-bit)";
}

// ============================================================================
// SIMD IMPLEMENTATIONS - X86_64 (SSE/AVX)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod simd_impl {
    use std::arch::x86_64::*;

    /// Dot product SIMD (SSE) - traite 4 floats par itération
    pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let chunks = n / 4;

        unsafe {
            let mut sum_vec = _mm_setzero_ps();
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();

            for i in 0..chunks {
                let offset = i * 4;
                let a_vec = _mm_loadu_ps(a_ptr.add(offset));
                let b_vec = _mm_loadu_ps(b_ptr.add(offset));
                sum_vec = _mm_add_ps(sum_vec, _mm_mul_ps(a_vec, b_vec));
            }

            // Réduction horizontale SSE
            let shuf = _mm_movehdup_ps(sum_vec);
            let sums = _mm_add_ps(sum_vec, shuf);
            let shuf = _mm_movehl_ps(sums, sums);
            let sums = _mm_add_ss(sums, shuf);
            let mut sum = _mm_cvtss_f32(sums);

            // Cleanup
            for i in (chunks * 4)..n {
                sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            }

            sum
        }
    }

    /// FMA row SIMD (SSE): c[j] += a_val * b[j]
    pub fn fma_row_simd(a_val: f32, b: &[f32], c: &mut [f32]) {
        debug_assert_eq!(b.len(), c.len());
        let n = b.len();
        let chunks = n / 4;

        unsafe {
            let a_vec = _mm_set1_ps(a_val);
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();

            for i in 0..chunks {
                let offset = i * 4;
                let b_vec = _mm_loadu_ps(b_ptr.add(offset));
                let c_vec = _mm_loadu_ps(c_ptr.add(offset));
                let result = _mm_add_ps(c_vec, _mm_mul_ps(a_vec, b_vec));
                _mm_storeu_ps(c_ptr.add(offset), result);
            }

            // Cleanup
            for j in (chunks * 4)..n {
                *c.get_unchecked_mut(j) += a_val * *b.get_unchecked(j);
            }
        }
    }

    /// Matmul SIMD (SSE) avec tiling
    pub fn matmul_simd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        const BLOCK: usize = 128;

        for i0 in (0..m).step_by(BLOCK) {
            let i_max = (i0 + BLOCK).min(m);
            for k0 in (0..k).step_by(BLOCK) {
                let k_max = (k0 + BLOCK).min(k);
                for j0 in (0..n).step_by(BLOCK) {
                    let j_max = (j0 + BLOCK).min(n);
                    let j_len = j_max - j0;
                    let j_chunks = j_len / 4;

                    for i in i0..i_max {
                        for kk in k0..k_max {
                            let a_val = unsafe { *a.get_unchecked(i * k + kk) };
                            let b_row = kk * n + j0;
                            let out_row = i * n + j0;

                            unsafe {
                                let a_vec = _mm_set1_ps(a_val);
                                let b_ptr = b.as_ptr().add(b_row);
                                let c_ptr = c.as_mut_ptr().add(out_row);

                                for jj in 0..j_chunks {
                                    let offset = jj * 4;
                                    let b_vec = _mm_loadu_ps(b_ptr.add(offset));
                                    let c_vec = _mm_loadu_ps(c_ptr.add(offset));
                                    let result = _mm_add_ps(c_vec, _mm_mul_ps(a_vec, b_vec));
                                    _mm_storeu_ps(c_ptr.add(offset), result);
                                }

                                // Cleanup
                                for j in (j_chunks * 4)..j_len {
                                    *c.get_unchecked_mut(out_row + j - j0 + j) +=
                                        a_val * *b.get_unchecked(b_row + j - j0 + j);
                                }
                            }
                        }
                    }
                }
            }
        }
        c
    }

    pub const SIMD_WIDTH: usize = 4;
    pub const SIMD_NAME: &str = "SSE (128-bit)";
}

// ============================================================================
// FALLBACK (no SIMD)
// ============================================================================

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod simd_impl {
    pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
        super::dot_product_scalar(a, b)
    }

    pub fn fma_row_simd(a_val: f32, b: &[f32], c: &mut [f32]) {
        super::fma_row_scalar(a_val, b, c)
    }

    pub fn matmul_simd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        super::matmul_scalar(a, b, m, k, n)
    }

    pub const SIMD_WIDTH: usize = 1;
    pub const SIMD_NAME: &str = "Scalar (no SIMD)";
}

use simd_impl::*;

// ============================================================================
// CORRECTNESS TESTS
// ============================================================================

fn test_dot_product_correctness() -> (bool, f32) {
    let sizes = [64, 256, 768, 1000, 3072];
    let mut max_diff: f32 = 0.0;

    for &size in &sizes {
        let a: Vec<f32> = (0..size).map(|i| (i as f32 * 0.001).sin()).collect();
        let b: Vec<f32> = (0..size).map(|i| (i as f32 * 0.002).cos()).collect();

        let scalar = dot_product_scalar(&a, &b);
        let simd = dot_product_simd(&a, &b);
        let diff = (scalar - simd).abs();
        max_diff = max_diff.max(diff);
    }

    (max_diff < 1e-4, max_diff)
}

fn test_fma_row_correctness() -> (bool, f32) {
    let sizes = [64, 256, 768, 1000, 3072];
    let mut max_diff: f32 = 0.0;

    for &size in &sizes {
        let a_val = 1.5f32;
        let b: Vec<f32> = (0..size).map(|i| (i as f32 * 0.001).sin()).collect();

        let mut c_scalar: Vec<f32> = (0..size).map(|i| (i as f32 * 0.003).cos()).collect();
        let mut c_simd = c_scalar.clone();

        fma_row_scalar(a_val, &b, &mut c_scalar);
        fma_row_simd(a_val, &b, &mut c_simd);

        for i in 0..size {
            let diff = (c_scalar[i] - c_simd[i]).abs();
            max_diff = max_diff.max(diff);
        }
    }

    (max_diff < 1e-4, max_diff)
}

fn test_matmul_correctness() -> Vec<(String, bool, f32)> {
    let test_cases = [
        (2, 2, 2),
        (4, 4, 4),
        (8, 768, 768),
        (8, 768, 2304),
        (8, 768, 3072),
    ];

    let mut results = Vec::new();

    for &(m, k, n) in &test_cases {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.001).sin() * 0.1))
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32 * 0.002).cos() * 0.1))
            .collect();

        let c_scalar = matmul_scalar(&a, &b, m, k, n);
        let c_simd = matmul_simd(&a, &b, m, k, n);

        let mut max_diff: f32 = 0.0;
        for i in 0..m * n {
            let diff = (c_scalar[i] - c_simd[i]).abs();
            max_diff = max_diff.max(diff);
        }

        let name = format!("{}x{}x{}", m, k, n);
        results.push((name, max_diff < 1e-4, max_diff));
    }

    results
}

// ============================================================================
// BENCHMARKS
// ============================================================================

fn bench_dot_product(size: usize) -> (f64, f64, f64) {
    let a: Vec<f32> = (0..size).map(|i| (i as f32 * 0.001).sin()).collect();
    let b: Vec<f32> = (0..size).map(|i| (i as f32 * 0.002).cos()).collect();

    // Warmup
    for _ in 0..WARMUP_ITERS {
        let _ = dot_product_scalar(&a, &b);
        let _ = dot_product_simd(&a, &b);
    }

    // Benchmark scalar
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let _ = dot_product_scalar(&a, &b);
    }
    let scalar_time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    // Benchmark SIMD
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let _ = dot_product_simd(&a, &b);
    }
    let simd_time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    let speedup = scalar_time / simd_time;
    (scalar_time * 1e6, simd_time * 1e6, speedup) // Return in µs
}

fn bench_fma_row(size: usize) -> (f64, f64, f64) {
    let a_val = 1.5f32;
    let b: Vec<f32> = (0..size).map(|i| (i as f32 * 0.001).sin()).collect();
    let c_init: Vec<f32> = (0..size).map(|i| (i as f32 * 0.003).cos()).collect();

    // Warmup
    for _ in 0..WARMUP_ITERS {
        let mut c = c_init.clone();
        fma_row_scalar(a_val, &b, &mut c);
        let mut c = c_init.clone();
        fma_row_simd(a_val, &b, &mut c);
    }

    // Benchmark scalar
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let mut c = c_init.clone();
        fma_row_scalar(a_val, &b, &mut c);
    }
    let scalar_time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    // Benchmark SIMD
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let mut c = c_init.clone();
        fma_row_simd(a_val, &b, &mut c);
    }
    let simd_time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    let speedup = scalar_time / simd_time;
    (scalar_time * 1e6, simd_time * 1e6, speedup)
}

fn bench_matmul(m: usize, k: usize, n: usize) -> (f64, f64, f64, f64) {
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32 * 0.001).sin() * 0.1))
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32 * 0.002).cos() * 0.1))
        .collect();

    // Warmup
    for _ in 0..WARMUP_ITERS {
        let _ = matmul_scalar(&a, &b, m, k, n);
        let _ = matmul_simd(&a, &b, m, k, n);
    }

    // Benchmark scalar
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let _ = matmul_scalar(&a, &b, m, k, n);
    }
    let scalar_time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    // Benchmark SIMD
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let _ = matmul_simd(&a, &b, m, k, n);
    }
    let simd_time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    let speedup = scalar_time / simd_time;
    let flops = 2.0 * m as f64 * k as f64 * n as f64;
    let gflops = flops / simd_time / 1e9;

    (scalar_time * 1e3, simd_time * 1e3, speedup, gflops) // Return in ms
}

// ============================================================================
// MAIN
// ============================================================================

fn main() {
    println!("=== SIMD Benchmark Results ===\n");

    // Architecture info
    #[cfg(target_arch = "aarch64")]
    println!("Architecture: aarch64 (Apple Silicon)");
    #[cfg(target_arch = "x86_64")]
    println!("Architecture: x86_64");
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    println!("Architecture: unknown (scalar fallback)");

    println!("SIMD: {} ({} floats)", SIMD_NAME, SIMD_WIDTH);
    println!();

    // ========== CORRECTNESS TESTS ==========
    println!("--- Correctness Tests ---");

    let (pass, max_diff) = test_dot_product_correctness();
    println!(
        "[{}] dot_product: max_diff = {:.2e}",
        if pass { "PASS" } else { "FAIL" },
        max_diff
    );

    let (pass, max_diff) = test_fma_row_correctness();
    println!(
        "[{}] fma_row: max_diff = {:.2e}",
        if pass { "PASS" } else { "FAIL" },
        max_diff
    );

    let matmul_results = test_matmul_correctness();
    for (name, pass, max_diff) in &matmul_results {
        println!(
            "[{}] matmul {}: max_diff = {:.2e}",
            if *pass { "PASS" } else { "FAIL" },
            name,
            max_diff
        );
    }

    // Check if all tests passed
    let all_pass = matmul_results.iter().all(|(_, p, _)| *p);
    if !all_pass {
        println!("\n[ERROR] Some correctness tests failed! Aborting benchmarks.");
        return;
    }

    println!();

    // ========== DOT PRODUCT BENCHMARK ==========
    println!("--- Dot Product Benchmark ---");
    for &size in &[768, 3072] {
        let (scalar, simd, speedup) = bench_dot_product(size);
        println!(
            "K={}: scalar={:.2} µs, simd={:.2} µs, speedup={:.2}x",
            size, scalar, simd, speedup
        );
    }
    println!();

    // ========== FMA ROW BENCHMARK ==========
    println!("--- FMA Row Benchmark ---");
    for &size in &[768, 2304, 3072, 50257] {
        let (scalar, simd, speedup) = bench_fma_row(size);
        println!(
            "N={}: scalar={:.2} µs, simd={:.2} µs, speedup={:.2}x",
            size, scalar, simd, speedup
        );
    }
    println!();

    // ========== MATMUL BENCHMARK ==========
    println!("--- Matmul Benchmark ---");
    println!(
        "{:<18} {:>12} {:>12} {:>10} {:>10}",
        "Dimensions", "Scalar (ms)", "SIMD (ms)", "Speedup", "GFLOPS"
    );
    println!("{}", "-".repeat(66));

    for &(m, k, n) in GPT2_DIMS {
        let (scalar, simd, speedup, gflops) = bench_matmul(m, k, n);
        println!(
            "{:>2}x{:>4}x{:<5} {:>12.2} {:>12.2} {:>9.2}x {:>10.1}",
            m, k, n, scalar, simd, speedup, gflops
        );
    }
    println!();

    // ========== SUMMARY ==========
    println!("--- Summary ---");
    let avg_speedup: f64 = GPT2_DIMS
        .iter()
        .map(|&(m, k, n)| bench_matmul(m, k, n).2)
        .sum::<f64>()
        / GPT2_DIMS.len() as f64;

    println!("Average matmul speedup: {:.2}x", avg_speedup);

    if avg_speedup >= 1.3 {
        println!("Recommendation: GO - SIMD worth implementing");
    } else if avg_speedup >= 1.1 {
        println!("Recommendation: MARGINAL - Small gain, consider memory-bound limitations");
    } else {
        println!("Recommendation: NO-GO - Gain too small (memory-bound dominant)");
    }
}
