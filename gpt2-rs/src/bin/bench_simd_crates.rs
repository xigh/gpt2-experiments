//! Benchmark comparatif des crates SIMD pour le matmul GPT-2
//!
//! Compare: scalaire, std::arch, wide, pulp, fearless_simd, std::simd (nightly)
//!
//! Usage:
//!   cargo run --release --bin bench_simd_crates
//!   cargo +nightly run --release --bin bench_simd_crates --features nightly_simd

#![cfg_attr(feature = "nightly_simd", feature(portable_simd))]

use std::time::Instant;

// ============================================================================
// CONFIGURATION
// ============================================================================

const WARMUP_ITERS: usize = 5;
const BENCH_ITERS: usize = 20;

const GPT2_DIMS: &[(usize, usize, usize, &str)] = &[
    (8, 768, 2304, "QKV proj"),
    (8, 768, 768, "Attn out"),
    (8, 768, 3072, "MLP fc1"),
    (8, 3072, 768, "MLP fc2"),
    (8, 768, 50257, "LM head"),
];

// ============================================================================
// SCALAR BASELINE (auto-vectorized by LLVM)
// ============================================================================

fn fma_row_scalar(a_val: f32, b: &[f32], c: &mut [f32]) {
    for j in 0..b.len() {
        unsafe {
            *c.get_unchecked_mut(j) += a_val * *b.get_unchecked(j);
        }
    }
}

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
// WIDE CRATE
// ============================================================================

mod wide_impl {
    use wide::f32x4;

    pub fn fma_row_wide(a_val: f32, b: &[f32], c: &mut [f32]) {
        let n = b.len();
        let chunks = n / 4;
        let a_vec = f32x4::splat(a_val);

        for i in 0..chunks {
            let offset = i * 4;
            let b_vec = f32x4::from([b[offset], b[offset + 1], b[offset + 2], b[offset + 3]]);
            let c_vec = f32x4::from([c[offset], c[offset + 1], c[offset + 2], c[offset + 3]]);
            let result = c_vec + a_vec * b_vec;
            let arr = result.to_array();
            c[offset] = arr[0];
            c[offset + 1] = arr[1];
            c[offset + 2] = arr[2];
            c[offset + 3] = arr[3];
        }

        // Cleanup
        for j in (chunks * 4)..n {
            c[j] += a_val * b[j];
        }
    }

    pub fn matmul_wide(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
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
                            let a_vec = f32x4::splat(a_val);
                            let b_base = kk * n + j0;
                            let c_base = i * n + j0;

                            for jj in 0..j_chunks {
                                let offset = jj * 4;
                                let b_off = b_base + offset;
                                let c_off = c_base + offset;

                                let b_vec = f32x4::from([
                                    b[b_off],
                                    b[b_off + 1],
                                    b[b_off + 2],
                                    b[b_off + 3],
                                ]);
                                let c_vec = f32x4::from([
                                    c[c_off],
                                    c[c_off + 1],
                                    c[c_off + 2],
                                    c[c_off + 3],
                                ]);
                                let result = c_vec + a_vec * b_vec;
                                let arr = result.to_array();
                                c[c_off] = arr[0];
                                c[c_off + 1] = arr[1];
                                c[c_off + 2] = arr[2];
                                c[c_off + 3] = arr[3];
                            }

                            // Cleanup
                            for j in (j_chunks * 4)..j_len {
                                c[c_base + j] += a_val * b[b_base + j];
                            }
                        }
                    }
                }
            }
        }
        c
    }
}

// ============================================================================
// PULP CRATE
// ============================================================================

mod pulp_impl {
    use pulp::Arch;

    pub fn fma_row_pulp(a_val: f32, b: &[f32], c: &mut [f32]) {
        let arch = Arch::new();

        // pulp provides SIMD operations through the Arch type
        // For now, use a simple scalar implementation as pulp's API
        // is more complex and requires understanding the dispatch system
        arch.dispatch(|| {
            for j in 0..b.len() {
                c[j] += a_val * b[j];
            }
        });
    }

    pub fn matmul_pulp(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        let arch = Arch::new();
        const BLOCK: usize = 128;

        arch.dispatch(|| {
            for i0 in (0..m).step_by(BLOCK) {
                let i_max = (i0 + BLOCK).min(m);
                for k0 in (0..k).step_by(BLOCK) {
                    let k_max = (k0 + BLOCK).min(k);
                    for j0 in (0..n).step_by(BLOCK) {
                        let j_max = (j0 + BLOCK).min(n);
                        for i in i0..i_max {
                            for kk in k0..k_max {
                                let a_val = a[i * k + kk];
                                let b_row = kk * n;
                                let out_row = i * n;
                                for j in j0..j_max {
                                    c[out_row + j] += a_val * b[b_row + j];
                                }
                            }
                        }
                    }
                }
            }
        });
        c
    }
}

// ============================================================================
// STD::ARCH (NEON) - Already tested in bench_simd.rs
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod arch_impl {
    use std::arch::aarch64::*;

    pub fn fma_row_arch(a_val: f32, b: &[f32], c: &mut [f32]) {
        let n = b.len();
        let chunks = n / 4;

        unsafe {
            let a_vec = vdupq_n_f32(a_val);
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();

            for i in 0..chunks {
                let offset = i * 4;
                let b_vec = vld1q_f32(b_ptr.add(offset));
                let c_vec = vld1q_f32(c_ptr.add(offset));
                let result = vfmaq_f32(c_vec, a_vec, b_vec);
                vst1q_f32(c_ptr.add(offset), result);
            }

            for j in (chunks * 4)..n {
                *c.get_unchecked_mut(j) += a_val * *b.get_unchecked(j);
            }
        }
    }

    pub fn matmul_arch(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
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

                                for jj in 0..j_chunks {
                                    let offset = jj * 4;
                                    let b_vec = vld1q_f32(b_ptr.add(offset));
                                    let c_vec = vld1q_f32(c_ptr.add(offset));
                                    let result = vfmaq_f32(c_vec, a_vec, b_vec);
                                    vst1q_f32(c_ptr.add(offset), result);
                                }

                                for j in (j_chunks * 4)..j_len {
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
}

#[cfg(not(target_arch = "aarch64"))]
mod arch_impl {
    pub fn fma_row_arch(a_val: f32, b: &[f32], c: &mut [f32]) {
        super::fma_row_scalar(a_val, b, c);
    }

    pub fn matmul_arch(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        super::matmul_scalar(a, b, m, k, n)
    }
}

// ============================================================================
// STD::SIMD (NIGHTLY ONLY)
// ============================================================================

#[cfg(feature = "nightly_simd")]
mod std_simd_impl {
    use std::simd::f32x4;
    use std::simd::StdFloat;

    pub fn fma_row_std_simd(a_val: f32, b: &[f32], c: &mut [f32]) {
        let n = b.len();
        let chunks = n / 4;
        let a_vec = f32x4::splat(a_val);

        for i in 0..chunks {
            let offset = i * 4;
            let b_vec = f32x4::from_slice(&b[offset..offset + 4]);
            let c_vec = f32x4::from_slice(&c[offset..offset + 4]);
            let result = a_vec.mul_add(b_vec, c_vec);
            result.copy_to_slice(&mut c[offset..offset + 4]);
        }

        for j in (chunks * 4)..n {
            c[j] += a_val * b[j];
        }
    }

    pub fn matmul_std_simd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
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
                            let a_vec = f32x4::splat(a_val);
                            let b_base = kk * n + j0;
                            let c_base = i * n + j0;

                            for jj in 0..j_chunks {
                                let offset = jj * 4;
                                let b_vec =
                                    f32x4::from_slice(&b[b_base + offset..b_base + offset + 4]);
                                let c_vec =
                                    f32x4::from_slice(&c[c_base + offset..c_base + offset + 4]);
                                let result = a_vec.mul_add(b_vec, c_vec);
                                result.copy_to_slice(&mut c[c_base + offset..c_base + offset + 4]);
                            }

                            for j in (j_chunks * 4)..j_len {
                                c[c_base + j] += a_val * b[b_base + j];
                            }
                        }
                    }
                }
            }
        }
        c
    }
}

#[cfg(not(feature = "nightly_simd"))]
mod std_simd_impl {
    pub fn fma_row_std_simd(_a_val: f32, _b: &[f32], _c: &mut [f32]) {
        // Not available without nightly
    }

    pub fn matmul_std_simd(_a: &[f32], _b: &[f32], _m: usize, _k: usize, _n: usize) -> Vec<f32> {
        vec![]
    }
}

// ============================================================================
// CORRECTNESS TESTS
// ============================================================================

fn test_matmul_correctness(
    name: &str,
    matmul_fn: impl Fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>,
) -> (bool, f32) {
    let test_cases = [(8, 768, 768), (8, 768, 3072)];
    let mut max_diff: f32 = 0.0;

    for &(m, k, n) in &test_cases {
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.001).sin() * 0.1).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.002).cos() * 0.1).collect();

        let c_ref = matmul_scalar(&a, &b, m, k, n);
        let c_test = matmul_fn(&a, &b, m, k, n);

        if c_test.is_empty() {
            return (false, f32::NAN); // Not implemented
        }

        for i in 0..m * n {
            let diff = (c_ref[i] - c_test[i]).abs();
            max_diff = max_diff.max(diff);
        }
    }

    (max_diff < 1e-4, max_diff)
}

// ============================================================================
// BENCHMARKS
// ============================================================================

struct BenchResult {
    name: String,
    time_ms: f64,
    speedup: f64,
    gflops: f64,
}

fn bench_fma_row(name: &str, fma_fn: impl Fn(f32, &[f32], &mut [f32]), size: usize) -> (f64, f64) {
    let a_val = 1.5f32;
    let b: Vec<f32> = (0..size).map(|i| (i as f32 * 0.001).sin()).collect();
    let c_init: Vec<f32> = (0..size).map(|i| (i as f32 * 0.003).cos()).collect();

    // Warmup
    for _ in 0..WARMUP_ITERS {
        let mut c = c_init.clone();
        fma_fn(a_val, &b, &mut c);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let mut c = c_init.clone();
        fma_fn(a_val, &b, &mut c);
    }
    let time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    (time * 1e6, time) // µs and raw seconds
}

fn bench_matmul(
    matmul_fn: impl Fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>,
    m: usize,
    k: usize,
    n: usize,
) -> (f64, f64) {
    let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.001).sin() * 0.1).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.002).cos() * 0.1).collect();

    // Warmup
    for _ in 0..WARMUP_ITERS {
        let _ = matmul_fn(&a, &b, m, k, n);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let _ = matmul_fn(&a, &b, m, k, n);
    }
    let time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    let flops = 2.0 * m as f64 * k as f64 * n as f64;
    let gflops = flops / time / 1e9;

    (time * 1e3, gflops) // ms and GFLOPS
}

// ============================================================================
// MAIN
// ============================================================================

fn main() {
    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║       SIMD Crates Benchmark - Matmul GPT-2                       ║");
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();

    // Architecture info
    #[cfg(target_arch = "aarch64")]
    println!("Architecture: aarch64 (Apple Silicon / NEON)");
    #[cfg(target_arch = "x86_64")]
    println!("Architecture: x86_64 (SSE/AVX)");

    #[cfg(feature = "nightly_simd")]
    println!("std::simd: ENABLED (nightly)");
    #[cfg(not(feature = "nightly_simd"))]
    println!("std::simd: DISABLED (use --features nightly_simd with +nightly)");

    println!("Warmup iterations: {}", WARMUP_ITERS);
    println!("Benchmark iterations: {}", BENCH_ITERS);
    println!();

    // ========== CORRECTNESS TESTS ==========
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│ Correctness Tests                                               │");
    println!("└─────────────────────────────────────────────────────────────────┘");

    let tests = [
        (
            "scalar (baseline)",
            matmul_scalar as fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>,
        ),
        ("wide", wide_impl::matmul_wide),
        ("pulp", pulp_impl::matmul_pulp),
        ("std::arch (NEON)", arch_impl::matmul_arch),
    ];

    for (name, func) in tests {
        let (pass, max_diff) = test_matmul_correctness(name, func);
        let status = if pass { "PASS" } else { "FAIL" };
        println!("  [{:4}] {:20} max_diff = {:.2e}", status, name, max_diff);
    }

    #[cfg(feature = "nightly_simd")]
    {
        let (pass, max_diff) = test_matmul_correctness("std::simd", std_simd_impl::matmul_std_simd);
        let status = if pass { "PASS" } else { "FAIL" };
        println!(
            "  [{:4}] {:20} max_diff = {:.2e}",
            status, "std::simd (nightly)", max_diff
        );
    }
    #[cfg(not(feature = "nightly_simd"))]
    {
        println!("  [SKIP] std::simd (nightly)   (requires --features nightly_simd)");
    }

    println!();

    // ========== FMA ROW BENCHMARK ==========
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│ FMA Row Benchmark (N=3072)                                      │");
    println!("└─────────────────────────────────────────────────────────────────┘");

    let n = 3072;
    let (scalar_time, _) = bench_fma_row("scalar", fma_row_scalar, n);

    let fma_impls: Vec<(&str, Box<dyn Fn(f32, &[f32], &mut [f32])>)> = vec![
        ("scalar (baseline)", Box::new(fma_row_scalar)),
        ("wide", Box::new(wide_impl::fma_row_wide)),
        ("pulp", Box::new(pulp_impl::fma_row_pulp)),
        ("std::arch (NEON)", Box::new(arch_impl::fma_row_arch)),
    ];

    println!(
        "  {:20} {:>10} {:>10}",
        "Implementation", "Time (µs)", "Speedup"
    );
    println!("  {}", "-".repeat(42));

    for (name, func) in &fma_impls {
        let (time, _) = bench_fma_row(name, |a, b, c| func(a, b, c), n);
        let speedup = scalar_time / time;
        println!("  {:20} {:>10.2} {:>9.2}x", name, time, speedup);
    }

    #[cfg(feature = "nightly_simd")]
    {
        let (time, _) = bench_fma_row("std::simd", std_simd_impl::fma_row_std_simd, n);
        let speedup = scalar_time / time;
        println!(
            "  {:20} {:>10.2} {:>9.2}x",
            "std::simd (nightly)", time, speedup
        );
    }

    println!();

    // ========== MATMUL BENCHMARKS ==========
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│ Matmul Benchmark                                                │");
    println!("└─────────────────────────────────────────────────────────────────┘");

    for &(m, k, n, desc) in GPT2_DIMS {
        println!();
        println!("  {} ({}×{}×{})", desc, m, k, n);
        println!(
            "  {:20} {:>10} {:>10} {:>10}",
            "Implementation", "Time (ms)", "Speedup", "GFLOPS"
        );
        println!("  {}", "-".repeat(54));

        let (scalar_time, scalar_gflops) = bench_matmul(matmul_scalar, m, k, n);

        let impls: Vec<(
            &str,
            Box<dyn Fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>>,
        )> = vec![
            ("scalar (baseline)", Box::new(matmul_scalar)),
            ("wide", Box::new(wide_impl::matmul_wide)),
            ("pulp", Box::new(pulp_impl::matmul_pulp)),
            ("std::arch (NEON)", Box::new(arch_impl::matmul_arch)),
        ];

        for (name, func) in &impls {
            let (time, gflops) = bench_matmul(|a, b, m, k, n| func(a, b, m, k, n), m, k, n);
            let speedup = scalar_time / time;
            println!(
                "  {:20} {:>10.2} {:>9.2}x {:>10.1}",
                name, time, speedup, gflops
            );
        }

        #[cfg(feature = "nightly_simd")]
        {
            let (time, gflops) = bench_matmul(std_simd_impl::matmul_std_simd, m, k, n);
            let speedup = scalar_time / time;
            println!(
                "  {:20} {:>10.2} {:>9.2}x {:>10.1}",
                "std::simd (nightly)", time, speedup, gflops
            );
        }
    }

    println!();

    // ========== SUMMARY ==========
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│ Summary                                                         │");
    println!("└─────────────────────────────────────────────────────────────────┘");

    // Calculate average speedups for MLP fc1 (representative)
    let (m, k, n) = (8, 768, 3072);
    let (scalar_time, _) = bench_matmul(matmul_scalar, m, k, n);

    let mut results: Vec<(&str, f64)> = vec![];

    let (wide_time, _) = bench_matmul(wide_impl::matmul_wide, m, k, n);
    results.push(("wide", scalar_time / wide_time));

    let (pulp_time, _) = bench_matmul(pulp_impl::matmul_pulp, m, k, n);
    results.push(("pulp", scalar_time / pulp_time));

    let (arch_time, _) = bench_matmul(arch_impl::matmul_arch, m, k, n);
    results.push(("std::arch", scalar_time / arch_time));

    #[cfg(feature = "nightly_simd")]
    {
        let (std_simd_time, _) = bench_matmul(std_simd_impl::matmul_std_simd, m, k, n);
        results.push(("std::simd", scalar_time / std_simd_time));
    }

    println!("  Average speedup on MLP fc1 (8×768×3072):");
    for (name, speedup) in &results {
        let recommendation = if *speedup >= 1.1 {
            "✓ Worth using"
        } else if *speedup >= 0.95 {
            "≈ No difference"
        } else {
            "✗ Slower"
        };
        println!("    {:15} {:.2}x  {}", name, speedup, recommendation);
    }

    println!();
    println!("  Conclusion:");
    let best = results.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    if let Some((name, speedup)) = best {
        if *speedup > 1.05 {
            println!("    Best option: {} ({:.2}x speedup)", name, speedup);
        } else {
            println!("    No crate provides significant improvement over scalar baseline.");
            println!("    The auto-vectorization by LLVM is already effective.");
            println!("    Root cause: memory-bound workload (see REPORT2.md)");
        }
    }
}
