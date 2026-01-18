//! Benchmark NEON Assembly pour matmul par blocs 128×128
//!
//! Compare l'assembleur NEON écrit à la main vs le code scalaire auto-vectorisé.
//!
//! Usage: cargo run --release --bin bench_neon_asm

#![cfg(target_arch = "aarch64")]

use std::arch::asm;
use std::time::Instant;

// ============================================================================
// CONFIGURATION
// ============================================================================

const WARMUP_ITERS: usize = 5;
const BENCH_ITERS: usize = 20;
const BLOCK: usize = 128;

// Dimensions GPT-2
const GPT2_DIMS: &[(usize, usize, usize, &str)] = &[
    (8, 768, 2304, "QKV proj"),
    (8, 768, 768, "Attn out"),
    (8, 768, 3072, "MLP fc1"),
    (8, 3072, 768, "MLP fc2"),
    (8, 768, 50257, "LM head"),
];

// ============================================================================
// SCALAR BASELINE (auto-vectorized)
// ============================================================================

fn matmul_scalar(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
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
}

// ============================================================================
// NEON INTRINSICS (pour comparaison)
// ============================================================================

#[cfg(target_arch = "aarch64")]
fn matmul_neon_intrinsics(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::aarch64::*;

    for i0 in (0..m).step_by(BLOCK) {
        let i_max = (i0 + BLOCK).min(m);
        for k0 in (0..k).step_by(BLOCK) {
            let k_max = (k0 + BLOCK).min(k);
            for j0 in (0..n).step_by(BLOCK) {
                let j_max = (j0 + BLOCK).min(n);
                let j_len = j_max - j0;

                for i in i0..i_max {
                    for kk in k0..k_max {
                        let a_val = unsafe { *a.get_unchecked(i * k + kk) };
                        let b_base = kk * n + j0;
                        let c_base = i * n + j0;

                        unsafe {
                            let a_vec = vdupq_n_f32(a_val);

                            // Process 16 elements per iteration (4 NEON vectors)
                            let mut j = 0;
                            while j + 16 <= j_len {
                                let b_ptr = b.as_ptr().add(b_base + j);
                                let c_ptr = c.as_mut_ptr().add(c_base + j);

                                // Load 4 vectors of 4 floats each
                                let b0 = vld1q_f32(b_ptr);
                                let b1 = vld1q_f32(b_ptr.add(4));
                                let b2 = vld1q_f32(b_ptr.add(8));
                                let b3 = vld1q_f32(b_ptr.add(12));

                                let c0 = vld1q_f32(c_ptr);
                                let c1 = vld1q_f32(c_ptr.add(4));
                                let c2 = vld1q_f32(c_ptr.add(8));
                                let c3 = vld1q_f32(c_ptr.add(12));

                                // FMA: c += a * b
                                let r0 = vfmaq_f32(c0, a_vec, b0);
                                let r1 = vfmaq_f32(c1, a_vec, b1);
                                let r2 = vfmaq_f32(c2, a_vec, b2);
                                let r3 = vfmaq_f32(c3, a_vec, b3);

                                // Store
                                vst1q_f32(c_ptr, r0);
                                vst1q_f32(c_ptr.add(4), r1);
                                vst1q_f32(c_ptr.add(8), r2);
                                vst1q_f32(c_ptr.add(12), r3);

                                j += 16;
                            }

                            // Process 4 elements
                            while j + 4 <= j_len {
                                let b_ptr = b.as_ptr().add(b_base + j);
                                let c_ptr = c.as_mut_ptr().add(c_base + j);

                                let b_vec = vld1q_f32(b_ptr);
                                let c_vec = vld1q_f32(c_ptr);
                                let result = vfmaq_f32(c_vec, a_vec, b_vec);
                                vst1q_f32(c_ptr, result);

                                j += 4;
                            }

                            // Cleanup
                            while j < j_len {
                                *c.get_unchecked_mut(c_base + j) +=
                                    a_val * *b.get_unchecked(b_base + j);
                                j += 1;
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// NEON ASSEMBLY - Kernel pour une ligne (FMA row)
// ============================================================================

/// FMA row en assembleur NEON: c[0..n] += a_val * b[0..n]
/// Traite 32 floats par itération (8 registres NEON)
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn fma_row_asm(a_val: f32, b: *const f32, c: *mut f32, n: usize) {
    let chunks_32 = n / 32;
    let remainder = n % 32;

    if chunks_32 > 0 {
        asm!(
            // Broadcast a_val to v0 (scalar is already in a vreg, use dup with lane)
            "dup v0.4s, {a_val:v}.s[0]",

            // Loop over 32-element chunks
            "2:",
            // Load 8 vectors from b (32 floats)
            "ldp q1, q2, [{b_ptr}]",
            "ldp q3, q4, [{b_ptr}, #32]",
            "ldp q5, q6, [{b_ptr}, #64]",
            "ldp q7, q8, [{b_ptr}, #96]",

            // Load 8 vectors from c
            "ldp q9, q10, [{c_ptr}]",
            "ldp q11, q12, [{c_ptr}, #32]",
            "ldp q13, q14, [{c_ptr}, #64]",
            "ldp q15, q16, [{c_ptr}, #96]",

            // FMA: c += a * b
            "fmla v9.4s, v1.4s, v0.4s",
            "fmla v10.4s, v2.4s, v0.4s",
            "fmla v11.4s, v3.4s, v0.4s",
            "fmla v12.4s, v4.4s, v0.4s",
            "fmla v13.4s, v5.4s, v0.4s",
            "fmla v14.4s, v6.4s, v0.4s",
            "fmla v15.4s, v7.4s, v0.4s",
            "fmla v16.4s, v8.4s, v0.4s",

            // Store results
            "stp q9, q10, [{c_ptr}]",
            "stp q11, q12, [{c_ptr}, #32]",
            "stp q13, q14, [{c_ptr}, #64]",
            "stp q15, q16, [{c_ptr}, #96]",

            // Advance pointers
            "add {b_ptr}, {b_ptr}, #128",
            "add {c_ptr}, {c_ptr}, #128",

            // Decrement counter and loop
            "subs {count}, {count}, #1",
            "b.ne 2b",

            a_val = in(vreg) a_val,
            b_ptr = inout(reg) b => _,
            c_ptr = inout(reg) c => _,
            count = inout(reg) chunks_32 => _,
            // Clobbered registers
            out("v0") _,
            out("v1") _, out("v2") _, out("v3") _, out("v4") _,
            out("v5") _, out("v6") _, out("v7") _, out("v8") _,
            out("v9") _, out("v10") _, out("v11") _, out("v12") _,
            out("v13") _, out("v14") _, out("v15") _, out("v16") _,
            options(nostack),
        );
    }

    // Handle remainder with intrinsics
    if remainder > 0 {
        use std::arch::aarch64::*;
        let b_ptr = b.add(chunks_32 * 32);
        let c_ptr = c.add(chunks_32 * 32);
        let a_vec = vdupq_n_f32(a_val);

        let mut j = 0;
        while j + 4 <= remainder {
            let b_vec = vld1q_f32(b_ptr.add(j));
            let c_vec = vld1q_f32(c_ptr.add(j));
            let result = vfmaq_f32(c_vec, a_vec, b_vec);
            vst1q_f32(c_ptr.add(j), result);
            j += 4;
        }
        while j < remainder {
            *c_ptr.add(j) += a_val * *b_ptr.add(j);
            j += 1;
        }
    }
}

/// Matmul avec kernel assembleur NEON
#[cfg(target_arch = "aarch64")]
fn matmul_neon_asm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i0 in (0..m).step_by(BLOCK) {
        let i_max = (i0 + BLOCK).min(m);
        for k0 in (0..k).step_by(BLOCK) {
            let k_max = (k0 + BLOCK).min(k);
            for j0 in (0..n).step_by(BLOCK) {
                let j_max = (j0 + BLOCK).min(n);
                let j_len = j_max - j0;

                for i in i0..i_max {
                    for kk in k0..k_max {
                        let a_val = unsafe { *a.get_unchecked(i * k + kk) };
                        let b_ptr = unsafe { b.as_ptr().add(kk * n + j0) };
                        let c_ptr = unsafe { c.as_mut_ptr().add(i * n + j0) };

                        unsafe {
                            fma_row_asm(a_val, b_ptr, c_ptr, j_len);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// NEON ASM avec prefetch
// ============================================================================

/// FMA row avec prefetch des prochains blocs
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn fma_row_asm_prefetch(
    a_val: f32,
    b: *const f32,
    c: *mut f32,
    n: usize,
    b_next: *const f32,
) {
    let chunks_32 = n / 32;
    let remainder = n % 32;

    if chunks_32 > 0 {
        asm!(
            // Broadcast a_val to v0
            "dup v0.4s, {a_val:v}.s[0]",

            // Loop over 32-element chunks
            "2:",
            // Prefetch next row of B
            "prfm pldl1keep, [{b_next}]",
            "prfm pldl1keep, [{b_next}, #64]",

            // Load 8 vectors from b (32 floats)
            "ldp q1, q2, [{b_ptr}]",
            "ldp q3, q4, [{b_ptr}, #32]",
            "ldp q5, q6, [{b_ptr}, #64]",
            "ldp q7, q8, [{b_ptr}, #96]",

            // Load 8 vectors from c
            "ldp q9, q10, [{c_ptr}]",
            "ldp q11, q12, [{c_ptr}, #32]",
            "ldp q13, q14, [{c_ptr}, #64]",
            "ldp q15, q16, [{c_ptr}, #96]",

            // FMA: c += a * b
            "fmla v9.4s, v1.4s, v0.4s",
            "fmla v10.4s, v2.4s, v0.4s",
            "fmla v11.4s, v3.4s, v0.4s",
            "fmla v12.4s, v4.4s, v0.4s",
            "fmla v13.4s, v5.4s, v0.4s",
            "fmla v14.4s, v6.4s, v0.4s",
            "fmla v15.4s, v7.4s, v0.4s",
            "fmla v16.4s, v8.4s, v0.4s",

            // Store results
            "stp q9, q10, [{c_ptr}]",
            "stp q11, q12, [{c_ptr}, #32]",
            "stp q13, q14, [{c_ptr}, #64]",
            "stp q15, q16, [{c_ptr}, #96]",

            // Advance pointers
            "add {b_ptr}, {b_ptr}, #128",
            "add {c_ptr}, {c_ptr}, #128",
            "add {b_next}, {b_next}, #128",

            // Decrement counter and loop
            "subs {count}, {count}, #1",
            "b.ne 2b",

            a_val = in(vreg) a_val,
            b_ptr = inout(reg) b => _,
            c_ptr = inout(reg) c => _,
            b_next = inout(reg) b_next => _,
            count = inout(reg) chunks_32 => _,
            out("v0") _,
            out("v1") _, out("v2") _, out("v3") _, out("v4") _,
            out("v5") _, out("v6") _, out("v7") _, out("v8") _,
            out("v9") _, out("v10") _, out("v11") _, out("v12") _,
            out("v13") _, out("v14") _, out("v15") _, out("v16") _,
            options(nostack),
        );
    }

    // Handle remainder
    if remainder > 0 {
        use std::arch::aarch64::*;
        let b_ptr = b.add(chunks_32 * 32);
        let c_ptr = c.add(chunks_32 * 32);
        let a_vec = vdupq_n_f32(a_val);

        let mut j = 0;
        while j + 4 <= remainder {
            let b_vec = vld1q_f32(b_ptr.add(j));
            let c_vec = vld1q_f32(c_ptr.add(j));
            let result = vfmaq_f32(c_vec, a_vec, b_vec);
            vst1q_f32(c_ptr.add(j), result);
            j += 4;
        }
        while j < remainder {
            *c_ptr.add(j) += a_val * *b_ptr.add(j);
            j += 1;
        }
    }
}

/// Matmul avec kernel assembleur NEON + prefetch
#[cfg(target_arch = "aarch64")]
fn matmul_neon_asm_prefetch(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i0 in (0..m).step_by(BLOCK) {
        let i_max = (i0 + BLOCK).min(m);
        for k0 in (0..k).step_by(BLOCK) {
            let k_max = (k0 + BLOCK).min(k);
            for j0 in (0..n).step_by(BLOCK) {
                let j_max = (j0 + BLOCK).min(n);
                let j_len = j_max - j0;

                for i in i0..i_max {
                    for kk in k0..k_max {
                        let a_val = unsafe { *a.get_unchecked(i * k + kk) };
                        let b_ptr = unsafe { b.as_ptr().add(kk * n + j0) };
                        let c_ptr = unsafe { c.as_mut_ptr().add(i * n + j0) };

                        // Prefetch next k row
                        let b_next = if kk + 1 < k_max {
                            unsafe { b.as_ptr().add((kk + 1) * n + j0) }
                        } else {
                            b_ptr
                        };

                        unsafe {
                            fma_row_asm_prefetch(a_val, b_ptr, c_ptr, j_len, b_next);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// BENCHMARK
// ============================================================================

fn bench_matmul<F>(name: &str, matmul_fn: F, m: usize, k: usize, n: usize) -> (f64, f64)
where
    F: Fn(&[f32], &[f32], &mut [f32], usize, usize, usize),
{
    let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.001).sin() * 0.1).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.002).cos() * 0.1).collect();
    let mut c = vec![0.0f32; m * n];

    // Warmup
    for _ in 0..WARMUP_ITERS {
        c.fill(0.0);
        matmul_fn(&a, &b, &mut c, m, k, n);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        c.fill(0.0);
        matmul_fn(&a, &b, &mut c, m, k, n);
    }
    let time = start.elapsed().as_secs_f64() / BENCH_ITERS as f64;

    let flops = 2.0 * m as f64 * k as f64 * n as f64;
    let gflops = flops / time / 1e9;

    (time * 1e3, gflops)
}

fn test_correctness<F>(name: &str, matmul_fn: F, m: usize, k: usize, n: usize) -> (bool, f32)
where
    F: Fn(&[f32], &[f32], &mut [f32], usize, usize, usize),
{
    let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.001).sin() * 0.1).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.002).cos() * 0.1).collect();

    let mut c_ref = vec![0.0f32; m * n];
    let mut c_test = vec![0.0f32; m * n];

    matmul_scalar(&a, &b, &mut c_ref, m, k, n);
    matmul_fn(&a, &b, &mut c_test, m, k, n);

    let mut max_diff: f32 = 0.0;
    for i in 0..m * n {
        let diff = (c_ref[i] - c_test[i]).abs();
        max_diff = max_diff.max(diff);
    }

    (max_diff < 1e-4, max_diff)
}

// ============================================================================
// MAIN
// ============================================================================

fn main() {
    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║       NEON Assembly Benchmark - Matmul GPT-2                     ║");
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();
    println!("Architecture: aarch64 (Apple Silicon / NEON)");
    println!("Block size: {}×{}", BLOCK, BLOCK);
    println!("Warmup: {} iterations", WARMUP_ITERS);
    println!("Benchmark: {} iterations", BENCH_ITERS);
    println!();

    // Correctness tests
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│ Correctness Tests                                               │");
    println!("└─────────────────────────────────────────────────────────────────┘");

    let (m, k, n) = (8, 768, 3072);

    let (pass, diff) = test_correctness("scalar", matmul_scalar, m, k, n);
    println!(
        "  [{:4}] scalar (baseline)    max_diff = {:.2e}",
        if pass { "PASS" } else { "FAIL" },
        diff
    );

    let (pass, diff) = test_correctness("neon intrinsics", matmul_neon_intrinsics, m, k, n);
    println!(
        "  [{:4}] neon intrinsics      max_diff = {:.2e}",
        if pass { "PASS" } else { "FAIL" },
        diff
    );

    let (pass, diff) = test_correctness("neon asm", matmul_neon_asm, m, k, n);
    println!(
        "  [{:4}] neon asm             max_diff = {:.2e}",
        if pass { "PASS" } else { "FAIL" },
        diff
    );

    let (pass, diff) = test_correctness("neon asm+prefetch", matmul_neon_asm_prefetch, m, k, n);
    println!(
        "  [{:4}] neon asm+prefetch    max_diff = {:.2e}",
        if pass { "PASS" } else { "FAIL" },
        diff
    );

    println!();

    // Benchmarks
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│ Matmul Benchmark                                                │");
    println!("└─────────────────────────────────────────────────────────────────┘");

    for &(m, k, n, desc) in GPT2_DIMS {
        println!();
        println!("  {} ({}×{}×{})", desc, m, k, n);
        println!(
            "  {:22} {:>10} {:>10} {:>10}",
            "Implementation", "Time (ms)", "Speedup", "GFLOPS"
        );
        println!("  {}", "-".repeat(56));

        let (scalar_time, scalar_gflops) = bench_matmul("scalar", matmul_scalar, m, k, n);
        println!(
            "  {:22} {:>10.2} {:>10.2}x {:>10.1}",
            "scalar (baseline)", scalar_time, 1.0, scalar_gflops
        );

        let (time, gflops) = bench_matmul("neon intrinsics", matmul_neon_intrinsics, m, k, n);
        let speedup = scalar_time / time;
        println!(
            "  {:22} {:>10.2} {:>10.2}x {:>10.1}",
            "neon intrinsics", time, speedup, gflops
        );

        let (time, gflops) = bench_matmul("neon asm", matmul_neon_asm, m, k, n);
        let speedup = scalar_time / time;
        println!(
            "  {:22} {:>10.2} {:>10.2}x {:>10.1}",
            "neon asm", time, speedup, gflops
        );

        let (time, gflops) = bench_matmul("neon asm+prefetch", matmul_neon_asm_prefetch, m, k, n);
        let speedup = scalar_time / time;
        println!(
            "  {:22} {:>10.2} {:>10.2}x {:>10.1}",
            "neon asm+prefetch", time, speedup, gflops
        );
    }

    println!();

    // Summary
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│ Summary (MLP fc1: 8×768×3072)                                   │");
    println!("└─────────────────────────────────────────────────────────────────┘");

    let (m, k, n) = (8, 768, 3072);
    let (scalar_time, _) = bench_matmul("scalar", matmul_scalar, m, k, n);

    let results = [
        (
            "neon intrinsics",
            bench_matmul("neon intrinsics", matmul_neon_intrinsics, m, k, n),
        ),
        (
            "neon asm",
            bench_matmul("neon asm", matmul_neon_asm, m, k, n),
        ),
        (
            "neon asm+prefetch",
            bench_matmul("neon asm+prefetch", matmul_neon_asm_prefetch, m, k, n),
        ),
    ];

    for (name, (time, _)) in &results {
        let speedup = scalar_time / *time;
        let verdict = if speedup >= 1.1 {
            "✓ Faster"
        } else if speedup >= 0.95 {
            "≈ Same"
        } else {
            "✗ Slower"
        };
        println!("  {:22} {:.2}x  {}", name, speedup, verdict);
    }

    println!();
    println!("  Note: Si aucune version ASM ne bat le scalaire, c'est que LLVM");
    println!("  auto-vectorise déjà très efficacement et le goulot est memory-bound.");
}
