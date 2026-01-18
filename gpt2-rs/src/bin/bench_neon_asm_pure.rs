//! Benchmark NEON Assembly pur pour matmul par blocs 128×128
//!
//! Compare l'assembleur NEON inline (sans intrinsics) vs le code scalaire auto-vectorisé.
//! Ce fichier utilise uniquement l'assembleur inline via std::arch::asm.
//!
//! Usage: cargo run --release --bin bench_neon_asm_pure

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
// NEON ASSEMBLY PUR - Kernel FMA row
// ============================================================================

/// FMA row en assembleur NEON pur: c[0..n] += a_val * b[0..n]
/// Traite 32 floats par itération (8 registres NEON) avec ldp/stp
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn fma_row_asm_pure(a_val: f32, b: *const f32, c: *mut f32, n: usize) {
    let chunks_32 = n / 32;
    let remainder = n % 32;

    if chunks_32 > 0 {
        asm!(
            // Charger a_val dans un registre vectoriel v0 (broadcast)
            "dup v0.4s, {a_val:v}.s[0]",

            // Boucle sur les chunks de 32 éléments
            "2:",
            // Charger 8 vecteurs depuis b (32 floats = 128 bytes)
            "ldp q1, q2, [{b_ptr}]",
            "ldp q3, q4, [{b_ptr}, #32]",
            "ldp q5, q6, [{b_ptr}, #64]",
            "ldp q7, q8, [{b_ptr}, #96]",

            // Charger 8 vecteurs depuis c
            "ldp q9, q10, [{c_ptr}]",
            "ldp q11, q12, [{c_ptr}, #32]",
            "ldp q13, q14, [{c_ptr}, #64]",
            "ldp q15, q16, [{c_ptr}, #96]",

            // FMA: c += a * b (8 opérations parallèles)
            "fmla v9.4s, v1.4s, v0.4s",
            "fmla v10.4s, v2.4s, v0.4s",
            "fmla v11.4s, v3.4s, v0.4s",
            "fmla v12.4s, v4.4s, v0.4s",
            "fmla v13.4s, v5.4s, v0.4s",
            "fmla v14.4s, v6.4s, v0.4s",
            "fmla v15.4s, v7.4s, v0.4s",
            "fmla v16.4s, v8.4s, v0.4s",

            // Stocker les résultats
            "stp q9, q10, [{c_ptr}]",
            "stp q11, q12, [{c_ptr}, #32]",
            "stp q13, q14, [{c_ptr}, #64]",
            "stp q15, q16, [{c_ptr}, #96]",

            // Avancer les pointeurs
            "add {b_ptr}, {b_ptr}, #128",
            "add {c_ptr}, {c_ptr}, #128",

            // Décrémenter le compteur et boucler
            "subs {count}, {count}, #1",
            "b.ne 2b",

            a_val = in(vreg) a_val,
            b_ptr = inout(reg) b => _,
            c_ptr = inout(reg) c => _,
            count = inout(reg) chunks_32 => _,
            // Registres modifiés
            lateout("v0") _, lateout("v1") _, lateout("v2") _, lateout("v3") _,
            lateout("v4") _, lateout("v5") _, lateout("v6") _, lateout("v7") _,
            lateout("v8") _, lateout("v9") _, lateout("v10") _, lateout("v11") _,
            lateout("v12") _, lateout("v13") _, lateout("v14") _, lateout("v15") _,
            lateout("v16") _,
        );
    }

    // Gérer le reste (0-31 éléments) avec du code scalaire optimisé
    if remainder > 0 {
        let b_rem = b.add(chunks_32 * 32);
        let c_rem = c.add(chunks_32 * 32);

        // Traiter le reste avec scalaire pour simplifier
        for j in 0..remainder {
            unsafe {
                *c_rem.add(j) += a_val * *b_rem.add(j);
            }
        }
    }
}

// ============================================================================
// NEON ASSEMBLY PUR - Kernel FMA row avec prefetch
// ============================================================================

/// FMA row en assembleur NEON pur avec prefetch: c[0..n] += a_val * b[0..n]
/// Ajoute des instructions prefetch pour améliorer la localité cache
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn fma_row_asm_prefetch(a_val: f32, b: *const f32, c: *mut f32, n: usize) {
    let chunks_32 = n / 32;
    let remainder = n % 32;

    if chunks_32 > 0 {
        asm!(
            // Charger a_val dans v0
            "dup v0.4s, {a_val:v}.s[0]",

            // Préfetcher les premières lignes de cache
            "prfm pldl1keep, [{b_ptr}, #256]",
            "prfm pldl1keep, [{c_ptr}, #256]",

            "2:",
            // Préfetcher les lignes suivantes (anticipation)
            "prfm pldl1keep, [{b_ptr}, #384]",
            "prfm pldl1keep, [{c_ptr}, #384]",

            // Charger 8 vecteurs depuis b
            "ldp q1, q2, [{b_ptr}]",
            "ldp q3, q4, [{b_ptr}, #32]",
            "ldp q5, q6, [{b_ptr}, #64]",
            "ldp q7, q8, [{b_ptr}, #96]",

            // Charger 8 vecteurs depuis c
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

            // Stocker les résultats
            "stp q9, q10, [{c_ptr}]",
            "stp q11, q12, [{c_ptr}, #32]",
            "stp q13, q14, [{c_ptr}, #64]",
            "stp q15, q16, [{c_ptr}, #96]",

            // Avancer les pointeurs
            "add {b_ptr}, {b_ptr}, #128",
            "add {c_ptr}, {c_ptr}, #128",

            // Décrémenter et boucler
            "subs {count}, {count}, #1",
            "b.ne 2b",

            a_val = in(vreg) a_val,
            b_ptr = inout(reg) b => _,
            c_ptr = inout(reg) c => _,
            count = inout(reg) chunks_32 => _,
            lateout("v0") _, lateout("v1") _, lateout("v2") _, lateout("v3") _,
            lateout("v4") _, lateout("v5") _, lateout("v6") _, lateout("v7") _,
            lateout("v8") _, lateout("v9") _, lateout("v10") _, lateout("v11") _,
            lateout("v12") _, lateout("v13") _, lateout("v14") _, lateout("v15") _,
            lateout("v16") _,
        );
    }

    // Gérer le reste (même code que la version sans prefetch)
    if remainder > 0 {
        let b_rem = b.add(chunks_32 * 32);
        let c_rem = c.add(chunks_32 * 32);

        // Traiter le reste avec scalaire
        for j in 0..remainder {
            unsafe {
                *c_rem.add(j) += a_val * *b_rem.add(j);
            }
        }
    }
}

// ============================================================================
// MATMUL AVEC ASSEMBLY NEON PUR
// ============================================================================

#[cfg(target_arch = "aarch64")]
fn matmul_neon_asm_pure(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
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
                        let b_base = unsafe { b.as_ptr().add(kk * n + j0) };
                        let c_base = unsafe { c.as_mut_ptr().add(i * n + j0) };

                        unsafe {
                            fma_row_asm_pure(a_val, b_base, c_base, j_len);
                        }
                    }
                }
            }
        }
    }
}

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
                        let b_base = unsafe { b.as_ptr().add(kk * n + j0) };
                        let c_base = unsafe { c.as_mut_ptr().add(i * n + j0) };

                        unsafe {
                            fma_row_asm_prefetch(a_val, b_base, c_base, j_len);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// UTILITAIRES
// ============================================================================

fn init_matrices(m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; m * k];
    let mut b = vec![0.0f32; k * n];
    let mut c = vec![0.0f32; m * n];

    // Initialiser avec des valeurs aléatoires
    for i in 0..m * k {
        a[i] = (i as f32 * 0.123).sin();
    }
    for i in 0..k * n {
        b[i] = (i as f32 * 0.456).cos();
    }

    (a, b, c)
}

fn verify_correctness(
    name: &str,
    _a: &[f32],
    _b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    reference: &[f32],
    test: &[f32],
) {
    let mut max_diff = 0.0f32;
    let mut diff_count = 0;

    for i in 0..m * n {
        let diff = (reference[i] - test[i]).abs();
        if diff > 1e-5 {
            diff_count += 1;
        }
        max_diff = max_diff.max(diff);
    }

    println!(
        "{}: max_diff={:.2e}, diff_count={}/{}",
        name,
        max_diff,
        diff_count,
        m * n
    );

    if max_diff > 1e-3 {
        eprintln!("WARNING: Large numerical difference in {}", name);
    }
}

// ============================================================================
// BENCHMARKS
// ============================================================================

fn benchmark_matmul(
    _name: &str,
    matmul_fn: impl Fn(&[f32], &[f32], &mut [f32], usize, usize, usize),
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> f64 {
    // Warmup
    for _ in 0..WARMUP_ITERS {
        let c = vec![0.0f32; m * n];
        matmul_fn(a, b, &mut c.clone(), m, k, n);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..BENCH_ITERS {
        let mut c = vec![0.0f32; m * n];
        matmul_fn(a, b, &mut c, m, k, n);
    }
    let elapsed = start.elapsed();

    elapsed.as_secs_f64() * 1000.0 / BENCH_ITERS as f64
}

// ============================================================================
// MAIN
// ============================================================================

fn main() {
    println!("=== NEON Assembly Pure Benchmark ===");
    println!("Architecture: aarch64 (Apple Silicon)");
    println!("SIMD: NEON (128-bit) - Pure assembly inline");
    println!("Block size: {}", BLOCK);
    println!(
        "Warmup: {} iters, Benchmark: {} iters",
        WARMUP_ITERS, BENCH_ITERS
    );
    println!();

    println!("--- Correctness Tests ---");

    // Test de correction sur une petite matrice
    let (a_test, b_test, mut c_ref) = init_matrices(4, 4, 4);
    let mut c_test = c_ref.clone();

    matmul_scalar(&a_test, &b_test, &mut c_ref, 4, 4, 4);

    #[cfg(target_arch = "aarch64")]
    {
        matmul_neon_asm_pure(&a_test, &b_test, &mut c_test, 4, 4, 4);
        verify_correctness("NEON ASM Pure", &a_test, &b_test, 4, 4, 4, &c_ref, &c_test);

        c_test.copy_from_slice(&c_ref);
        matmul_neon_asm_prefetch(&a_test, &b_test, &mut c_test, 4, 4, 4);
        verify_correctness(
            "NEON ASM Prefetch",
            &a_test,
            &b_test,
            4,
            4,
            4,
            &c_ref,
            &c_test,
        );
    }

    println!();
    println!("--- Performance Benchmarks ---");

    println!(
        "{:<15} {:<12} {:<12} {:<8} {:<8}",
        "Matmul", "Scalar", "ASM Pure", "Speedup", "GFLOPS"
    );
    println!("{}", "-".repeat(70));

    #[cfg(target_arch = "aarch64")]
    for &(m, k, n, name) in GPT2_DIMS {
        let (a, b, _) = init_matrices(m, k, n);

        let time_scalar = benchmark_matmul("scalar", matmul_scalar, &a, &b, m, k, n);
        let time_asm = benchmark_matmul("asm_pure", matmul_neon_asm_pure, &a, &b, m, k, n);
        let time_prefetch =
            benchmark_matmul("asm_prefetch", matmul_neon_asm_prefetch, &a, &b, m, k, n);

        let speedup_asm = time_scalar / time_asm;
        let speedup_prefetch = time_scalar / time_prefetch;

        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let _gflops_scalar = flops / (time_scalar * 1e6);
        let gflops_asm = flops / (time_asm * 1e6);
        let gflops_prefetch = flops / (time_prefetch * 1e6);

        println!(
            "{:<15} {:<8.2}ms  {:<8.2}ms  {:<8.2}x  {:<8.1}",
            name, time_scalar, time_asm, speedup_asm, gflops_asm
        );
        println!(
            "{:<15} {:<8}      {:<8.2}ms  {:<8.2}x  {:<8.1}",
            "", "", time_prefetch, speedup_prefetch, gflops_prefetch
        );
        println!();
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark requires aarch64 (Apple Silicon) architecture");
    }
}
