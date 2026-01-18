/// Benchmark matmul avec différentes tailles de blocs
/// Usage: cargo run --release --bin bench_matmul
use std::time::Instant;

fn matmul_blocked(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, block: usize) {
    // Reset C
    c.iter_mut().for_each(|x| *x = 0.0);

    for i0 in (0..m).step_by(block) {
        let i_max = (i0 + block).min(m);
        for k0 in (0..k).step_by(block) {
            let k_max = (k0 + block).min(k);
            for j0 in (0..n).step_by(block) {
                let j_max = (j0 + block).min(n);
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

fn bench_block_size(m: usize, k: usize, n: usize, block: usize, iterations: usize) -> f64 {
    let a: Vec<f32> = (0..m * k).map(|i| (i % 100) as f32 * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 100) as f32 * 0.01).collect();
    let mut c: Vec<f32> = vec![0.0; m * n];

    // Warmup
    matmul_blocked(&a, &b, &mut c, m, k, n, block);

    // Benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        matmul_blocked(&a, &b, &mut c, m, k, n, block);
    }
    let elapsed = start.elapsed();

    elapsed.as_secs_f64() / iterations as f64
}

fn main() {
    println!("=== Benchmark matmul: Memory vs Compute bound ===\n");

    // Matrices typiques GPT-2 pendant la génération (seq_len petit)
    let test_cases = [
        ("MLP fc1 (8×768×3072)", 8, 768, 3072),
        ("MLP fc2 (8×3072×768)", 8, 3072, 768),
        ("QKV proj (8×768×2304)", 8, 768, 2304),
        ("LM head (8×768×50257)", 8, 768, 50257),
        // Aussi avec séquence plus longue
        ("MLP fc1 (64×768×3072)", 64, 768, 3072),
        ("MLP fc1 (256×768×3072)", 256, 768, 3072),
    ];

    let block_sizes = [8, 16, 32, 64, 128];

    for (name, m, k, n) in &test_cases {
        println!("--- {} ---", name);

        // Calcul intensité arithmétique
        let flops = 2 * m * k * n;
        let bytes = 4 * (m * k + k * n + m * n);
        let intensity = flops as f64 / bytes as f64;
        println!("  Intensité arithmétique: {:.2} FLOPS/byte", intensity);

        let iterations = if *n > 10000 { 5 } else { 20 };

        let mut results: Vec<(usize, f64)> = Vec::new();
        for &block in &block_sizes {
            let time = bench_block_size(*m, *k, *n, block, iterations);
            let gflops = (flops as f64 / 1e9) / time;
            results.push((block, time));
            println!(
                "  Block {:>3}: {:>8.3} ms  ({:.2} GFLOPS)",
                block,
                time * 1000.0,
                gflops
            );
        }

        // Analyse
        let best = results
            .iter()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        let worst = results
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        let variation = (worst.1 - best.1) / best.1 * 100.0;

        println!(
            "  → Meilleur: block={}, variation: {:.1}%",
            best.0, variation
        );
        if variation > 30.0 {
            println!("  → Forte variation = MEMORY-BOUND (sensible au cache)");
        } else {
            println!("  → Faible variation = plutôt COMPUTE-BOUND");
        }
        println!();
    }

    // Test bande passante mémoire effective
    println!("=== Estimation bande passante mémoire ===\n");
    let m = 8;
    let k = 768;
    let n = 3072;
    let time = bench_block_size(m, k, n, 32, 50);
    let bytes_transferred = 4 * (m * k + k * n + m * n); // approximation
    let bandwidth_gb = (bytes_transferred as f64 / 1e9) / time;
    println!("  Matmul {}×{}×{}: {:.3} ms", m, k, n, time * 1000.0);
    println!(
        "  Bytes transférés (estimation): {:.2} MB",
        bytes_transferred as f64 / 1e6
    );
    println!("  Bande passante effective: {:.2} GB/s", bandwidth_gb);
    println!();
    println!("  (Note: Un Mac M1/M2 a ~100-200 GB/s de bande passante mémoire)");
    println!("  Si la BP effective << BP théorique, on est limité par la latence/cache misses");
}
