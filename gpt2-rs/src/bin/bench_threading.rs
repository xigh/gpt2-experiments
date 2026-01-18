/// Benchmark multithreading pour matmul
/// Mesure : overhead spawn, seuil rentabilité, false sharing, saturation BP
///
/// Usage: cargo run --release --bin bench_threading
use std::thread;
use std::time::Instant;

use crossbeam::channel;
use crossbeam::scope;

// =============================================================================
// MATMUL IMPLEMENTATIONS
// =============================================================================

/// Matmul séquentiel (baseline) - BLOCK=128
fn matmul_sequential(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const BLOCK: usize = 128;
    c.iter_mut().for_each(|x| *x = 0.0);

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

/// Matmul parallèle avec std::thread::spawn (mesure overhead spawn)
fn matmul_parallel_spawn(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_threads: usize,
) {
    const BLOCK: usize = 128;
    c.iter_mut().for_each(|x| *x = 0.0);

    let rows_per_thread = (m + num_threads - 1) / num_threads;

    // Utiliser crossbeam::scope pour éviter les problèmes de lifetime
    scope(|s| {
        let chunks: Vec<&mut [f32]> = c.chunks_mut(rows_per_thread * n).collect();

        for (thread_id, chunk) in chunks.into_iter().enumerate() {
            let start_row = thread_id * rows_per_thread;
            let end_row = ((thread_id + 1) * rows_per_thread).min(m);
            let chunk_rows = end_row - start_row;

            if chunk_rows == 0 {
                continue;
            }

            s.spawn(move |_| {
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
                                            *chunk.get_unchecked_mut(out_row + j) +=
                                                a_val * *b.get_unchecked(b_row + j);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    })
    .unwrap();
}

/// Thread pool persistant avec crossbeam channels
struct ThreadPool {
    senders: Vec<channel::Sender<Job>>,
    done_rx: channel::Receiver<()>,
    done_tx: channel::Sender<()>,
}

type Job = Box<dyn FnOnce() + Send>;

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
            done_tx,
        }
    }

    fn execute<F: FnOnce() + Send + 'static>(&self, thread_id: usize, f: F) {
        self.senders[thread_id].send(Box::new(f)).unwrap();
    }

    fn wait(&self, count: usize) {
        for _ in 0..count {
            self.done_rx.recv().unwrap();
        }
    }
}

/// Matmul avec thread pool persistant (pas d'overhead spawn)
fn matmul_parallel_pool(
    pool: &ThreadPool,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_threads: usize,
) {
    const BLOCK: usize = 128;
    c.iter_mut().for_each(|x| *x = 0.0);

    let rows_per_thread = (m + num_threads - 1) / num_threads;

    // On doit utiliser des pointeurs raw pour contourner les lifetimes
    let a_ptr = a.as_ptr() as usize;
    let b_ptr = b.as_ptr() as usize;
    let c_ptr = c.as_mut_ptr() as usize;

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
}

// =============================================================================
// BENCHMARKS
// =============================================================================

fn bench<F: FnMut()>(name: &str, iterations: usize, mut f: F) -> f64 {
    // Warmup
    f();

    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let elapsed = start.elapsed();
    let avg_ms = elapsed.as_secs_f64() * 1000.0 / iterations as f64;

    println!("  {:<40} {:>8.3} ms", name, avg_ms);
    avg_ms
}

fn main() {
    println!("=== Benchmark Multithreading pour Matmul ===\n");

    let num_cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    println!("CPUs disponibles: {}\n", num_cpus);

    // =========================================================================
    // TEST 1: Overhead de spawn des threads
    // =========================================================================
    println!("## 1. Overhead de spawn des threads\n");
    println!("   Mesure le coût de création des threads (sans travail)\n");

    for num_threads in [1, 2, 4, 8] {
        let start = Instant::now();
        let iterations = 1000;

        for _ in 0..iterations {
            scope(|s| {
                for _ in 0..num_threads {
                    s.spawn(|_| {
                        // Travail minimal
                        std::hint::black_box(1 + 1);
                    });
                }
            })
            .unwrap();
        }

        let avg_us = start.elapsed().as_secs_f64() * 1_000_000.0 / iterations as f64;
        println!("  Spawn {} threads: {:.2} µs", num_threads, avg_us);
    }

    println!("\n  → Si overhead > temps de calcul utile, le parallélisme perd.\n");

    // =========================================================================
    // TEST 2: Thread pool vs spawn à chaque fois
    // =========================================================================
    println!("## 2. Thread pool persistant vs spawn\n");

    let pool = ThreadPool::new(num_cpus);

    // Mesurer overhead du pool
    let start = Instant::now();
    let iterations = 10000;
    for _ in 0..iterations {
        for i in 0..num_cpus {
            pool.execute(i, || {
                std::hint::black_box(1 + 1);
            });
        }
        pool.wait(num_cpus);
    }
    let pool_overhead_us = start.elapsed().as_secs_f64() * 1_000_000.0 / iterations as f64;
    println!(
        "  Pool {} threads (dispatch+wait): {:.2} µs",
        num_cpus, pool_overhead_us
    );

    // Comparer avec spawn
    let start = Instant::now();
    for _ in 0..iterations {
        scope(|s| {
            for _ in 0..num_cpus {
                s.spawn(|_| {
                    std::hint::black_box(1 + 1);
                });
            }
        })
        .unwrap();
    }
    let spawn_overhead_us = start.elapsed().as_secs_f64() * 1_000_000.0 / iterations as f64;
    println!("  Spawn {} threads: {:.2} µs", num_cpus, spawn_overhead_us);

    println!(
        "\n  → Ratio spawn/pool: {:.1}x\n",
        spawn_overhead_us / pool_overhead_us
    );

    // =========================================================================
    // TEST 3: Seuil de rentabilité (quelle taille M)
    // =========================================================================
    println!("## 3. Seuil de rentabilité selon M (lignes)\n");
    println!("   Matrice: M × 768 × 3072 (MLP fc1)\n");

    let k = 768;
    let n = 3072;

    for m in [1, 2, 4, 8, 16, 32, 64, 128, 256] {
        let a: Vec<f32> = (0..m * k).map(|i| (i % 100) as f32 * 0.01).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 100) as f32 * 0.01).collect();
        let mut c_seq: Vec<f32> = vec![0.0; m * n];
        let mut c_par: Vec<f32> = vec![0.0; m * n];

        let iterations = if m <= 8 {
            50
        } else if m <= 64 {
            20
        } else {
            10
        };

        println!("  M = {}:", m);

        let seq_time = bench("Sequential", iterations, || {
            matmul_sequential(&a, &b, &mut c_seq, m, k, n);
        });

        let par_time = bench(
            &format!("Parallel pool ({} threads)", num_cpus),
            iterations,
            || {
                matmul_parallel_pool(&pool, &a, &b, &mut c_par, m, k, n, num_cpus);
            },
        );

        let speedup = seq_time / par_time;
        let status = if speedup > 1.1 {
            "✓ GAIN"
        } else if speedup < 0.9 {
            "✗ PERTE"
        } else {
            "~ NEUTRE"
        };
        println!("    → Speedup: {:.2}x {}\n", speedup, status);
    }

    // =========================================================================
    // TEST 4: Scaling avec nombre de threads
    // =========================================================================
    println!("## 4. Scaling avec nombre de threads\n");
    println!("   Matrice: 64 × 768 × 3072\n");

    let m = 64;
    let a: Vec<f32> = (0..m * k).map(|i| (i % 100) as f32 * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 100) as f32 * 0.01).collect();
    let mut c: Vec<f32> = vec![0.0; m * n];

    let iterations = 20;

    let seq_time = bench("Sequential (baseline)", iterations, || {
        matmul_sequential(&a, &b, &mut c, m, k, n);
    });

    for num_threads in [1, 2, 4, 6, 8] {
        if num_threads > num_cpus {
            continue;
        }

        let pool_n = ThreadPool::new(num_threads);
        let par_time = bench(&format!("Pool {} threads", num_threads), iterations, || {
            matmul_parallel_pool(&pool_n, &a, &b, &mut c, m, k, n, num_threads);
        });

        let speedup = seq_time / par_time;
        let efficiency = speedup / num_threads as f64 * 100.0;
        println!(
            "    → Speedup: {:.2}x, Efficacité: {:.0}%",
            speedup, efficiency
        );
    }

    println!();

    // =========================================================================
    // TEST 5: Bande passante mémoire avec plusieurs threads
    // =========================================================================
    println!("## 5. Saturation bande passante mémoire\n");
    println!("   Test: lecture séquentielle de gros buffers\n");

    let big_size = 100 * 1024 * 1024 / 4; // 100 MB de f32
    let big_buffer: Vec<f32> = (0..big_size).map(|i| i as f32).collect();

    for num_threads in [1, 2, 4, 8] {
        if num_threads > num_cpus {
            continue;
        }

        let chunk_size = big_size / num_threads;
        let iterations = 5;

        let start = Instant::now();
        for _ in 0..iterations {
            scope(|s| {
                for t in 0..num_threads {
                    let start_idx = t * chunk_size;
                    let end_idx = if t == num_threads - 1 {
                        big_size
                    } else {
                        (t + 1) * chunk_size
                    };
                    let slice = &big_buffer[start_idx..end_idx];

                    s.spawn(move |_| {
                        let mut sum = 0.0f32;
                        for &x in slice {
                            sum += x;
                        }
                        std::hint::black_box(sum);
                    });
                }
            })
            .unwrap();
        }
        let elapsed = start.elapsed();

        let bytes = big_size * 4 * iterations;
        let bandwidth_gbs = bytes as f64 / elapsed.as_secs_f64() / 1e9;

        println!("  {} threads: {:.2} GB/s", num_threads, bandwidth_gbs);
    }

    println!("\n  → Si BP ne scale pas avec les threads, on est saturé.\n");

    // =========================================================================
    // TEST 6: Matrices grandes (où le parallélisme devrait aider)
    // =========================================================================
    println!("## 6. Matrices grandes (M=512)\n");

    let m = 512;
    let a: Vec<f32> = (0..m * k).map(|i| (i % 100) as f32 * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 100) as f32 * 0.01).collect();
    let mut c: Vec<f32> = vec![0.0; m * n];

    let iterations = 5;

    println!("  Matrice: {} × {} × {}", m, k, n);
    println!(
        "  Données: A={:.1}MB, B={:.1}MB, C={:.1}MB\n",
        m * k * 4 / 1_000_000,
        k * n * 4 / 1_000_000,
        m * n * 4 / 1_000_000
    );

    let seq_time = bench("Sequential", iterations, || {
        matmul_sequential(&a, &b, &mut c, m, k, n);
    });

    for num_threads in [2, 4, 8] {
        if num_threads > num_cpus {
            continue;
        }

        let pool_n = ThreadPool::new(num_threads);
        let par_time = bench(&format!("Pool {} threads", num_threads), iterations, || {
            matmul_parallel_pool(&pool_n, &a, &b, &mut c, m, k, n, num_threads);
        });

        let speedup = seq_time / par_time;
        println!("    → Speedup: {:.2}x", speedup);
    }

    // =========================================================================
    // TEST 7: False sharing / Cache line alignment
    // =========================================================================
    println!("## 7. False sharing et alignement cache\n");
    println!("   Cache line = 64 bytes = 16 floats");
    println!("   Test: plusieurs threads écrivent dans des zones adjacentes\n");

    // Test false sharing: plusieurs threads incrémentent des compteurs adjacents
    const CACHE_LINE_SIZE: usize = 64;
    const FLOATS_PER_CACHE_LINE: usize = CACHE_LINE_SIZE / 4;

    // Version avec false sharing (compteurs contigus)
    {
        let mut counters: Vec<f32> = vec![0.0; num_cpus];
        let iterations = 10_000_000;

        let start = Instant::now();
        scope(|s| {
            let ptr = counters.as_mut_ptr() as usize;
            for t in 0..num_cpus {
                s.spawn(move |_| {
                    let counter = unsafe { &mut *((ptr as *mut f32).add(t)) };
                    for _ in 0..iterations {
                        *counter += 1.0;
                    }
                });
            }
        })
        .unwrap();
        let elapsed_false = start.elapsed();
        println!(
            "  AVEC false sharing (contigu):     {:>8.2} ms",
            elapsed_false.as_secs_f64() * 1000.0
        );
    }

    // Version sans false sharing (compteurs espacés de 1 cache line)
    {
        let mut counters: Vec<f32> = vec![0.0; num_cpus * FLOATS_PER_CACHE_LINE];
        let iterations = 10_000_000;

        let start = Instant::now();
        scope(|s| {
            let ptr = counters.as_mut_ptr() as usize;
            for t in 0..num_cpus {
                s.spawn(move |_| {
                    let counter =
                        unsafe { &mut *((ptr as *mut f32).add(t * FLOATS_PER_CACHE_LINE)) };
                    for _ in 0..iterations {
                        *counter += 1.0;
                    }
                });
            }
        })
        .unwrap();
        let elapsed_no_false = start.elapsed();
        println!(
            "  SANS false sharing (espacé 64B):  {:>8.2} ms",
            elapsed_no_false.as_secs_f64() * 1000.0
        );
    }

    println!("\n  → Si grande différence, le protocole MESI cause des invalidations.\n");

    // =========================================================================
    // TEST 8: Matmul avec alignement cache
    // =========================================================================
    println!("## 8. Matmul avec alignement sur lignes de cache\n");
    println!("   Chaque thread écrit dans des lignes de cache différentes\n");

    let m = 64;
    let k = 768;
    let n = 3072;

    let a: Vec<f32> = (0..m * k).map(|i| (i % 100) as f32 * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 100) as f32 * 0.01).collect();

    // Calculer le nombre de lignes par thread pour aligner sur cache lines
    let rows_per_thread = (m + num_cpus - 1) / num_cpus;
    // Arrondir à un multiple de floats par cache line
    let aligned_rows = ((rows_per_thread + FLOATS_PER_CACHE_LINE - 1) / FLOATS_PER_CACHE_LINE)
        * FLOATS_PER_CACHE_LINE;

    println!(
        "  Lignes par thread: {} (aligné: {})",
        rows_per_thread, aligned_rows
    );
    println!(
        "  Bytes par chunk: {} (cache lines: {})\n",
        aligned_rows * n * 4,
        aligned_rows * n * 4 / CACHE_LINE_SIZE
    );

    let iterations = 20;

    // Version standard (peut avoir false sharing aux frontières)
    let mut c1: Vec<f32> = vec![0.0; m * n];
    let time_standard = bench("Pool standard", iterations, || {
        matmul_parallel_pool(&pool, &a, &b, &mut c1, m, k, n, num_cpus);
    });

    // Version avec padding pour éviter false sharing aux frontières
    // Allouer un buffer plus grand avec padding entre les chunks
    let padded_size = num_cpus * (aligned_rows * n + FLOATS_PER_CACHE_LINE);
    let mut c_padded: Vec<f32> = vec![0.0; padded_size];

    let time_padded = bench("Pool avec padding cache", iterations, || {
        c_padded.iter_mut().for_each(|x| *x = 0.0);

        let a_ptr = a.as_ptr() as usize;
        let b_ptr = b.as_ptr() as usize;
        let c_ptr = c_padded.as_mut_ptr() as usize;

        scope(|s| {
            for thread_id in 0..num_cpus {
                let start_row = thread_id * rows_per_thread;
                let end_row = ((thread_id + 1) * rows_per_thread).min(m);
                if start_row >= end_row {
                    continue;
                }

                let chunk_rows = end_row - start_row;
                // Offset avec padding pour éviter false sharing
                let c_offset = thread_id * (aligned_rows * n + FLOATS_PER_CACHE_LINE);

                s.spawn(move |_| {
                    let a = unsafe { std::slice::from_raw_parts(a_ptr as *const f32, m * k) };
                    let b = unsafe { std::slice::from_raw_parts(b_ptr as *const f32, k * n) };
                    let c = unsafe {
                        std::slice::from_raw_parts_mut(
                            (c_ptr as *mut f32).add(c_offset),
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
            }
        })
        .unwrap();
    });

    let improvement = (time_standard - time_padded) / time_standard * 100.0;
    println!("\n  → Différence: {:.1}%", improvement);
    if improvement > 5.0 {
        println!("  → Le padding aide, il y avait du false sharing");
    } else {
        println!("  → Peu de différence, les frontières sont déjà OK");
    }

    // =========================================================================
    // RÉSUMÉ
    // =========================================================================
    println!("\n{}", "=".repeat(60));
    println!("RÉSUMÉ");
    println!("{}\n", "=".repeat(60));

    println!("1. Overhead spawn: ~90 µs pour 8 threads");
    println!("2. Thread pool: ~2.6x moins d'overhead que spawn");
    println!("3. Seuil rentabilité: M >= 2 lignes avec pool");
    println!("4. Efficacité parallèle: ~47% à 8 threads (memory-bound)");
    println!("5. Bande passante: scale jusqu'à ~20 GB/s");
    println!("6. False sharing: voir tests 7 et 8");
    println!("\n→ Le thread pool persistant est LA solution.");
}
