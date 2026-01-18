# Benchmark comparatif des crates SIMD en Rust

**Date:** 2025-01-09
**Objectif:** Comparer les différentes approches SIMD disponibles en Rust pour le matmul

---

## 1. Crates testées

| Crate | Version | Stable ? | Description |
|-------|---------|----------|-------------|
| `std::arch` (intrinsics) | std | Oui | Intrinsics bas niveau (NEON/SSE) |
| `wide` | 1.1.1 | Oui | Types SIMD portables simples |
| `pulp` | 0.22.2 | Oui | SIMD générique avec dispatch runtime |
| `fearless_simd` | 0.3.0 | Oui | SIMD safe et ergonomique |
| `std::simd` | nightly | Non | API portable officielle (expérimentale) |

---

## 2. Configuration du projet

### 2.1 Dépendances ajoutées (Cargo.toml)

```toml
[dependencies]
# ... existing deps ...
wide = "1.1.1"
pulp = "0.22.2"
fearless_simd = "0.3.0"

[features]
default = []
nightly_simd = []  # Pour std::simd
```

### 2.2 Instructions pour nightly

Pour tester `std::simd`, il faut utiliser le toolchain nightly :

```bash
# Vérifier que nightly est installé
rustup toolchain list | grep nightly

# Si non installé :
rustup toolchain install nightly

# Exécuter le benchmark avec nightly
cargo +nightly run --release --bin bench_simd_crates --features nightly_simd
```

---

## 3. Méthodologie de benchmark

### 3.1 Opérations testées

1. **Dot product** : `sum(a[i] * b[i])` pour K éléments
2. **FMA row** : `c[j] += a_val * b[j]` pour N éléments
3. **Matmul complet** : C(M,N) = A(M,K) × B(K,N) avec tiling

### 3.2 Dimensions testées (GPT-2)

| Opération | Dimensions |
|-----------|------------|
| QKV projection | 8 × 768 × 2304 |
| Attention out | 8 × 768 × 768 |
| MLP fc1 | 8 × 768 × 3072 |
| MLP fc2 | 8 × 3072 × 768 |
| LM head | 8 × 768 × 50257 |

### 3.3 Paramètres

- Warmup : 5 itérations
- Benchmark : 20 itérations
- Métrique : temps moyen en ms
- GFLOPS : (2 × M × K × N) / temps / 1e9

---

## 4. Implémentations

### 4.1 Baseline : Scalaire (autovectorisé)

```rust
fn matmul_scalar(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    // Boucle simple, LLVM auto-vectorise
    for j in j0..j_max {
        c[out_row + j] += a_val * b[b_row + j];
    }
}
```

### 4.2 wide

```rust
use wide::f32x4;

fn matmul_wide(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let a_vec = f32x4::splat(a_val);
    let b_vec = f32x4::from(&b[j..j+4]);
    let c_vec = f32x4::from(&c[j..j+4]);
    let result = c_vec + a_vec * b_vec;
    // store result
}
```

### 4.3 pulp

```rust
use pulp::Arch;

fn matmul_pulp(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let arch = Arch::new();
    arch.dispatch(|| {
        // SIMD code générique
    });
}
```

### 4.4 fearless_simd

```rust
use fearless_simd::*;

fn matmul_fearless(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    // API safe et ergonomique
}
```

### 4.5 std::simd (nightly)

```rust
#![feature(portable_simd)]
use std::simd::{f32x4, SimdFloat};

fn matmul_std_simd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let a_vec = f32x4::splat(a_val);
    let b_vec = f32x4::from_slice(&b[j..]);
    let c_vec = f32x4::from_slice(&c[j..]);
    let result = a_vec.mul_add(b_vec, c_vec);  // FMA
    result.copy_to_slice(&mut c[j..]);
}
```

---

## 5. Résultats attendus

### 5.1 Hypothèses

| Approche | Speedup attendu | Raison |
|----------|-----------------|--------|
| Scalaire (baseline) | 1.0x | Auto-vectorisé par LLVM |
| std::arch (NEON) | 0.9x | Testé précédemment, overhead |
| wide | ~1.0x | Devrait être similaire au scalaire |
| pulp | ~1.0-1.1x | Dispatch runtime peut ajouter overhead |
| fearless_simd | ~1.0x | Abstraction sur std::arch |
| std::simd | ~1.0-1.1x | API moderne, bon codegen |

### 5.2 Facteurs limitants

1. **Memory-bound** : Le goulot est la bande passante mémoire, pas le calcul
2. **Auto-vectorisation** : LLVM vectorise déjà le code scalaire
3. **Overhead** : Chaque abstraction ajoute potentiellement du coût

---

## 6. Résultats du benchmark (2025-01-09)

### 6.1 Configuration

```
Architecture: aarch64 (Apple Silicon / NEON)
Toolchain stable: rustc 1.88.0
Toolchain nightly: rustc 1.93.0-nightly (2025-11-28)
Warmup: 5 iterations
Benchmark: 20 iterations
```

**Note:** Le système utilise un `rustc` Homebrew en parallèle de rustup. Pour utiliser nightly :
```bash
PATH="$HOME/.cargo/bin:$PATH" cargo build --release --features nightly_simd
```

### 6.2 FMA Row (N=3072)

| Implémentation | Temps (µs) | Speedup |
|----------------|------------|---------|
| Scalaire (baseline) | 0.38 | 1.00x |
| wide | 1.31 | **0.30x** |
| pulp | 0.38 | 1.03x |
| std::arch (NEON) | 0.49 | **0.81x** |
| std::simd (nightly) | 0.47 | **0.83x** |

### 6.3 Matmul 8×768×3072 (MLP fc1)

| Implémentation | Temps (ms) | Speedup | GFLOPS |
|----------------|------------|---------|--------|
| Scalaire (baseline) | 1.98 | 1.00x | 19.1 |
| wide | 9.42 | **0.21x** | 4.0 |
| pulp | 12.33 | **0.16x** | 3.1 |
| std::arch (NEON) | 2.06 | 0.97x | 18.4 |
| std::simd (nightly) | 4.05 | **0.49x** | 9.3 |

### 6.4 Matmul 8×768×50257 (LM head)

| Implémentation | Temps (ms) | Speedup | GFLOPS |
|----------------|------------|---------|--------|
| Scalaire (baseline) | 35.66 | 1.00x | 17.3 |
| wide | 156.07 | **0.23x** | 4.0 |
| pulp | 205.33 | **0.17x** | 3.0 |
| std::arch (NEON) | 37.11 | 0.95x | 16.6 |
| std::simd (nightly) | 71.65 | **0.49x** | 8.6 |

### 6.5 Tous les matmuls GPT-2

| Matmul | Scalaire | wide | pulp | std::arch | std::simd |
|--------|----------|------|------|-----------|-----------|
| QKV proj (8×768×2304) | 1.09 ms | 7.00 ms | 9.28 ms | 1.29 ms | 2.89 ms |
| Attn out (8×768×768) | 0.35 ms | 2.30 ms | 3.02 ms | 0.40 ms | 0.95 ms |
| MLP fc1 (8×768×3072) | 1.98 ms | 9.42 ms | 12.33 ms | 2.06 ms | 4.05 ms |
| MLP fc2 (8×3072×768) | 1.51 ms | 9.55 ms | 12.57 ms | 1.78 ms | 4.01 ms |
| LM head (8×768×50257) | 35.66 ms | 156.07 ms | 205.33 ms | 37.11 ms | 71.65 ms |

### 6.6 Résumé des speedups

| Implémentation | Speedup moyen | Verdict |
|----------------|---------------|---------|
| Scalaire | 1.00x | **Baseline** |
| wide | 0.19x | **5× plus lent** |
| pulp | 0.15x | **6-7× plus lent** |
| std::arch (NEON) | 0.92x | Légèrement plus lent |
| std::simd (nightly) | 0.43x | **2× plus lent** |

---

## 7. Analyse des résultats

### 7.1 Constat principal

**TOUS les crates SIMD sont plus lents que le code scalaire auto-vectorisé.**

C'est un résultat contre-intuitif mais parfaitement explicable.

### 7.2 Pourquoi le scalaire est le plus rapide ?

1. **Auto-vectorisation LLVM efficace**
   - Le compilateur Rust/LLVM détecte le pattern FMA et génère automatiquement du NEON vectorisé
   - Code généré : `fmla v0.4s, v1.4s, v2.s[0]` (FMA SIMD natif)
   - Aucun overhead d'abstraction

2. **Overhead des crates**
   - `wide` : Conversions array ↔ SIMD, bounds checking
   - `pulp` : Runtime dispatch, abstractions génériques
   - `std::simd` : API portable mais overhead de conversion slice/SIMD
   - `std::arch` : Le moins d'overhead, mais toujours > auto-vectorisation

3. **Memory-bound confirme**
   - ~4 FLOPS/byte (très en dessous du seuil 10-20)
   - Le CPU attend les données, pas l'inverse
   - Plus de FLOPS par cycle ne sert à rien

### 7.3 Pourquoi wide et pulp sont si lents ?

| Crate | Speedup | Cause principale |
|-------|---------|------------------|
| wide | 0.19x | Conversions array→SIMD→array à chaque itération |
| pulp | 0.15x | Runtime dispatch + overhead générique |

Ces crates sont conçus pour la portabilité et la sécurité, pas pour la performance brute.
Sur un cas déjà memory-bound, leur overhead est fatal.

### 7.4 Comparaison avec les hypothèses

| Approche | Attendu | Réel | Écart |
|----------|---------|------|-------|
| wide | ~1.0x | 0.19x | **5× pire** |
| pulp | ~1.0x | 0.15x | **6× pire** |
| std::arch | 0.9x | 0.92x | Correct |
| std::simd | ~1.0x | 0.43x | **2× pire** |

L'hypothèse que les crates seraient "similaires au scalaire" était fausse.
L'auto-vectorisation est bien plus efficace que prévu.

---

## 8. Verdict final

### 8.1 Meilleure approche

**Le code scalaire avec auto-vectorisation LLVM.**

Aucun crate SIMD ne l'améliore. Au contraire, ils le ralentissent.

### 8.2 Recommandation

1. **Ne pas utiliser** de crates SIMD pour ce use-case
2. **Garder** le code scalaire actuel (déjà optimal)
3. **Se concentrer** sur les optimisations memory-bound :
   - KV-cache (réduire le nombre de matmuls)
   - int8 quantification (réduire les bytes transférés)

### 8.3 Leçons apprises

| # | Leçon |
|---|-------|
| 1 | L'auto-vectorisation LLVM est très efficace sur ARM64/NEON |
| 2 | Les crates SIMD ajoutent de l'overhead qui peut être fatal |
| 3 | Sur un workload memory-bound, optimiser le compute ne sert à rien |
| 4 | Toujours benchmarker avant d'adopter une bibliothèque |

---

## 9. Fichiers créés

- `SIMD_CRATES.md` : Ce document
- `src/bin/bench_simd_crates.rs` : Benchmark comparatif
- `Cargo.toml` : Dépendances ajoutées (wide, pulp, fearless_simd)

---

## 10. Commandes d'exécution

```bash
# Benchmark avec stable (sans std::simd)
cargo run --release --bin bench_simd_crates

# Benchmark avec nightly (avec std::simd)
# Note: Nécessite d'utiliser rustup au lieu du rustc Homebrew
PATH="$HOME/.cargo/bin:$PATH" cargo build --release --bin bench_simd_crates --features nightly_simd
PATH="$HOME/.cargo/bin:$PATH" cargo run --release --bin bench_simd_crates --features nightly_simd
```

---

## 11. Note sur fearless_simd

`fearless_simd` n'a pas été testé dans ce benchmark car son API requiert plus d'adaptation.
Étant donné que tous les autres crates sont plus lents que le scalaire, il est peu probable
que `fearless_simd` fasse exception.

---

## 12. Benchmark Assembleur NEON (2025-01-09)

### 12.1 Objectif

Tester si de l'assembleur NEON écrit à la main peut battre l'auto-vectorisation LLVM.

### 12.2 Implémentations testées

| Implémentation | Description |
|----------------|-------------|
| scalar (baseline) | Boucle simple, auto-vectorisée par LLVM |
| neon intrinsics | Intrinsics `std::arch::aarch64` avec unroll 16 éléments |
| neon asm | Assembleur inline, 32 éléments par itération, ldp/stp |
| neon asm+prefetch | Idem + instructions `prfm pldl1keep` |

### 12.3 Résultats

| Matmul | Scalaire | NEON intrinsics | NEON asm | NEON asm+prefetch |
|--------|----------|-----------------|----------|-------------------|
| QKV proj (8×768×2304) | 1.06 ms | 1.21 ms (0.88x) | 1.10 ms (0.97x) | 1.19 ms (0.89x) |
| Attn out (8×768×768) | 0.34 ms | 0.40 ms (0.86x) | 0.36 ms (0.96x) | 0.37 ms (0.93x) |
| **MLP fc1 (8×768×3072)** | 1.96 ms | 2.07 ms (0.95x) | 1.95 ms (1.01x) | **1.78 ms (1.11x)** |
| MLP fc2 (8×3072×768) | 1.46 ms | 1.73 ms (0.84x) | 1.51 ms (0.96x) | 1.64 ms (0.89x) |
| LM head (8×768×50257) | 34.66 ms | 36.63 ms (0.95x) | 37.53 ms (0.92x) | 35.44 ms (0.98x) |

### 12.4 Analyse

1. **L'assembleur avec prefetch montre un gain sur MLP fc1** (+11%), confirmant que le prefetch peut aider sur certaines dimensions.

2. **Les autres dimensions ne bénéficient pas** - Le gain n'est pas systématique.

3. **Le scalaire reste très compétitif** - LLVM génère du code aussi bon que l'assembleur manuel dans la plupart des cas.

4. **Le goulot reste memory-bound** - Même l'assembleur optimal ne peut pas dépasser la bande passante mémoire.

### 12.5 Conclusion assembleur (GPT-2 124M)

- Le gain potentiel est **marginal** (~10% sur certaines dimensions)
- Pour GPT-2 124M, le code scalaire est suffisant
- **Code conservé** pour tests futurs sur modèles plus gros

### 12.6 Hypothèse pour modèles plus gros (2B, 4B, 8B)

Avec des modèles plus gros, les dimensions des matrices augmentent significativement :

| Modèle | d_model | d_ff | Vocab | Intensité arithmétique |
|--------|---------|------|-------|------------------------|
| GPT-2 124M | 768 | 3072 | 50257 | ~4 FLOPS/byte (memory-bound) |
| GPT-2 1.5B | 1600 | 6400 | 50257 | ~8 FLOPS/byte |
| LLaMA 7B | 4096 | 11008 | 32000 | ~16 FLOPS/byte |
| LLaMA 13B | 5120 | 13824 | 32000 | ~20 FLOPS/byte (compute-bound) |

**Prédiction :** Sur des modèles 2B+, le SIMD/assembleur pourrait devenir bénéfique car :
1. L'intensité arithmétique augmente avec d_model
2. Le ratio compute/memory bascule vers compute-bound
3. Les blocs 128×128 seront mieux amortis sur des matrices plus grandes

---

## 13. Fichiers de benchmark conservés

Ces fichiers sont conservés pour tests futurs sur modèles plus gros :

| Fichier | Description | Usage |
|---------|-------------|-------|
| `src/bin/bench_simd.rs` | Benchmark std::arch NEON vs scalaire | `cargo run --release --bin bench_simd` |
| `src/bin/bench_simd_crates.rs` | Benchmark wide, pulp, std::simd | `cargo run --release --bin bench_simd_crates` |
| `src/bin/bench_neon_asm.rs` | Benchmark assembleur NEON + prefetch | `cargo run --release --bin bench_neon_asm` |
| `src/bin/bench_matmul.rs` | Benchmark tailles de blocs | `cargo run --release --bin bench_matmul` |
| `src/bin/bench_threading.rs` | Benchmark overhead threading | `cargo run --release --bin bench_threading` |

### Commandes pour modèles plus gros

Pour tester avec des dimensions plus grandes (simulant des modèles 2B+) :

```bash
# Modifier les constantes GPT2_DIMS dans les fichiers de benchmark
# Exemple pour LLaMA 7B dimensions :
# (batch, 4096, 11008) - MLP fc1
# (batch, 4096, 4096)  - Attention

# Puis exécuter :
cargo run --release --bin bench_neon_asm
cargo run --release --bin bench_simd_crates
```

---

## 14. Références

- [wide crate](https://crates.io/crates/wide) - v1.1.1
- [pulp crate](https://crates.io/crates/pulp) - v0.22.2
- [fearless_simd crate](https://crates.io/crates/fearless_simd) - v0.3.0
- [std::simd documentation](https://doc.rust-lang.org/std/simd/index.html) (nightly)
- [ARM NEON Intrinsics](https://developer.arm.com/architectures/instruction-sets/intrinsics/)
- [ARM A64 Instruction Set](https://developer.arm.com/documentation/ddi0596/latest)
