# GPT-2 Performance Report

## Executive Summary

Implementation GPT-2 haute performance en Rust avec kernels assembleur ARM64 NEON f16.

**Résultat final : 3x plus rapide que PyTorch+Accelerate sur Apple Silicon.**

---

## Environnement de Test

| Paramètre | Valeur |
|-----------|--------|
| CPU | Apple M2 Ultra |
| P-cores | 20 (utilisés pour le threading) |
| E-cores | 8 (non utilisés) |
| RAM | 192 GB |
| OS | macOS Sonoma |
| Rust | 1.75+ (stable) |
| PyTorch | 2.1+ avec Accelerate |

---

## Performance Finale (V3)

### Comparaison avec PyTorch+Accelerate

```
┌─────────────────────────────────────────────────────────────────────┐
│                    TOKENS PAR SECONDE                               │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  GPT-2 Small   PyTorch ████████████████████ 53                      │
│                Rust V3 ████████████████████████████████████████████████████████████ 156.9  ⭐ 3.0x
│                                                                     │
│  GPT-2 Medium  PyTorch ████████ 22                                  │
│                Rust V3 ████████████████████████ 59.3                ⭐ 2.7x
│                                                                     │
│  GPT-2 Large   PyTorch █████ 13                                     │
│                Rust V3 ███████████ 29.1                             ⭐ 2.2x
│                                                                     │
│  GPT-2 XL      PyTorch ███ 7.7                                      │
│                Rust V3 ██████ 16.2                                  ⭐ 2.1x
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Tableau détaillé

| Modèle | Paramètres | PyTorch | Rust V3 | Speedup | TTFT |
|--------|------------|---------|---------|---------|------|
| GPT-2 Small | 124M | 53 tok/s | **156.9 tok/s** | **3.0x** | 13 ms |
| GPT-2 Medium | 355M | 22 tok/s | **59.3 tok/s** | **2.7x** | 36 ms |
| GPT-2 Large | 774M | 13 tok/s | **29.1 tok/s** | **2.2x** | 88 ms |
| GPT-2 XL | 1.5B | 7.7 tok/s | **16.2 tok/s** | **2.1x** | 328 ms |

---

## Évolution des Optimisations

### Progression V1 → V2 → V3

```
                           TOKENS/S (GPT-2 Small)

    V1 (ASM basique)       ████████████████████████████████ 65.6
    V2 (K-unroll 4x)       ██████████████████████████████████ 69.4      +6%
    V3 (K-outer)           ████████████████████████████████████████████████████████████████████████████ 156.9   +126%
                           ─────────────────────────────────────────────
                           0        50       100      150      200
```

### Gains par version

| Transition | Small | Medium | Large | XL |
|------------|-------|--------|-------|-----|
| V1 → V2 | +6% | +5% | +6% | +5% |
| V2 → V3 | +126% | +139% | +140% | +161% |
| **V1 → V3** | **+139%** | **+150%** | **+155%** | **+175%** |

---

## Comparaison Complète des Implémentations

### GPT-2 Small (124M paramètres)

| Implémentation | Mémoire | TTFT | tok/s | vs PyTorch |
|----------------|---------|------|-------|------------|
| numpy-gpt2 | 237 MiB | 174 ms | 5.5 | -90% |
| numpy-gpt2-kvcache | 237 MiB | 162 ms | 7.5 | -86% |
| pytorch-gpt2 | 237 MiB | 25 ms | 31 | -42% |
| **pytorch-gpt2-kvcache** | 237 MiB | 25 ms | **53** | baseline |
| transformers-gpt2 | 237 MiB | 183 ms | 20 | -62% |
| gpt2-rs-naive | 475 MiB | 380 ms | 8 | -85% |
| gpt2-rs-threads-rayon | 475 MiB | 121 ms | 9.4 | -82% |
| gpt2-rs-threads-crossbeam | 475 MiB | 28 ms | 44 | -17% |
| gpt2-rs-f16-asm-v1 | 237 MiB | 25 ms | 65.6 | +24% |
| gpt2-rs-f16-asm-v2 | 237 MiB | 18 ms | 69.4 | +31% |
| **gpt2-rs-f16-asm-v3** | **237 MiB** | **13 ms** | **156.9** | **+196%** |

### GPT-2 XL (1.5B paramètres)

| Implémentation | Mémoire | TTFT | tok/s | vs PyTorch |
|----------------|---------|------|-------|------------|
| numpy-gpt2 | 2.9 GiB | 2066 ms | 0.5 | -94% |
| pytorch-gpt2-kvcache | 2.9 GiB | 172 ms | **7.7** | baseline |
| gpt2-rs-naive | 5942 MiB | 5066 ms | 0.8 | -90% |
| gpt2-rs-threads-crossbeam | 5942 MiB | 425 ms | 2.9 | -62% |
| gpt2-rs-f16-asm-v1 | 2971 MiB | 394 ms | 5.9 | -23% |
| gpt2-rs-f16-asm-v2 | 2971 MiB | 361 ms | 6.2 | -19% |
| **gpt2-rs-f16-asm-v3** | **2971 MiB** | **328 ms** | **16.2** | **+110%** |

---

## Optimisation Clé : Pattern K-outer

### Le Problème (V1/V2)

Pattern "columns-outer" : boucle externe sur les colonnes de C.

```
for j = 0 to N step 32:      ← Colonnes en externe
  for k = 0 to K:            ← K en interne
    C[j] += A[k] * B[k,j]
```

**Conséquence** : Chaque ligne de B est chargée `N/32` fois.

Pour GPT-2 XL (N=6400, K=1600) :
- Loads de lignes B : 6400/32 × 1600 = **320,000**
- B ne tient pas en cache → cache misses massifs

### La Solution (V3)

Pattern "K-outer" : boucle externe sur K (lignes de B).

```
for k = 0 to K:              ← K en externe
  for j = 0 to N step 32:    ← Colonnes en interne
    C[j] += A[k] * B[k,j]
```

**Conséquence** : Chaque ligne de B est chargée **1 seule fois**.

Pour GPT-2 XL :
- Loads de lignes B : **1,600** (200x moins !)
- C reste en cache L1 (13 KB pour N=6400)

### Visualisation

```
V1/V2 (columns-outer)              V3 (K-outer)
┌─────────────────────┐           ┌─────────────────────┐
│ B[0,:]  load 200x   │           │ B[0,:]  load 1x ✓   │
│ B[1,:]  load 200x   │           │ B[1,:]  load 1x ✓   │
│ B[2,:]  load 200x   │    →      │ B[2,:]  load 1x ✓   │
│ ...                 │           │ ...                 │
│ B[K,:]  load 200x   │           │ B[K,:]  load 1x ✓   │
└─────────────────────┘           └─────────────────────┘
   Cache thrashing !                 Streaming optimal
```

---

## Architecture Technique

### Kernels Assembleur ARM64

| Kernel | Opération | Instructions clés |
|--------|-----------|-------------------|
| `f16_matmul_kernel` | C += A × B | `fmla v.8h`, `ldp`, `stp` |
| `f16_dot_product_asm` | Σ(a[i] × b[i]) | `fmla v.8h`, `faddp` |
| `f16_vector_add_asm` | a[i] += b[i] | `fadd v.8h` |

### Micro-kernel matmul

```
Itération K (32 colonnes) :
┌────────────────────────────────────────────────────┐
│  Load C[j:j+32]     → 4 × ldp q (32 f16)          │
│  Load B[k,j:j+32]   → 4 × ldp q (32 f16)          │
│  Broadcast A[i,k]   → dup v4.8h                    │
│  FMA × 4            → fmla v0-v3.8h               │
│  Store C[j:j+32]    → 4 × stp q (32 f16)          │
└────────────────────────────────────────────────────┘
= 128 FMA en ~16 cycles
```

### Pipeline mémoire

```
Hiérarchie cache M2 Ultra :
┌──────────────────────────────────────┐
│ L1 (128 KB/core)  ← C row (13 KB) ✓  │
│ L2 (32 MB shared) ← Working set      │
│ RAM (192 GB)      ← B matrix stream  │
└──────────────────────────────────────┘
```

---

## Utilisation Mémoire

### Comparaison f32 vs f16

| Modèle | Rust f32 | Rust f16 | Réduction |
|--------|----------|----------|-----------|
| Small | 475 MiB | 237 MiB | **50%** |
| Medium | 1354 MiB | 677 MiB | **50%** |
| Large | 2953 MiB | 1476 MiB | **50%** |
| XL | 5942 MiB | 2971 MiB | **50%** |

Les versions f16 ont la même empreinte que PyTorch.

---

## Pourquoi V3 bat PyTorch+Accelerate ?

### 1. Spécialisation M=1

PyTorch/Accelerate utilisent un BLAS général optimisé pour toutes les tailles.
Notre kernel est spécialisé pour M=1 (génération token par token).

### 2. f16 natif

- Pas de conversion f32 ↔ f16
- NEON f16 : 8 éléments par instruction (vs 4 en f32)
- Bande passante mémoire divisée par 2

### 3. Pattern cache-aware

- K-outer élimine les cache misses sur B
- C reste en L1 tout au long du calcul
- Prefetch streaming pour B

### 4. Zero overhead

- Kernels assembleur : pas d'abstraction
- Thread pool persistant (pas de création/destruction)
- Pas de bounds checking dans les hot paths

---

## Compilation et Exécution

### Build

```bash
cd gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3
cargo build --release
```

### Test

```bash
./target/release/gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3 \
  -m ../models/openai-community/gpt2 \
  --prompt "Once upon a time" \
  --max-tokens 50
```

### Benchmark

```bash
./target/release/gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3 \
  -m ../models/openai-community/gpt2-xl \
  --prompt "The meaning of life is" \
  --max-tokens 100 \
  --profile
```

---

## Conclusions

### Résultats

| Métrique | Valeur |
|----------|--------|
| Speedup vs PyTorch | **2.1x - 3.0x** |
| Réduction mémoire | **50%** (f16) |
| Lignes d'assembleur | ~180 |
| Dépendances externes | 4 (safetensors, clap, serde, half) |

### Leçons apprises

1. **L'accès mémoire domine** : Le pattern d'accès cache est plus important que le nombre d'instructions
2. **f16 natif est efficace** : NEON gère le f16 directement, pas besoin de conversions
3. **L'assembleur paie** : 180 lignes d'ASM bien écrites battent un framework optimisé
4. **Spécialisation > Généralisation** : Un kernel pour M=1 bat un BLAS général

---

## Fichiers du Projet

```
gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3/
├── src/
│   ├── main.rs          # CLI et boucle de génération
│   ├── kernels.s        # ⭐ Kernels assembleur ARM64 (180 lignes)
│   ├── tensor.rs        # FFI vers assembleur
│   ├── attention.rs     # Multi-head attention
│   ├── mlp.rs           # Feed-forward network
│   ├── layer.rs         # Transformer layer
│   ├── model.rs         # Modèle complet
│   ├── thread_pool.rs   # Pool crossbeam (P-cores)
│   └── ...
├── build.rs             # Compilation assembleur via cc
├── README.md            # Documentation principale
└── ASSEMBLY.md          # Documentation technique kernels
```

---

*Généré le 2026-01-18*
