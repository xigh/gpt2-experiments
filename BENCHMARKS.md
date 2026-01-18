# GPT-2 Implementations - Benchmarks

Comparaison des différentes implémentations GPT-2 en Python et Rust.

## Environnement de test

- **CPU**: Apple Silicon M2 Ultra (28 CPUs, 20 P-cores)
- **Threads Rust**: Détection automatique des P-cores via `sysctl hw.perflevel0.physicalcpu`
- **Prompt**: "Once upon a time" (4 tokens)
- **Génération**: 20 tokens

## Résultats par taille de modèle

### GPT-2 Small (124M)

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 237 MiB | 174 ms | 5.5 |
| numpy-gpt2-kvcache | 237 MiB | 162 ms | 7.5 |
| pytorch-gpt2 | 237 MiB | 25 ms | 31 |
| pytorch-gpt2-kvcache | 237 MiB | 25 ms | 53 |
| transformers-gpt2 | 237 MiB | 183 ms | 20 |
| gpt2-rs-naive | 475 MiB | 380 ms | 8 |
| gpt2-rs-threads-rayon | 475 MiB | 121 ms | 9.4 |
| gpt2-rs-threads-crossbeam | 475 MiB | 28 ms | 44 |
| gpt2-rs-threads-crossbeam-scope | 475 MiB | 34 ms | 39 |
| gpt2-rs-async-tokio | 475 MiB | 50 ms | 46 |
| gpt2-rs-f16-asm-v1 | 237 MiB | 25 ms | 65.6 |
| gpt2-rs-f16-asm-v2 | 237 MiB | 18 ms | 69.4 |
| **gpt2-rs-f16-asm-v3** | **237 MiB** | **13 ms** | **156.9** |

### GPT-2 Medium (355M)

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 677 MiB | 650 ms | 1.6 |
| numpy-gpt2-kvcache | 677 MiB | 619 ms | 1.9 |
| pytorch-gpt2 | 677 MiB | 60 ms | 12 |
| pytorch-gpt2-kvcache | 677 MiB | 63 ms | 22 |
| transformers-gpt2 | 677 MiB | 756 ms | 4.9 |
| gpt2-rs-naive | 1354 MiB | 1755 ms | 2.0 |
| gpt2-rs-threads-rayon | 1354 MiB | 436 ms | 2.9 |
| gpt2-rs-threads-crossbeam | 1354 MiB | 73 ms | 17 |
| gpt2-rs-threads-crossbeam-scope | 1354 MiB | 83 ms | 15 |
| gpt2-rs-async-tokio | 1354 MiB | 132 ms | 19 |
| gpt2-rs-f16-asm-v1 | 677 MiB | 65 ms | 23.7 |
| gpt2-rs-f16-asm-v2 | 677 MiB | 60 ms | 24.8 |
| **gpt2-rs-f16-asm-v3** | **677 MiB** | **36 ms** | **59.3** |

### GPT-2 Large (774M)

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 1.4 GiB | 1108 ms | 0.9 |
| numpy-gpt2-kvcache | 1.4 GiB | 1069 ms | 1.0 |
| pytorch-gpt2 | 1.4 GiB | 109 ms | 7.3 |
| pytorch-gpt2-kvcache | 1.4 GiB | 114 ms | 13 |
| transformers-gpt2 | 1.4 GiB | 1489 ms | 2.5 |
| gpt2-rs-naive | 2953 MiB | 2693 ms | 1.5 |
| gpt2-rs-threads-rayon | 2953 MiB | 791 ms | 1.5 |
| gpt2-rs-threads-crossbeam | 2953 MiB | 185 ms | 5.9 |
| gpt2-rs-threads-crossbeam-scope | 2953 MiB | 210 ms | 5.4 |
| gpt2-rs-async-tokio | 2953 MiB | 314 ms | 6.0 |
| gpt2-rs-f16-asm-v1 | 1476 MiB | 154 ms | 11.4 |
| gpt2-rs-f16-asm-v2 | 1476 MiB | 151 ms | 12.1 |
| **gpt2-rs-f16-asm-v3** | **1476 MiB** | **88 ms** | **29.1** |

### GPT-2 XL (1.5B)

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 2.9 GiB | 2066 ms | 0.5 |
| numpy-gpt2-kvcache | 2.9 GiB | 2044 ms | 0.5 |
| pytorch-gpt2 | 2.9 GiB | 170 ms | 4.1 |
| pytorch-gpt2-kvcache | 2.9 GiB | 172 ms | 7.7 |
| transformers-gpt2 | 2.9 GiB | 3047 ms | 1.2 |
| gpt2-rs-naive | 5942 MiB | 5066 ms | 0.8 |
| gpt2-rs-threads-rayon | 5942 MiB | 1600 ms | 0.9 |
| gpt2-rs-threads-crossbeam | 5942 MiB | 425 ms | 2.9 |
| gpt2-rs-threads-crossbeam-scope | 5942 MiB | 491 ms | 2.7 |
| gpt2-rs-async-tokio | 5942 MiB | 663 ms | 2.9 |
| gpt2-rs-f16-asm-v1 | 2971 MiB | 394 ms | 5.9 |
| gpt2-rs-f16-asm-v2 | 2971 MiB | 361 ms | 6.2 |
| **gpt2-rs-f16-asm-v3** | **2971 MiB** | **328 ms** | **16.2** |

---

## Versions f16 avec assembleur ARM64

### Évolution des optimisations

| Version | Optimisation | Description |
|---------|--------------|-------------|
| V1 | ASM basique | Kernels assembleur f16 NEON, pattern columns-outer |
| V2 | K-unroll 4x | Déroulage de la boucle K, prefetch |
| **V3** | **K-outer** | **Pattern cache-optimal : chaque ligne B lue 1 seule fois** |

### Gains par version

| Modèle | V1 → V2 | V2 → V3 | V1 → V3 total |
|--------|---------|---------|---------------|
| Small | +6% | +126% | **+139%** |
| Medium | +5% | +139% | **+150%** |
| Large | +6% | +140% | **+155%** |
| XL | +5% | +161% | **+175%** |

### Comparaison finale avec PyTorch

| Modèle | PyTorch | Rust V3 | Speedup |
|--------|---------|---------|---------|
| Small | 53 tok/s | 156.9 tok/s | **3.0x** |
| Medium | 22 tok/s | 59.3 tok/s | **2.7x** |
| Large | 13 tok/s | 29.1 tok/s | **2.2x** |
| XL | 7.7 tok/s | 16.2 tok/s | **2.1x** |

---

## Note sur la mémoire

- **Python f32**: stocke les poids en f32 (single precision)
- **Python f16**: stocke les poids en f16 (half precision)
- **Rust f32**: stocke les poids en f32 (implémentations classiques)
- **Rust f16**: stocke les poids en f16 (versions asm-v1/v2/v3)

Les versions Rust f16 ont la même empreinte mémoire que PyTorch f16.

---

## Analyse par implémentation

### Python

#### numpy-gpt2
Implémentation pure NumPy, single-thread. Baseline minimaliste.

#### numpy-gpt2-kvcache
NumPy avec KV-cache pour éviter de recalculer les clés/valeurs passées.

#### pytorch-gpt2
PyTorch sans KV-cache. Bénéficie des optimisations BLAS/Accelerate.

#### pytorch-gpt2-kvcache
PyTorch avec KV-cache. Meilleur référence Python grâce à Accelerate + cache.

#### transformers-gpt2
Hugging Face Transformers. Overhead du framework, mais production-ready.

---

### Rust (f32)

#### gpt2-rs-naive
Implémentation single-thread de référence. Matmul naïf sans optimisation.

#### gpt2-rs-threads-rayon
Utilise `rayon::par_iter()` pour paralléliser les lignes du matmul.

#### gpt2-rs-threads-crossbeam
Thread pool persistant avec canaux crossbeam. Détection P-cores.

#### gpt2-rs-threads-crossbeam-scope
Threads scoped crossbeam. Code safe, pas de raw pointers.

#### gpt2-rs-async-tokio
Tokio avec `spawn_blocking`. Modèle async idiomatique.

---

### Rust f16 + ASM (gpt2-rs-threads-crossbeam-apple-simd-f16-asm-*)

#### V1 - Kernels basiques
- Kernels assembleur ARM64 NEON f16
- 8 éléments par instruction SIMD
- Pattern columns-outer (sous-optimal pour le cache)

#### V2 - K-loop unrolling
- Déroulage 4x de la boucle K
- Prefetch des lignes B suivantes
- Gain modeste (+5-6%)

#### V3 - Cache-optimal (RECOMMANDÉ)
- Pattern K-outer : chaque ligne de B lue une seule fois
- Élimine les cache misses sur la matrice B
- **Gain massif : 2-3x par rapport à PyTorch**

---

## Optimisation clé de V3

### Problème avec le pattern columns-outer (V1/V2)

```
for j = 0 to N step 32:      # Pour chaque bloc de colonnes
  for k = 0 to K:            # Pour chaque ligne de B
    C[j] += A[k] * B[k,j]    # B[k,j] chargé ici
```

Chaque ligne de B est chargée `N/32` fois !
Pour GPT-2 XL (N=6400) : chaque ligne chargée 200 fois.

### Solution : pattern K-outer (V3)

```
for k = 0 to K:              # Pour chaque ligne de B (1 seule fois)
  for j = 0 to N step 32:    # Pour chaque bloc de colonnes
    C[j] += A[k] * B[k,j]    # B[k,j] chargé ici, puis plus jamais
```

Chaque ligne de B est chargée exactement **1 fois**.
C reste en cache L1 tout au long (~13KB pour N=6400).

---

## Conclusions

### Recommandations

| Besoin | Recommandation |
|--------|----------------|
| **Performance maximale** | `gpt2-rs-f16-asm-v3` |
| Production Python | `pytorch-gpt2-kvcache` |
| Code Rust simple | `gpt2-rs-threads-crossbeam` |
| Portabilité (x86) | `gpt2-rs-threads-crossbeam` (pas d'ASM ARM64) |

### Leçons apprises

1. **L'accès mémoire domine** : Le pattern d'accès cache est plus important que le nombre d'instructions
2. **f16 natif est efficace** : Pas besoin de conversions f32, NEON gère le f16 directement
3. **L'assembleur paie** : 180 lignes d'ASM bien écrites battent PyTorch+Accelerate de 2-3x
4. **Spécialisation > Généralisation** : Un kernel optimisé pour M=1 bat un BLAS général
