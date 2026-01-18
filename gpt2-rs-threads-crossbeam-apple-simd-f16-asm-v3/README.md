# GPT-2 Rust Implementation - V3 (Cache-Optimal Assembly)

Implementation GPT-2 haute performance en Rust avec kernels assembleur ARM64 optimisés pour Apple Silicon.

## Performance

| Modèle | PyTorch+Accelerate | Rust V3 | Speedup |
|--------|-------------------|---------|---------|
| GPT-2 Small (124M) | 53 tok/s | **156.9 tok/s** | **3.0x** |
| GPT-2 Medium (355M) | 22 tok/s | **59.3 tok/s** | **2.7x** |
| GPT-2 Large (774M) | 13 tok/s | **29.1 tok/s** | **2.2x** |
| GPT-2 XL (1.5B) | 7.7 tok/s | **16.2 tok/s** | **2.1x** |

Testé sur Apple M2 Ultra, 20 threads (P-cores).

## Architecture

```
src/
├── main.rs          # CLI et boucle de génération
├── config.rs        # Configuration GPT-2
├── tokenizer.rs     # Tokenizer BPE
├── loader.rs        # Chargement safetensors (f16)
├── tensor.rs        # Opérations tenseur + FFI assembleur
├── attention.rs     # Multi-head attention avec KV-cache
├── mlp.rs           # Feed-forward network
├── layer.rs         # Transformer layer
├── model.rs         # Modèle complet
├── thread_pool.rs   # Pool de threads crossbeam (P-cores)
├── kv_cache.rs      # Cache clés/valeurs
└── kernels.s        # Kernels assembleur ARM64 NEON f16
```

## Optimisations clés

### 1. Stockage f16 (50% mémoire)
- Poids stockés en half-precision (f16)
- Réduction mémoire de 475 MiB → 237 MiB pour GPT-2 Small
- Calcul natif f16 avec NEON (pas de conversion f32)

### 2. Kernels assembleur ARM64
Trois kernels optimisés dans `src/kernels.s` :

#### `f16_matmul_kernel` - Multiplication matricielle
- **Pattern K-outer** : chaque ligne de B lue une seule fois
- Micro-kernel 32 colonnes (4 vecteurs NEON de 8 f16)
- Prefetch des lignes B suivantes
- 16 FMA par itération K

#### `f16_dot_product_asm` - Produit scalaire
- 4 accumulateurs pour pipeline
- Déroulage 32 éléments par itération
- Réduction horizontale optimisée

#### `f16_vector_add_asm` - Addition vectorielle
- Traitement 32 éléments par itération
- Utilisé pour les connexions résiduelles

### 3. Pattern d'accès cache-optimal

**Avant (V1/V2) - Columns-outer :**
```
for j = 0 to N step 32:    # Colonnes en externe
  for k = 0 to K:          # K en interne
    C[j:j+32] += A[k] * B[k, j:j+32]
```
→ Chaque ligne de B est chargée `N/32` fois !

**V3 - K-outer :**
```
for k = 0 to K:            # K en externe
  for j = 0 to N step 32:  # Colonnes en interne
    C[j:j+32] += A[k] * B[k, j:j+32]
```
→ Chaque ligne de B est chargée **une seule fois** !

Pour GPT-2 XL (N=6400, K=1600) :
- V2 : 6400/32 × 1600 = 320,000 loads de lignes B
- V3 : 1600 loads de lignes B (200x moins !)

### 4. Multi-threading P-cores
- Détection automatique des P-cores sur Apple Silicon
- Thread pool persistant avec crossbeam
- Parallélisation par lignes de la matrice résultat

## Compilation

```bash
# Rust stable (pas besoin de nightly !)
cargo build --release

# Le build.rs compile automatiquement kernels.s via cc
```

## Utilisation

```bash
# Génération simple
./target/release/gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3 \
  -m ../models/openai-community/gpt2 \
  --prompt "Once upon a time" \
  --max-tokens 50

# Avec profiling
./target/release/gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3 \
  -m ../models/openai-community/gpt2-xl \
  --prompt "The meaning of life is" \
  --max-tokens 100 \
  --profile
```

## Évolution des versions

| Version | Optimisation | Small tok/s | Gain |
|---------|--------------|-------------|------|
| V1 | ASM kernels basiques | 65.6 | baseline |
| V2 | K-loop unrolling 4x + prefetch | 69.4 | +6% |
| **V3** | **K-outer cache pattern** | **156.9** | **+126%** |

## Comparaison avec PyTorch

PyTorch utilise Accelerate (Apple's BLAS) qui est hautement optimisé.
Notre implémentation V3 le dépasse grâce à :

1. **Spécialisation** : kernels optimisés pour le cas M=1 (génération token par token)
2. **f16 natif** : pas de conversion, calcul direct en half-precision
3. **Cache-aware** : pattern d'accès optimisé pour la hiérarchie cache

## Fichiers clés

### `src/kernels.s`
Assembly ARM64 NEON pour les opérations critiques :
- Instructions f16 natives : `fmla v.8h`, `fadd v.8h`
- Loads/stores pairés : `ldp`, `stp`
- Prefetch : `prfm pldl1strm`

### `src/tensor.rs`
Interface Rust vers les kernels assembleur :
```rust
extern "C" {
    fn f16_matmul_kernel(c: *mut f16, a: *const f16, b: *const f16, m: usize, k: usize, n: usize);
    fn f16_dot_product_asm(a: *const f16, b: *const f16, n: usize) -> f32;
    fn f16_vector_add_asm(a: *mut f16, b: *const f16, n: usize);
}
```

## Limitations

- ARM64 uniquement (Apple Silicon, pas x86)
- Modèles GPT-2 uniquement (architecture spécifique)
- Pas de quantization (f16 seulement)

## Licence

MIT
