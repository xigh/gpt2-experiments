# Documentation des Kernels Assembleur ARM64

Ce document explique en détail les optimisations des kernels assembleur dans `src/kernels.s`.

## Vue d'ensemble

Trois kernels sont implémentés :

| Kernel | Opération | Utilisation |
|--------|-----------|-------------|
| `f16_matmul_kernel` | C += A × B | Projections attention, MLP |
| `f16_dot_product_asm` | Σ(a[i] × b[i]) | Scores d'attention |
| `f16_vector_add_asm` | a[i] += b[i] | Connexions résiduelles |

## Registres ARM64

### Registres généraux (x0-x30)
- `x0-x7` : Arguments de fonction
- `x8` : Registre temporaire
- `x9-x17` : Temporaires (caller-saved)
- `x19-x28` : Callee-saved (doivent être préservés)

### Registres NEON/SIMD (v0-v31)
- `v0-v7` : Arguments/retour, temporaires
- `v8-v15` : Callee-saved (partie basse seulement)
- `v16-v31` : Temporaires

### Notation
- `v0.8h` : Vecteur de 8 × f16 (half-precision)
- `q0` : Les 128 bits du registre (utilisé pour load/store)
- `h0` : Les 16 bits inférieurs (scalaire f16)
- `d0` : Les 64 bits inférieurs (4 × f16)

## f16_matmul_kernel - Multiplication matricielle

### Signature
```c
void f16_matmul_kernel(
    f16* C,      // x0: pointeur vers C (m × n)
    const f16* A, // x1: pointeur vers A (m × k)
    const f16* B, // x2: pointeur vers B (k × n)
    size_t m,     // x3: nombre de lignes de C
    size_t k,     // x4: dimension intérieure
    size_t n      // x5: nombre de colonnes de C
);
```

### Algorithme V3 (K-outer)

```
pour chaque ligne i de C:
    pour chaque k de 0 à K-1:
        a_val = A[i, k]                    # 1 load
        pour j de 0 à N par pas de 32:
            C[i, j:j+32] += a_val × B[k, j:j+32]  # Load B, FMA, Store C
```

### Pourquoi K-outer est meilleur

**Pattern columns-outer (V1/V2) :**
- Boucle externe sur les colonnes de C
- Pour chaque bloc de colonnes, itère sur tous les K
- Résultat : chaque ligne de B est chargée N/32 fois

**Pattern K-outer (V3) :**
- Boucle externe sur K (lignes de B)
- Pour chaque K, traite toutes les colonnes
- Résultat : chaque ligne de B est chargée exactement 1 fois

### Détail du code

```asm
.Lv3_k_loop:
    cmp     x13, x23              // k < K ?
    b.ge    .Lv3_next_row

    // Charger A[i,k] et broadcaster sur 8 lanes
    ldr     h4, [x11, x13, lsl #1]  // A[i,k] (1 load f16)
    dup     v4.8h, v4.h[0]          // Broadcast: [a,a,a,a,a,a,a,a]

    // Prefetch de la prochaine ligne B
    add     x15, x14, x25
    prfm    pldl1strm, [x15]        // Streaming prefetch
```

- `ldr h4, [x11, x13, lsl #1]` : Charge un f16 depuis A[i,k]
  - `x11` = base de la ligne A[i,:]
  - `x13, lsl #1` = k × 2 (offset en bytes)
- `dup v4.8h, v4.h[0]` : Duplique le scalaire sur les 8 lanes
- `prfm pldl1strm` : Prefetch L1, streaming (sera bientôt évincé)

### Boucle interne (colonnes)

```asm
.Lv3_col_loop_32:
    // Charger C[i, j:j+32] (4 vecteurs = 32 f16)
    ldp     q0, q1, [x15]           // C[j:j+16]
    ldp     q2, q3, [x15, #32]      // C[j+16:j+32]

    // Charger B[k, j:j+32]
    ldp     q16, q17, [x16]
    ldp     q18, q19, [x16, #32]

    // FMA: C += A × B
    fmla    v0.8h, v4.8h, v16.8h    // C[j:j+8] += a × B[k,j:j+8]
    fmla    v1.8h, v4.8h, v17.8h    // C[j+8:j+16] += a × B[k,j+8:j+16]
    fmla    v2.8h, v4.8h, v18.8h    // C[j+16:j+24] += a × B[k,j+16:j+24]
    fmla    v3.8h, v4.8h, v19.8h    // C[j+24:j+32] += a × B[k,j+24:j+32]

    // Stocker C[i, j:j+32]
    stp     q0, q1, [x15], #32
    stp     q2, q3, [x15], #32

    // Avancer le pointeur B
    add     x16, x16, #64

    subs    x17, x17, #1
    b.ne    .Lv3_col_loop_32
```

**Instructions clés :**
- `ldp q0, q1, [x15]` : Load Pair - charge 2×128 bits = 32 bytes en 1 instruction
- `fmla v0.8h, v4.8h, v16.8h` : Fused Multiply-Add sur 8 f16
  - v0 = v0 + v4 × v16
  - 16 opérations en 1 cycle (8 multiplications + 8 additions)
- `stp q0, q1, [x15], #32` : Store Pair avec post-incrément

### Gestion du reste (colonnes non-multiples de 32)

```asm
.Lv3_col_remainder:
    cbz     x28, .Lv3_k_next        // Si n%32 == 0, skip

    tst     x28, #16                // Test bit 4 (16 colonnes?)
    b.eq    .Lv3_col_8
    // ... traitement 16 colonnes ...

.Lv3_col_8:
    tst     x28, #8                 // Test bit 3 (8 colonnes?)
    b.eq    .Lv3_col_scalar
    // ... traitement 8 colonnes ...

.Lv3_col_scalar:
    and     x8, x28, #7             // Colonnes restantes (0-7)
    cbz     x8, .Lv3_k_next
    // ... traitement scalaire ...
```

Utilise `tst` (test de bits) plutôt que `cmp` pour un décodage plus rapide.

---

## f16_dot_product_asm - Produit scalaire

### Signature
```c
float f16_dot_product_asm(
    const f16* a,  // x0: premier vecteur
    const f16* b,  // x1: deuxième vecteur
    size_t n       // x2: nombre d'éléments
);
// Retourne f32 dans s0
```

### Optimisations

1. **4 accumulateurs** : Évite les dépendances de données
2. **Déroulage 32x** : Réduit l'overhead de boucle
3. **Réduction optimisée** : `faddp` pour la somme horizontale

### Boucle principale

```asm
.Ldot_loop32:
    // Charger 32 éléments de A
    ldp     q4, q5, [x0], #32       // A[0:16], post-incrément
    ldp     q6, q7, [x0], #32       // A[16:32]

    // Charger 32 éléments de B
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32

    // FMA dans 4 accumulateurs séparés
    fmla    v0.8h, v4.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h
    fmla    v2.8h, v6.8h, v18.8h
    fmla    v3.8h, v7.8h, v19.8h

    subs    x3, x3, #1
    b.ne    .Ldot_loop32

    // Combiner les accumulateurs
    fadd    v0.8h, v0.8h, v1.8h
    fadd    v2.8h, v2.8h, v3.8h
    fadd    v0.8h, v0.8h, v2.8h
```

### Réduction horizontale

```asm
.Ldot_reduce:
    // v0 = [a0, a1, a2, a3, a4, a5, a6, a7]

    faddp   v0.8h, v0.8h, v0.8h
    // v0 = [a0+a1, a2+a3, a4+a5, a6+a7, ...]

    faddp   v0.4h, v0.4h, v0.4h
    // v0 = [sum01+sum23, sum45+sum67, ...]

    faddp   h0, v0.2h
    // h0 = somme finale (f16)

    fcvt    s0, h0
    // s0 = somme en f32 (meilleure précision pour Rust)
```

`faddp` (Floating-point Add Pairwise) additionne les éléments adjacents.

---

## f16_vector_add_asm - Addition vectorielle

### Signature
```c
void f16_vector_add_asm(
    f16* a,        // x0: vecteur destination (a += b)
    const f16* b,  // x1: vecteur source
    size_t n       // x2: nombre d'éléments
);
```

### Implémentation simple

```asm
.Ladd_loop32:
    // Charger A et B
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32

    // Addition
    fadd    v0.8h, v0.8h, v4.8h
    fadd    v1.8h, v1.8h, v5.8h
    fadd    v2.8h, v2.8h, v6.8h
    fadd    v3.8h, v3.8h, v7.8h

    // Stocker
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32

    subs    x3, x3, #1
    b.ne    .Ladd_loop32
```

Note : Le load de A n'a pas de post-incrément car on le met après le store. Cela permet de lire et écrire à la même adresse (in-place).

---

## Performance estimée

### Throughput théorique (Apple M2)

| Opération | Cycles | Éléments | Throughput |
|-----------|--------|----------|------------|
| `ldp q, q` | 1 | 16 f16 | 16/cycle |
| `stp q, q` | 1 | 16 f16 | 16/cycle |
| `fmla v.8h` | 1 | 8 f16 | 8/cycle |
| `fadd v.8h` | 1 | 8 f16 | 8/cycle |

### Bottleneck

Pour matmul V3 (32 colonnes par itération K) :
- 4 loads B : 4 cycles
- 4 loads C : 4 cycles
- 4 FMA : 4 cycles
- 4 stores C : 4 cycles

Total : ~16 cycles pour 128 FMA = **8 FMA/cycle**

Le M2 peut faire 2 FMA/cycle sur le même port, donc on n'est pas limité par l'exécution mais par la **bande passante mémoire**.

---

## Considérations de cache

### Hiérarchie cache M2 Ultra
- L1 : 128 KB par P-core
- L2 : 32 MB partagé

### Tailles de données (GPT-2 XL, f16)
- Ligne C : N × 2 = 6400 × 2 = 12.8 KB → **Tient en L1**
- Ligne B : N × 2 = 12.8 KB → Streamed
- Matrice B : K × N × 2 = 1600 × 6400 × 2 = 20.5 MB → **Ne tient pas en L2**

C'est pourquoi le pattern K-outer est crucial : on streaming B une seule fois au lieu de la relire N/32 fois.

---

## Compilation

Le fichier `build.rs` utilise le crate `cc` pour assembler :

```rust
fn main() {
    #[cfg(target_arch = "aarch64")]
    {
        cc::Build::new()
            .file("src/kernels.s")
            .compile("kernels");
    }
}
```

L'assembleur système (via `cc`) génère un `.a` qui est linké automatiquement.
