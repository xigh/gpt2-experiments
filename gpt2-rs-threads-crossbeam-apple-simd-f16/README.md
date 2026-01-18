# GPT-2 Rust Implementation - f16 + Assembly V1

Première version avec kernels assembleur ARM64 NEON f16.

> **Note**: Cette version est obsolète. Voir `gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3` pour la version optimisée.

## Performance (GPT-2 Small)

| Version | tok/s | vs PyTorch |
|---------|-------|------------|
| PyTorch | 53 | baseline |
| **V1** | 65.6 | +24% |
| V2 | 69.4 | +31% |
| V3 | 156.9 | +196% |

## Caractéristiques

- Stockage f16 (50% mémoire vs f32)
- Kernels assembleur ARM64 NEON
- Pattern columns-outer (sous-optimal)
- Rust stable (pas de nightly)

## Kernels assembleur

- `f16_matmul_kernel` : Multiplication matricielle
- `f16_dot_product_asm` : Produit scalaire
- `f16_vector_add_asm` : Addition vectorielle

## Compilation

```bash
cargo build --release
```

## Utilisation

```bash
./target/release/gpt2-rs-threads-crossbeam-apple-simd-f16 \
  -m ../models/openai-community/gpt2 \
  --prompt "Hello world" \
  --max-tokens 20
```
