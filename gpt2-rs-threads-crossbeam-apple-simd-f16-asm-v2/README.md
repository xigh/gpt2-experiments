# GPT-2 Rust Implementation - f16 + Assembly V2

Version avec K-loop unrolling et prefetch.

> **Note**: Cette version est obsolète. Voir `gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v3` pour la version optimisée.

## Performance (GPT-2 Small)

| Version | tok/s | vs PyTorch |
|---------|-------|------------|
| PyTorch | 53 | baseline |
| V1 | 65.6 | +24% |
| **V2** | 69.4 | +31% |
| V3 | 156.9 | +196% |

## Optimisations V2

1. **K-loop unrolling 4x** : Réduit l'overhead de boucle
2. **Prefetch** : Précharge les lignes B suivantes
3. **Lane indexing** : `dup v5.8h, v4.h[0..3]` pour les 4 valeurs K

## Gain par rapport à V1

| Modèle | V1 → V2 |
|--------|---------|
| Small | +6% |
| Medium | +5% |
| Large | +6% |
| XL | +5% |

Gain modeste car le pattern d'accès mémoire reste sous-optimal (columns-outer).

## Compilation

```bash
cargo build --release
```

## Utilisation

```bash
./target/release/gpt2-rs-threads-crossbeam-apple-simd-f16-asm-v2 \
  -m ../models/openai-community/gpt2 \
  --prompt "Hello world" \
  --max-tokens 20
```
