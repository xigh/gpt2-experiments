# Notes - GPT-2 XL (1.5B)

## Résultats

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 2.9 GiB | 2066 ms | 0.5 |
| numpy-gpt2-kvcache | 2.9 GiB | 2044 ms | 0.5 |
| pytorch-gpt2 | 2.9 GiB | 170 ms | 4.1 |
| **pytorch-gpt2-kvcache** | 2.9 GiB | **172 ms** | **7.7** |
| transformers-gpt2 | 2.9 GiB | 3047 ms | 1.2 |
| gpt2-rs-naive | 5942 MiB | 5066 ms | 0.8 |
| gpt2-rs-threads-rayon | 5942 MiB | 1600 ms | 0.9 |
| **gpt2-rs-threads-crossbeam** | 5942 MiB | **425 ms** | 2.9 |
| gpt2-rs-threads-crossbeam-scope | 5942 MiB | 491 ms | 2.7 |
| gpt2-rs-async-tokio | 5942 MiB | 663 ms | **2.9** |

*Note : Les versions Rust threading détectent maintenant les P-cores automatiquement (20 sur Mac Studio M2 Ultra). Sur GPT-2 Small, cette amélioration a boosté rayon de 6 à 9.4 tok/s (+56%).*

## Évolution de l'écart PyTorch vs Rust

| Modèle | Params | PyTorch tok/s | Rust tok/s | Avantage PyTorch |
|--------|--------|---------------|------------|------------------|
| Small | 124M | 53 | 46 | +15% |
| Medium | 355M | 22 | 19 | +16% |
| Large | 774M | 13 | 6 | +117% |
| XL | 1.5B | 7.7 | 2.9 | **+166%** |

BLAS domine de plus en plus avec la taille du modèle.

## Mémoire

- Python : 2.9 GiB (f16)
- Rust : 5.9 GiB (f32)
- Ratio 2x (attendu pour f32 vs f16)

## Rayon devient positif

| Modèle | Naive tok/s | Rayon tok/s | Ratio |
|--------|-------------|-------------|-------|
| Small | 8 | 6 | 0.75x |
| Medium | 2.0 | 2.9 | 1.45x |
| Large | 1.5 | 1.5 | 1.00x |
| XL | 0.8 | 0.9 | **1.12x** |

Avec des matrices assez grandes, le work-stealing finit par payer.

## async-tokio vs crossbeam

| Modèle | crossbeam tok/s | tokio tok/s | TTFT crossbeam | TTFT tokio |
|--------|-----------------|-------------|----------------|------------|
| Small | 43 | 46 | 28 ms | 50 ms |
| Medium | 17 | 19 | 73 ms | 132 ms |
| Large | 5.9 | 6.0 | 185 ms | 314 ms |
| XL | 2.9 | 2.9 | 425 ms | 663 ms |

- **tok/s** : tokio gagne légèrement (sauf XL égal)
- **TTFT** : crossbeam gagne toujours (~1.5x plus rapide)

## Conclusion

À 1.5B paramètres :

1. **PyTorch est 2.7x plus rapide** que le meilleur Rust
2. **Rust utilise 2x plus de mémoire** (f32 vs f16)
3. **crossbeam** reste le meilleur pour TTFT
4. **tokio** est équivalent pour tok/s

Pour être compétitif en perf pure, il faut absolument intégrer BLAS ou du SIMD.
