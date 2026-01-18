# Notes - GPT-2 Large (774M)

## Résultats

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 1.4 GiB | 1108 ms | 0.9 |
| numpy-gpt2-kvcache | 1.4 GiB | 1069 ms | 1.0 |
| pytorch-gpt2 | 1.4 GiB | 109 ms | 7.3 |
| **pytorch-gpt2-kvcache** | 1.4 GiB | **114 ms** | **13** |
| transformers-gpt2 | 1.4 GiB | 1489 ms | 2.5 |
| gpt2-rs-naive | 2953 MiB | 2693 ms | 1.5 |
| gpt2-rs-threads-rayon | 2953 MiB | 791 ms | 1.5 |
| **gpt2-rs-threads-crossbeam** | 2953 MiB | **185 ms** | 5.9 |
| gpt2-rs-threads-crossbeam-scope | 2953 MiB | 210 ms | 5.4 |
| gpt2-rs-async-tokio | 2953 MiB | 314 ms | **6.0** |

*Note : Les versions Rust threading détectent maintenant les P-cores automatiquement (20 sur Mac Studio M2 Ultra). Sur GPT-2 Small, cette amélioration a boosté rayon de 6 à 9.4 tok/s (+56%).*

## Observations vs modèles plus petits

### L'écart PyTorch/Rust s'élargit

| Modèle | PyTorch tok/s | Rust tok/s | Avantage PyTorch |
|--------|---------------|------------|------------------|
| Small | 53 | 46 | +15% |
| Medium | 22 | 19 | +16% |
| Large | 13 | 6 | **+117%** |

PyTorch (BLAS) scale mieux sur les grosses matrices.

### Mémoire

- Python : 1.4 GiB (f16)
- Rust : 2.9 GiB (f32)
- Ratio 2x maintenu

### Rayon = Naive

| Modèle | Naive tok/s | Rayon tok/s |
|--------|-------------|-------------|
| Small | 8 | 6 |
| Medium | 2.0 | 2.9 |
| Large | 1.5 | **1.5** |

Le work-stealing ne fait plus ni mal ni bien.

### async-tokio toujours légèrement devant crossbeam

- crossbeam pool : 5.9 tok/s
- async-tokio : **6.0 tok/s**

Mais crossbeam garde l'avantage TTFT (185 ms vs 314 ms).

## Conclusion

À cette taille, l'écart avec BLAS devient critique. Pour être compétitif en Rust sur les gros modèles :

1. **Obligatoire** : utiliser une lib BLAS (ndarray + openblas/accelerate)
2. **Ou** : SIMD explicite (AVX-512, NEON)
3. **Ou** : GPU (wgpu, cuda bindings)
