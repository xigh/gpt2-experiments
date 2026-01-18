# Notes - GPT-2 Medium (355M)

## Résultats

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 677 MiB | 650 ms | 1.6 |
| numpy-gpt2-kvcache | 677 MiB | 619 ms | 1.9 |
| pytorch-gpt2 | 677 MiB | 60 ms | 12 |
| **pytorch-gpt2-kvcache** | 677 MiB | **63 ms** | **22** |
| transformers-gpt2 | 677 MiB | 756 ms | 4.9 |
| gpt2-rs-naive | 1354 MiB | 1755 ms | 2.0 |
| gpt2-rs-threads-rayon | 1354 MiB | 436 ms | 2.9 |
| **gpt2-rs-threads-crossbeam** | 1354 MiB | **73 ms** | 17 |
| gpt2-rs-threads-crossbeam-scope | 1354 MiB | 83 ms | 15 |
| gpt2-rs-async-tokio | 1354 MiB | 132 ms | **19** |

*Note : Les versions Rust threading détectent maintenant les P-cores automatiquement (20 sur Mac Studio M2 Ultra). Sur GPT-2 Small, cette amélioration a boosté rayon de 6 à 9.4 tok/s (+56%).*

## Observations vs GPT-2 Small

### L'écart PyTorch/Rust reste similaire

| Modèle | PyTorch tok/s | Rust tok/s | Avantage PyTorch |
|--------|---------------|------------|------------------|
| Small | 53 | 46 | +15% |
| Medium | 22 | 19 | +16% |

### Mémoire

- Python : 677 MiB (f16)
- Rust : 1354 MiB (f32)
- Ratio 2x maintenu

### async-tokio dépasse crossbeam en tok/s

- crossbeam pool : 17 tok/s
- async-tokio : **19 tok/s**

Plus le modèle est gros, plus le travail par opération domine l'overhead de scheduling.

### Rayon moins catastrophique

| Modèle | Naive tok/s | Rayon tok/s |
|--------|-------------|-------------|
| Small | 8 | 6 (pire) |
| Medium | 2.0 | 2.9 (mieux) |

Avec des matrices plus grandes, le work-stealing commence à payer.

## Conclusion

Le modèle Medium confirme les tendances :
- PyTorch garde l'avantage tok/s grâce à BLAS
- async-tokio devient le meilleur choix Rust pour les gros modèles
