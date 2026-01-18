# Notes - GPT-2 Small (124M)

## Résultats

| Engine | Memory | TTFT | tok/s |
|--------|--------|------|-------|
| numpy-gpt2 | 237 MiB | 174 ms | 5.5 |
| numpy-gpt2-kvcache | 237 MiB | 162 ms | 7.5 |
| pytorch-gpt2 | 237 MiB | 25 ms | 31 |
| **pytorch-gpt2-kvcache** | 237 MiB | **25 ms** | **53** |
| transformers-gpt2 | 237 MiB | 183 ms | 20 |
| gpt2-rs-naive | 475 MiB | 380 ms | 8 |
| gpt2-rs-threads-rayon | 475 MiB | 121 ms | 9.4 |
| **gpt2-rs-threads-crossbeam** | 475 MiB | **28 ms** | 44 |
| gpt2-rs-threads-crossbeam-scope | 475 MiB | 34 ms | 39 |
| gpt2-rs-async-tokio | 475 MiB | 50 ms | **46** |

*Les versions Rust threading utilisent la détection automatique des P-cores (20 sur ce Mac Studio M2 Ultra).*

## Observations clés

### PyTorch bat le Rust "fait main" sur le tok/s

Les bibliothèques BLAS (Accelerate sur Apple Silicon) sont extrêmement optimisées.

- pytorch-gpt2-kvcache : **53 tok/s**
- gpt2-rs-async-tokio : 46 tok/s (+15% pour PyTorch)

### Mémoire : Python f16 vs Rust f32

- Python : 237 MiB (f16)
- Rust : 475 MiB (f32)
- Ratio 2x attendu

### Détection des P-cores améliore rayon significativement

Sur Apple Silicon, mélanger P-cores et E-cores nuit aux performances de rayon.
Avec la détection automatique (sysctl `hw.perflevel0.physicalcpu`) :

| Implémentation | Avant (28 threads) | Après (20 P-cores) |
|---------------|-------------------|-------------------|
| rayon | 203 ms / 6 tok/s | 121 ms / 9.4 tok/s |
| crossbeam | 28 ms / 43 tok/s | 28 ms / 44 tok/s |
| crossbeam-scope | 33 ms / 38 tok/s | 34 ms / 39 tok/s |

Les E-cores plus lents déséquilibraient le work-stealing de rayon.

### Rayon reste moins performant pour ce use case

Même avec P-cores uniquement, le work-stealing coûte cher quand M=1.

- rayon : 9.4 tok/s
- naive : 8 tok/s (presque équivalent maintenant)

### Le thread pool persistant est la clé

Avec crossbeam channels, les workers sont toujours prêts.

- crossbeam pool : **28 ms** TTFT
- crossbeam scope : 33 ms TTFT
- async-tokio : 50 ms TTFT

### tokio::join! améliore significativement la version async

Le parallélisme vient de l'exécution simultanée des 3 projections Q, K, V.

## Conclusion

L'objectif pédagogique est atteint : on voit clairement l'impact de chaque stratégie de threading sur les métriques TTFT et tok/s.
