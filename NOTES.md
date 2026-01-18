# Notes - Benchmark GPT-2

## Résultats (gpt2-small, 124M params)

```
  ENGINE                 | MEMORY       | TTFT       | SPEED
  -----------------------+--------------+------------+-------------
  numpy-gpt2             | 237.4 MiB    | 165.8 ms   | 5.67 toks/s
  numpy-gpt2-kvcache     | 237.4 MiB    | 161.6 ms   | 7.39 toks/s
  pytorch-gpt2           | 237.4 MiB    | 25.9 ms    | 30.82 toks/s
  pytorch-gpt2-kvcache   | 237.4 MiB    | 26.8 ms    | 53.32 toks/s
  transformers-gpt2      | 237.4 MiB    | 185.3 ms   | 19.80 toks/s
```

Prompt: "Once upon a time"
Machine: Apple Silicon (M-series)

## Observations

### Mémoire

Tous les engines utilisent la même quantité de mémoire (237.4 MiB) car ils chargent les mêmes poids en float16.

### TTFT (Time To First Token)

- **PyTorch** : ~26 ms
- **NumPy** : ~165 ms
- **Transformers** : ~185 ms

PyTorch est ~6x plus rapide que NumPy pour le premier token.

### Vitesse de génération

| Engine | Speed | Ratio vs numpy |
|--------|-------|----------------|
| numpy-gpt2 | 5.67 toks/s | 1x |
| numpy-gpt2-kvcache | 7.39 toks/s | 1.3x |
| pytorch-gpt2 | 30.82 toks/s | 5.4x |
| pytorch-gpt2-kvcache | 53.32 toks/s | **9.4x** |
| transformers-gpt2 | 19.80 toks/s | 3.5x |

### Impact du KV Cache

- **NumPy** : +30% (5.67 → 7.39 toks/s)
- **PyTorch** : +73% (30.82 → 53.32 toks/s)

Le KV cache a plus d'impact sur PyTorch car le overhead de Python/NumPy domine dans l'implémentation NumPy.

### Pourquoi PyTorch est plus rapide ?

1. **Opérations vectorisées optimisées** (BLAS/MKL)
2. **Meilleure gestion mémoire** (moins de copies)
3. **Fusion d'opérations** implicite
4. Sur Apple Silicon : utilisation du **Neural Engine** / Accelerate

### Pourquoi Transformers est plus lent que PyTorch pur ?

- Overhead de l'abstraction (classes, hooks, etc.)
- Généricité du code (supporte beaucoup de modèles)
- Le TTFT élevé (185ms) suggère un temps d'initialisation important

## Commandes

```bash
# Benchmark par défaut (gpt2-small)
./test-engines.sh

# Tous les modèles
./test-engines.sh --all

# Modèle spécifique
./test-engines.sh -m openai-community/gpt2-large

# Engine spécifique
./test-engines.sh -e pytorch-gpt2-kvcache
```
