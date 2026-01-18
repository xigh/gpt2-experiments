# TODO - Implémentations Rust GPT-2

## Versions planifiées

### 1. gpt2-rs-naive (EN COURS)
- [ ] Implémentation simple et lisible
- [ ] Lecture directe des safetensors (crate `safetensors`)
- [ ] Pas d'optimisation (baseline pour comparaison)
- [ ] Matmul naïf O(n³)
- [ ] Pas de threading
- [ ] Pas de SIMD

### 2. gpt2-rs-threads
- [ ] Basé sur gpt2-rs-naive
- [ ] Thread pool pour matmul parallèle
- [ ] Seuil de rentabilité M >= 2

### 3. gpt2-rs-simd
- [ ] SIMD explicite avec `wide` ou `pulp`
- [ ] Vectorisation des opérations (matmul, gelu, softmax)

### 4. gpt2-rs-blas
- [ ] Lien avec Accelerate (macOS) / OpenBLAS (Linux)
- [ ] Matmul via BLAS (dgemm/sgemm)

### 5. gpt2-rs-metal
- [ ] Backend Metal pour GPU Apple Silicon
- [ ] Compute shaders pour matmul

## Intégration benchmark

- [ ] Modifier test-engines.sh pour supporter les versions Rust
- [ ] Format de sortie uniforme (TTFT, toks/s, mémoire)
- [ ] Lecture directe de `models/openai-community/gpt2/`

## Notes techniques

### Crate safetensors
```toml
[dependencies]
safetensors = "0.4"
```

Permet de lire directement les fichiers `.safetensors` sans conversion préalable.

### Structure cible
```
gpt2-rs-naive/
├── Cargo.toml
├── src/
│   ├── main.rs
│   ├── model.rs
│   ├── attention.rs
│   ├── layer.rs
│   ├── mlp.rs
│   ├── tensor.rs      # Ops naïves
│   ├── config.rs
│   ├── loader.rs      # Lecture safetensors directe
│   └── tokenizer.rs
```
