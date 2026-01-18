# Reports - Optimisations et Resultats

Ce fichier recap les optimisations appliquees, les mesures, ainsi que les reverts. Les timings cites proviennent des runs `--profile` avec le prompt "Once upon a time", `max-tokens=50` sur macOS.

## Resume rapide

- Gros gain principal: attention causale "triangle inferieur" + fast paths batch=1 + bounds-checks off + tiling matmul 32.
- Gains additionnels: cache de la transposee des embeddings.
- Reverts: matmul parallele (Rayon) et merge_and_project no-copy (regression importante).

## Optimisations appliquees

### 1) Profiling par token + stats du pool
- Ajout de `--profile` qui affiche un timing par token + total/avg.
- Ajout d'un pool de buffers reutilisables pour les `Tensor` (thread_local) + stats pool (hits/misses/bytes) imprimees en fin de run quand `--profile` est actif.
- Ce que ca apporte: mesure stable, visibilite sur l'allocateur et la pression memoire.

### 2) Bounds checks off dans les boucles chaudes
- `matmul`, `add`, `sub`, `mul`, `scalar_mul`, `gelu`, `transpose`, `softmax`, `layer_norm` utilisent `get_unchecked` apres validation des shapes/indices.
- Impact: gain ~5-6% avant les autres grosses optimisations.

### 3) Pool de buffers reutilisables (Tensor pool)
- `Tensor::new`, `from_slice`, `from_slice_u32` reutilisent un pool thread-local.
- `Tensor` rend son buffer au pool via `Drop`.
- Impact: legere baisse des timings; forte reduction des alloc/free (constatee via stats pool).

### 4) Cache transposee embeddings
- `token_embedding_weight_t` calcule une seule fois dans `GPT2Model::new`.
- `language_modeling_head` utilise ce cache.
- Impact observe: baisse notable (~15.2s -> ~14.8s sur 13 tokens).

### 5) Attention causale optimisee (triangle inferieur)
- Softmax causal calcule uniquement `j <= i` et met `j > i` a 0.
- Supprime l'operation de masque + softmax full.
- Gain majeur (per-token ~0.2s vs ~1.1s avant), surtout en combinaison avec fast paths et matmul tiling.

### 6) Fast path batch=1 dans l'attention
- Chemins specialises pour `batch_size == 1` dans `compute_attention_scores` et `apply_attention`.
- Gain majeur en pratique puisque le batch est toujours 1.

### 7) Suppression de copies Q/K/V (split_qkv)
- `split_qkv` supprime, l'attention lit directement dans QKV packe.
- Impact perf: neutre sur CPU, mais baisse nette de la memoire/pool.

### 8) Matmul tiling 32 (sequentiel)
- Tiling simple 32x32x32 avec acces `get_unchecked`.
- Gain stable, conserve apres reverts.

## Reverts et regressions

### A) merge_and_project no-copy
- Essai: suppression de transpose/reshape/matmul, projection faite "a la main" depuis `attn_output`.
- Resultat: regression importante (~202ms/token -> ~256ms/token).
- Conclusion: la version matmul reste plus rapide sur CPU.
- Revert effectue.

### B) Rayon (matmul parallele)
- Essai 1: par lignes (par_chunks_mut) -> regression forte.
- Essai 2: par blocs de lignes -> regression forte.
- Conclusion: surcharge du parallelisme > gains pour ces tailles de matrices / ce workload.
- Revert complet (Cargo.toml + Cargo.lock + code).

## Resultats (ordres de grandeur)

- Avant optimisations majeures: ~1.1-1.2s/token (avg ~1246ms).
- Apres bounds checks off + pool + transpose cache + attention causale + batch=1 + tiling: ~0.20s/token (avg ~202ms).
- Reverts Rayon/no-copy: retour a ~0.20s/token stable.

## Ce qu'on peut en tirer

- Le principal goulot etait l'attention causale calculee en full-matrix + softmax complet. Le passage au triangle inferieur est le plus gros gain.
- Le batch=1 permanent justifie des chemins specialises (moins d'indexation, moins de reshapes).
- Le cache de la transposee des embeddings est un gain simple et durable.
- Le parallelisme naive (Rayon) degrade ici; il faut soit des matrices bien plus grosses, soit un scheduling plus fin.
- La reduction des copies (split_qkv) aide la memoire, mais pas forcement le temps CPU.


## Tentatives additionnelles (regressions et reverts)

### C) Matmul parallele (Rayon) - 2 essais
- Essai 1: par lignes (row-parallel). Regression forte (~202ms/token -> ~356ms/token).
- Essai 2: par blocs de lignes (row-block parallelism). Regression forte (~202ms/token -> ~471ms/token).
- Cause probable: overhead du scheduler + taille des matrices trop faible / mauvais amortissement.
- Revert complet (code + deps + Cargo.lock).

### D) merge_and_project no-copy
- Essai: projection manuelle sans transpose/reshape/matmul.
- Resultat: regression (~202ms/token -> ~256ms/token).
- Revert effectue.

### E) Matrices transposes en cache + matmul_bt
- Essai: `out_weight_t`, `fc2_weight_t` + `matmul_bt` (A * B_t).
- Resultat: regression forte (~202ms/token -> ~459ms/token).
- Revert effectue.

## Etat actuel (stable)

- `matmul` sequentiel bloque (32x32) avec `get_unchecked`.
- Attention causale triangle inferieur + fast path batch=1.
- split_qkv supprime (lecture directe depuis QKV packe).
- Cache de la transposee des embeddings pour la LM head.
- Pool de buffers reutilisables + stats pool.
- Profiling par token + stats matmul (par tailles + par m + par k/n).

