**Constats (par gravite)**
- Note: le projet utilise des crates utilitaires (serde_json, clap, tracing) ce qui est acceptable. La contrainte est de ne pas utiliser de crates de **compute** (Rayon, BLAS, ndarray, etc.) - le code de calcul (matmul, attention, etc.) doit rester "from scratch". Les crates `memmap2`/`thiserror` sont inutilisees et peuvent etre retirees.
- Majeur: le tokenizer ne fait pas de vrai BPE GPT-2. L'encodage se degrade en caracteres/bytes individuels, ce qui desynchronise les ids avec les poids du modele et rend les sorties incoherentes (`src/tokenizer.rs:264`, `src/tokenizer.rs:278`).
- Majeur: les ids hors vocabulaire sont silencieusement ignores dans les embeddings (vecteur zero), ce qui masque les erreurs de tokenization et degrade fortement la generation (`src/model.rs:165`).
- Moyen: `Tensor::reshape` clone toujours les donnees, ce qui multiplie les allocations dans les hot paths (attention, MLP, lm_head) et explose le cout memoire/CPU (`src/tensor.rs:80`).
- Moyen: le head de langage transpose les embeddings a chaque forward; c'est un cout O(V*D) repete a chaque token (`src/model.rs:230`).
- Moyen: la generation recalculant tout le contexte a chaque token (pas de KV cache) donne un cout quadratique/ cubique en pratique (`src/model.rs:279`).
- Moyen: `split_qkv` copie integralement Q/K/V en buffers intermediaires, ce qui augmente la latence et la pression memoire (`src/attention.rs:180`).
- Moyen: `matmul` est en triple boucle i-j-k sans blocage ni reordonnancement; la localite cache est faible et ca pese sur toutes les couches (`src/tensor.rs:185`).
- Mineur: `layer_norm` utilise `powi(2)` dans les boucles; un simple `x * x` est plus rapide et suffit (`src/tensor.rs:336`).

**Optimisations simples (sans crates de compute)**
- Pre-calculer et stocker une version transposee de `token_embedding_weight` lors du chargement, puis l'utiliser directement dans `language_modeling_head` pour eviter la transpose a chaque pas (`src/model.rs:230`).
- Introduire un KV cache minimal pour l'attention pendant la generation: stocker K/V par couche pour la sequence deja decodee et n'ajouter que la derniere position a chaque pas (`src/model.rs:279`, `src/attention.rs:225`).
- Remplacer `Tensor::reshape` par une structure qui partage le buffer (ex: `Arc<Vec<f32>>` + offset/stride) pour limiter les clones; sinon, ajouter des fonctions `reshape_view`/`as_2d` qui evitent les copies quand possible (`src/tensor.rs:80`).
- Optimiser `matmul` avec un ordre de boucles i-k-j ou un petit blocage (tiling) en dur; cela aide beaucoup sur CPU et reste simple a coder (`src/tensor.rs:185`).
- Eviter les copies dans `split_qkv` en traitant les slices en place et en creant des vues indexees; si tu gardes la representation plate, itere directement sur les indices dans les kernels d'attention au lieu de materialiser Q/K/V (`src/attention.rs:180`).
- Pre-allouer des buffers temporaires reutilisables (ex: pour `softmax`, `layer_norm`, `mlp`), surtout dans la generation, pour limiter la pression sur l'allocateur (`src/tensor.rs:258`, `src/mlp.rs:108`).
- Remplacer les `clone()` suivis d'ecriture (MLP/attention) par des operations en place quand c'est possible pour reduire les copies (`src/mlp.rs:114`, `src/attention.rs:155`).

**Questions / hypotheses**
- Souhaites-tu un tokenizer strictement compatible GPT-2 (BPE avec merges) ou ce comportement simplifie est-il volontaire pour l'exercice ?
- Veux-tu que je retire les crates inutilisees (memmap2, thiserror) du Cargo.toml ?
