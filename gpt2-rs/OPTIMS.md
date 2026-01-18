**Optimisations proposees (sans crates de compute, sans KV cache)**

> **Note:** Les crates utilitaires (serde_json, clap, tracing) sont conservees. La contrainte est de ne pas utiliser de crates de **compute** (Rayon, BLAS, ndarray, etc.) - le code de calcul (matmul, attention, tensor ops) reste "from scratch".

- Pre-calculer la transposee de `token_embedding_weight` au chargement, la stocker dans `GPT2Model`, et la reutiliser a chaque `language_modeling_head`. Gain: evite une transpose O(V*D) par token. Cible: `src/model.rs:230`.

- Supprimer les clones dans `Tensor::reshape` quand la taille ne change pas. Introduire un "view reshape" leger (ex: `TensorView` avec `data: &[f32]`, `shape`, `size`) ou un `Tensor` qui contient `Arc<Vec<f32>>` + offsets. Gain: moins d’allocations et de copies partout. Cible: `src/tensor.rs:80`, `src/model.rs:156`, `src/attention.rs:148`, `src/mlp.rs:101`.

- Reordonner les boucles de `matmul` en i-k-j (ou k-i-j) pour ameliorer la localite cache, et ajouter un petit tiling fixe (ex: 32/64) sans changer l’API. Gain: gros boost CPU. Cible: `src/tensor.rs:185`.

- Fusionner bias+activation dans MLP: appliquer le biais et la GeLU dans une seule passe sur le buffer de sortie de `matmul`. Gain: moins d’allers-retours memoire. Cible: `src/mlp.rs:113`.

- Eviter les buffers intermediaires dans `split_qkv`: ne pas materialiser Q/K/V complets, mais iterer directement sur les slices de `qkv` dans les kernels attention. Gain: moins de copies et allocations. Cible: `src/attention.rs:180`.

- Simplifier `layer_norm`: remplacer `powi(2)` par `x * x` et precalculer `1.0 / std_dev` pour chaque slice. Gain: petites economies dans une fonction chaude. Cible: `src/tensor.rs:336`.

- Eliminer les `clone()` suivis d’ecriture (patterns "clone puis modifier") en ecrivant directement dans un buffer de sortie pre-alloue. Gain: moins de copies. Cible: `src/attention.rs:155`, `src/mlp.rs:129`.

- Pre-allocer des buffers temporaires reutilisables au niveau du `TextGenerator` ou `GPT2Model` (ex: pour `softmax`, `layer_norm`, `matmul`). Gain: moins de pression sur l’allocateur pendant la generation. Cible: `src/generate.rs:23`, `src/tensor.rs:258`.

- Eviter les conversions repetitives `u32 -> f32` dans `Tensor::from_slice_u32` en gardant une representation `Vec<u32>` pour `input_ids` et en ajoutant une voie rapide pour l’embedding lookup. Gain: reduit le travail inutile. Cible: `src/model.rs:301`, `src/tensor.rs:126`.

- En `get_token_embeddings`, remplacer la boucle interne par un `copy_from_slice` quand possible, en calculant les offsets et en copiant un bloc contiguous. Gain: simplifie et accelere. Cible: `src/model.rs:165`.

- En `get_positional_embeddings`, copier des blocs entier d’embed_dim via `copy_from_slice` et/ou pre-cacher les embeddings positionnels pour la plus grande `seq_len` vue. Gain: moins de boucles imbriquees. Cible: `src/model.rs:202`.

- Dans `softmax`, eviter un second passage complet en calculant exp+sum puis normaliser via multiplication par `1.0 / sum`. Gain: micro-optimisation. Cible: `src/tensor.rs:278`.

- Remplacer certains `Vec::with_capacity` + `extend_from_slice` dans `split_qkv` par un buffer pre-alloque et ecriture par index. Gain: evite les verifications de capacite et copies repetitives. Cible: `src/attention.rs:183`.

- Regrouper certaines operations elementwise (add/sub/mul) en versions in-place pour reutiliser les buffers existants. Gain: moins d’allocs. Cible: `src/tensor.rs:201`.

- Revoir le tokenizer pour reduire les allocations temporaires: eviter `to_string()` par caractere, utiliser un buffer reutilisable pour `byte_representation`, et pre-reserver `tokens`. Gain: accelere l’encodage. Cible: `src/tokenizer.rs:270`.

- Introduire une option "fast path" pour `batch_size == 1`: eviter les reshape 3D/2D et reduire les calculs d’index. Gain: generation plus rapide pour le cas courant. Cible: `src/attention.rs:100`, `src/mlp.rs:101`, `src/model.rs:92`.

- Specialiser la multiplication `matmul` pour les dimensions fixes dominantes (ex: [seq*batch, 768] x [768, 2304]) avec des boucles deroulees et des strides pre-calcules. Gain: CPU. Cible: `src/mlp.rs:108`, `src/attention.rs:150`.

- Remplacer `f32::NEG_INFINITY` dans le masque causal par une constante tres negative (ex: -1e9) pour eviter certains NaN lors du softmax si tout est masque (cas limite). Gain: robustesse numerique. Cible: `src/attention.rs:248`.

- Reduire les calculs causaux en ne parcourant que le triangle inferieur (j <= i) pour les scores et l’application des poids, puis normaliser softmax uniquement sur cette portion. Gain: presque 2x moins d’operations sur `seq_len` dans l’attention. Cible: `src/attention.rs:247`, `src/attention.rs:291`.

- Baisser le logging ou le rendre optionnel en mode "perf" (sans `tracing`) pour eliminer les checks `enabled!` dans les boucles chaudes. Gain: petit mais gratuit. Cible: `src/model.rs:280`, `src/layer.rs:90`.

- Ajouter un "profiling mode" minimal (chrono std) pour mesurer temps par couche/operation. Gain: guide les optimisations. Cible: `src/model.rs:286`, `src/layer.rs:90`.

- Nettoyer les conversions JSON/binary pour eviter les allocations inutiles dans `load_tensor` (ex: pre-alloc du Vec et `extend_from_slice` sur un buffer de bytes converti par chunks). Gain: vitesse de chargement. Cible: `src/loader.rs:167`.

- Remplacer `HashMap` par `Vec` indexe pour `id_to_token` et potentiellement un trie simple pour `token_to_id` si tu simplifies le vocab. Gain: speed decode/encode. Cible: `src/tokenizer.rs:26`.

- Eviter `String::from_utf8_lossy` dans `decode` par conversion manuelle sur bytes valides (si tu garantis la validite). Gain: leger. Cible: `src/tokenizer.rs:312`.

- Ajouter des versions "fast" de `add/sub/mul` qui supposent les shapes correctes (utilisees uniquement en chemin chaud apres validation). Gain: supprime des checks repetes. Cible: `src/tensor.rs:201`.

**Notes**
- Toutes les idees ci-dessus evitent les crates de compute et n'utilisent pas de KV cache.
- Si tu veux, je peux transformer 2-3 points en patchs concrets.

## Autres idees (sans crates de compute, sans KV cache):

 - Reordonner les boucles d’attention pour calculer directement les scores et la softmax “par ligne” (i fixe) en un seul passage, pour limiter les lectures/écritures de
   scores.
 - Utiliser un buffer scores_row temporaire de taille seq_len et l’écraser à chaque i, au lieu d’un tenseur 4D complet.
 - Remplacer softmax global par une version “par ligne” qui prend un slice [f32] et renvoie en place.
 - Eviter transpose_with_perm via un schéma d’indexation direct dans les kernels d’attention (accès stridé).
 - Ajouter des chemins rapides pour seq_len petit (e.g. <= 32) avec boucles deroulées simples.
