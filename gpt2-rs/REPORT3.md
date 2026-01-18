# Analyse du Flamegraph après Parallélisation du Matmul

**Date:** 2025-01-09
**Contexte:** Profil de performance après implémentation du matmul parallèle avec crossbeam thread pool

---

## 1. Résumé exécutif

Après l'implémentation du matmul parallèle, le profil de performance montre une distribution saine :
- **87% du temps** est passé dans le calcul matriciel effectif (worker threads)
- **<1% overhead** pour la coordination des threads (crossbeam channels)
- **<0.5%** pour l'attention (optimisations causales efficaces)

---

## 2. Profil détaillé par fonction

### 2.1 Fonctions principales

| Fonction | Samples | % | Catégorie |
|----------|---------|---|-----------|
| `matmul_parallel_impl::closure` | 3,886 | **87.38%** | Calcul |
| `tensor::transpose` | 100 | 2.25% | Calcul |
| `loader::load_transformer_layer` | 175 | 3.94% | I/O (init) |
| `loader::load_gpt2_with_config` | 144 | 3.24% | I/O (init) |
| `model::GPT2Model::new` | 101 | 2.27% | Init |
| `model::GPT2Model::forward` | 100 | 2.25% | Orchestration |
| `mlp::MLP::forward` | 63 | 1.42% | Orchestration |
| `ThreadPool::new::closure` | 54 | 1.21% | Init threads |
| `tanhf` (GeLU) | 47 | 1.06% | Activation |

### 2.2 Fonctions d'attention

| Fonction | Samples | % |
|----------|---------|---|
| `MultiHeadAttention::project_qkv` | 9 | 0.20% |
| `MultiHeadAttention::apply_attention_from_qkv` | 6 | 0.13% |
| `MultiHeadAttention::merge_and_project` | 4 | 0.09% |
| `MultiHeadAttention::compute_attention_scores_from_qkv` | 3 | 0.07% |
| **Total attention** | **22** | **<0.5%** |

### 2.3 Overhead du thread pool (crossbeam)

| Fonction | Samples | % |
|----------|---------|---|
| `ThreadPool::wait` | 6-9 | 0.13-0.20% |
| `ThreadPool::execute` | 1-3 | 0.02-0.07% |
| `crossbeam_channel::Receiver::recv` | 6 | 0.13% |
| `crossbeam_channel::Sender::send` | 1 | 0.02% |
| `semaphore_wait_trap` | 2 | 0.04% |
| **Total overhead threading** | | **<0.6%** |

---

## 3. Observations clés

### 3.1 Le matmul domine (attendu)

Le matmul représente 87% du temps total, ce qui est attendu pour un modèle de type Transformer :
- GPT-2 effectue ~50 matmuls par token (QKV, attention out, MLP fc1/fc2 × 12 layers + LM head)
- Le calcul est memory-bound (voir REPORT2.md)
- La parallélisation répartit ce travail sur plusieurs cores

### 3.2 Overhead crossbeam minimal

L'overhead du thread pool est négligeable (<0.6%) :
- Les threads sont persistants (pas de spawn à chaque matmul)
- Les channels crossbeam sont lock-free
- Le seuil M >= 2 évite la parallélisation pour les petites matrices

### 3.3 Attention très optimisée

L'attention ne représente que 0.5% du temps grâce aux optimisations :
- Calcul du triangle inférieur uniquement (causal mask)
- Pas de matérialisation du masque 4D complet
- Fast path pour batch_size == 1

### 3.4 Temps d'initialisation

~10% du temps est passé dans le chargement/initialisation :
- `load_transformer_layer`: 3.94%
- `load_gpt2_with_config`: 3.24%
- `GPT2Model::new`: 2.27%
- `ThreadPool::new`: 1.21%

Ce coût est one-shot et n'affecte pas la génération continue.

---

## 4. Comparaison avec le profil précédent

### 4.1 Avant parallélisation (BLOCK=128, séquentiel)

| Composant | % temps |
|-----------|---------|
| MLP matmul | 36% |
| LM head matmul | 26% |
| QKV projection | 13% |
| Attention output | 4% |
| Autres | 21% |

### 4.2 Après parallélisation

| Composant | % temps |
|-----------|---------|
| matmul_parallel_impl | **87%** |
| Chargement/init | 10% |
| Transpose | 2% |
| Reste | 1% |

### 4.3 Interprétation

Le pourcentage de temps dans matmul a **augmenté** de 80% à 87%. C'est contre-intuitif mais s'explique :
- Le temps absolu a diminué (124ms → 69ms)
- Les autres opérations (attention, etc.) sont devenues relativement plus petites
- Le chargement (coût fixe) représente une plus grande proportion

---

## 5. Performance actuelle

### 5.1 Métriques

| Métrique | Valeur |
|----------|--------|
| Temps moyen par token | **~65-70 ms** |
| Throughput | ~14-15 tokens/sec |
| Utilisation CPU | Multi-core |

### 5.2 Progression historique

| Version | ms/token | Amélioration |
|---------|----------|--------------|
| Initial | ~1200 ms | - |
| + Attention causale | ~200 ms | 6× |
| + BLOCK 32→128 | ~124 ms | 1.6× |
| + Thread pool matmul | **~69 ms** | 1.8× |
| **Total** | | **~17×** |

---

## 6. Prochaines optimisations possibles

### 6.1 KV-Cache (priorité haute)

**Impact estimé:** 2-10× selon la longueur de séquence

Actuellement, à chaque nouveau token, le modèle recalcule K et V pour tous les tokens précédents. Avec un KV-cache :
- On ne calcule K, V que pour le nouveau token
- On concatène avec les K, V cachés
- Réduction massive du nombre de matmuls

### 6.2 SIMD (priorité moyenne)

**Impact estimé:** 10-20%

La boucle interne du matmul pourrait bénéficier de vectorisation :
```rust
// Actuellement
for kk in k_start..k_end {
    sum += a_data[...] * b_data[...];
}

// Avec SIMD (std::simd ou intrinsics)
// Traiter 4-8 floats par instruction
```

Limité par le fait que le goulot est memory-bound, pas compute-bound.

### 6.3 Quantification int8 (priorité moyenne)

**Impact estimé:** ~2× bande passante

Réduire les poids de f32 à int8 :
- Divise par 4 les bytes transférés
- Nécessite des poids quantifiés
- Trade-off précision vs vitesse

### 6.4 Prefetch (priorité basse)

**Impact estimé:** 5-15%

Utiliser des instructions de prefetch pour charger les blocs de B en avance :
```rust
std::arch::x86_64::_mm_prefetch(ptr, _MM_HINT_T0);
```

---

## 7. Conclusion

Le profil est maintenant **sain et optimisé** :
- Le temps est passé là où il devrait être (calcul matriciel)
- L'overhead de threading est négligeable
- Les optimisations d'attention sont efficaces

La prochaine grande amélioration viendra du **KV-cache**, qui réduira le nombre de matmuls plutôt que d'essayer d'accélérer chaque matmul individuellement.

---

## 8. Fichiers de référence

- `flamegraph.svg` - Profil visualisé
- `REPORT2.md` - Analyse memory-bound et optimisation BLOCK
- `src/tensor.rs` - Implémentation du thread pool et matmul parallèle
- `src/bin/bench_threading.rs` - Benchmark overhead threading
