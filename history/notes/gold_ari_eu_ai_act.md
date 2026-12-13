# Gold-label ARI — EU AI Act (même métrique que Yahya)

Mesure de validation du **clustering** (pas de tout le pipeline Method 3) : on clusterise tous les paragraphes de l’AI Act, puis on calcule **ARI_11 / ARI_18 / ARI_23 uniquement sur les paragraphes labellisés**.

## Setup (aligné avec Yahya)

| | Nous | Yahya |
|---|---|---|
| Texte | Reg. (EU) 2024/1689 EN (XHTML) | idem |
| Unités | titre d’article + paragraphe | idem |
| Total / labellisés | **519 / 165** | 523 / 165 |
| Labels | arbre équipe (`ai_regulation_dimensions_tree.png`), niveau 23 ; 18 et 11 par agrégation | idem |
| Exceptions paragraphe | Art. 10(2), 10(5), 50(1), 50(2–4), 53(1) | idem |
| Non labellisés | restent dans le clustering, exclus de l’ARI | idem |
| Seeds | 0, 1, 2 (moyenne ci-dessous) | plusieurs |

Reproduce: `python src/gold_ari.py --models mpnet bge e5 --ks 11 12 18 23 --seeds 0 1 2`  
Sorties: `data/processed/m3/eu_ai_act_gold/` (`corpus.csv`, `ari_results.csv`, `ari_summary.csv`).

## Résultats (moyenne sur 3 seeds)

Baselines: random ≈ 0, un seul cluster = 0.

### Avec UMAP + k-means (protocole Yahya)

| modèle | k | ARI_11 | ARI_18 | ARI_23 |
|---|---:|---:|---:|---:|
| **e5** | **18** | **0.403** | **0.396** | **0.437** |
| e5 | 23 | 0.402 | 0.393 | 0.447 |
| bge | 18 | 0.376 | 0.392 | 0.430 |
| bge | 23 | 0.345 | 0.379 | 0.419 |
| mpnet | 23 | 0.331 | 0.392 | 0.452 |
| e5 | 11 | 0.311 | 0.294 | 0.316 |
| mpnet | 12 | 0.273 | 0.291 | 0.297 |
| mpnet | 11 | 0.246 | 0.243 | 0.252 |

Yahya (référence): **Qwen3-Emb-0.6B + UMAP+k-means**, EU paragraphs → **ARI_11 ≈ 0.391** (meilleur aussi ~0.391 en HDBSCAN).

→ Avec **e5 + UMAP + k=18**, on est **au même niveau / légèrement au-dessus** (0.403 vs 0.391) sans modèle Qwen Embedding.

### Sans UMAP (k-means seul — setup Method 3 interne)

| modèle | k | ARI_11 | ARI_18 | ARI_23 |
|---|---:|---:|---:|---:|
| e5 | 18 | 0.349 | 0.344 | 0.379 |
| e5 | 23 | 0.341 | 0.355 | 0.401 |
| bge | 23 | 0.326 | 0.358 | 0.384 |
| mpnet | 23 | 0.313 | 0.348 | 0.388 |
| **mpnet** | **12** (défaut M3) | **0.234** | **0.203** | **0.214** |
| bge | 12 | 0.206 | 0.193 | 0.190 |

## Lecture pour l’équipe

1. **La métrique gold ARI valide le clustering des paragraphes AI Act**, pas la couverture grille après LLM (notre `validation_*.csv` / stabilité rc).
2. **UMAP aide clairement** (ex. e5 k=18: 0.349 → 0.403 en ARI_11).
3. **k plus fin (18/23) > k=11/12** sur ARI_11 aussi — comme chez Yahya.
4. Notre défaut Method 3 (**mpnet, k-means k=12, sans UMAP**) est faible sur ce gold test (**ARI_11 = 0.234**) : bon pour la stabilité inter-seeds / lecture LLM, pas le meilleur encodeur+k pour coller à l’arbre sur l’AI Act seul.
5. Pour le livrable final, on peut citer: *gold ARI_11 = 0.40 (e5 + UMAP + k=18), comparable à 0.39 (Yahya, Qwen3-Emb)*.
