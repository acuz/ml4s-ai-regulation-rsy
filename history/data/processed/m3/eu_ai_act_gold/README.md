# Gold-label ARI on the EU AI Act (for the team)

Same metric as Yahya: cluster all AI Act paragraphs (title + body), score **ARI_11 / ARI_18 / ARI_23 on labelled paragraphs only**.

## Labelling
- Source: `data/eu_ai_act/ai_act_2024_1689/ai_act_2024_1689_eng.xhtml` (English).
- Units: **519** paragraphs (article title prefixed), of which **165** labelled (Yahya: 523 / 165 — small parse difference on undivided articles).
- Labels from `notes/ai_regulation_dimensions_tree.png` at the 23-leaf level; 18 and 11 follow the hierarchy.
- Paragraph overrides: Art. 10(2), 10(5), 50(1), 50(2–4), 53(1).
- Unlabelled (−1): definitions, penalties, final provisions, Art. 50(5–7), etc. They stay in the clustering, out of the ARI.

## How to reproduce
```bash
python src/gold_ari.py --models mpnet bge e5 --ks 11 12 18 23 --seeds 0 1 2
```

## Results (mean over seeds)

```
model      method  k  ARI_11  ARI_18  ARI_23
  bge      kmeans 11   0.257   0.243   0.243
  bge      kmeans 12   0.206   0.193   0.190
  bge      kmeans 18   0.271   0.286   0.295
  bge      kmeans 23   0.326   0.358   0.384
  bge umap_kmeans 11   0.269   0.285   0.299
  bge umap_kmeans 12   0.273   0.288   0.307
  bge umap_kmeans 18   0.376   0.392   0.430
  bge umap_kmeans 23   0.345   0.379   0.419
   e5      kmeans 11   0.239   0.217   0.222
   e5      kmeans 12   0.208   0.196   0.204
   e5      kmeans 18   0.349   0.344   0.379
   e5      kmeans 23   0.341   0.355   0.401
   e5 umap_kmeans 11   0.311   0.294   0.316
   e5 umap_kmeans 12   0.306   0.288   0.311
   e5 umap_kmeans 18   0.403   0.396   0.437
   e5 umap_kmeans 23   0.402   0.393   0.447
mpnet      kmeans 11   0.213   0.187   0.183
mpnet      kmeans 12   0.234   0.203   0.214
mpnet      kmeans 18   0.288   0.303   0.331
mpnet      kmeans 23   0.313   0.348   0.388
mpnet umap_kmeans 11   0.246   0.243   0.252
mpnet umap_kmeans 12   0.273   0.291   0.297
mpnet umap_kmeans 18   0.306   0.347   0.379
mpnet umap_kmeans 23   0.331   0.392   0.452
```

**Best ARI_11:** e5 + umap_kmeans k=18 → ARI_11=0.403, ARI_18=0.396, ARI_23=0.437.

Yahya's best (Qwen3-Emb-0.6B + UMAP+k-means, EU paragraphs): ARI_11 ≈ **0.391** (k chosen among 11/18/23; HDBSCAN 0.391).
Our Method 3 default was mpnet + k-means **k=12** (no UMAP) on a mixed laws corpus — these numbers are the comparable EU-only gold check.
