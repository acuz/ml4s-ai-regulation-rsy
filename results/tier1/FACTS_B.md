# Facts sheet — part B (Yahya): data and Tier 1 clustering

Every number: its file, its command, its seed. Seed 0 everywhere (k-means `random_state=seed`, seeds s > 0 fitted
on a random 80 % of the units drawn with `default_rng(s)`). "TO FILL" = written after the Kuma job
(`scripts/kuma/b_tier1.sbatch`), from the file named on the same line.

## B2 · Raw texts
| Fact | Value | File | Command |
|---|---|---|---|
| Texts with URL, date and SHA-256 | 24 | `data/raw/SOURCES.csv` | `python scripts/download_laws.py --write-sources` |
| Local copies matching the hashes | 24 / 24 | — | `python scripts/download_laws.py --check --dest data` |

## B3 · Corpus (`results/tier1/corpus_stats.csv`, `python scripts/tier1/corpus_stats.py ...`, see the sbatch)
| Fact | Value |
|---|---|
| Laws without headings: units / words | 3,778 / 304,307 (mean 80.5, median 62 words) |
| Laws with headings: units / words | 3,996 / 311,760 |
| Units removed with the headings | 218 |
| By bloc, no headings (units) | EU 1,828 · International 822 · US 539 · Other national 332 · Asia 257 |
| By bloc, with headings (units) | EU 1,895 · International 860 · US 627 · Other national 347 · Asia 267 |
| EU share of units (no headings) | 48.4 % |

## B4 · Clustering stability (`results/tier1/clustering_summary.csv`)
| Fact | Value |
|---|---|
| k-means, mpnet, no headings: ARI between 5 seeds, mean ± std | TO FILL |
| Ward on k-means centres / HDBSCAN, mpnet, no headings | TO FILL |
| With headings (saved runs), k-means ARI mean ± std (mpnet / BGE / E5) | 0.64 ± 0.08 / 0.65 ± 0.06 / 0.61 ± 0.08 |
| With headings, Ward on centres (mpnet / BGE / E5) | 0.47 ± 0.05 / 0.37 ± 0.03 / 0.39 ± 0.04 |
| With headings, HDBSCAN (mpnet / BGE / E5) | 0.44 ± 0.06 / 0.42 ± 0.05 / 0.43 ± 0.03 |
| Rebuilt vs saved final clusters (ARI, seeds 0–2) | TO FILL (log of the job) |

## B5 · Choice of k (`results/tier1/k/`)
| Fact | Value |
|---|---|
| Elbow k (mpnet / BGE / E5), no headings | TO FILL (`elbow_silhouette.csv`, column `elbow_k`) |
| Best silhouette k | TO FILL (`best_silhouette_k`) |
| Cluster ARI at k = 10 / 12 / 15 (mpnet, seeds 0–2) | TO FILL (`k_sensitivity.csv`) |
| Grid groups found at r0, k = 10 / 12 / 15 | 4.0 / 5.0 / 4.7 (Colab, with headings; report §6.3, not rerun: needs the LLM) |

## B6 · Baselines in the settings of M3 (`results/tier1/baselines/summary.csv`, level 11, threshold 0.5)
| Approach | Groups found /11 | Precision | ARI between seeds | Source purity |
|---|---|---|---|---|
| k-means + keywords | TO FILL | | | |
| Ward (A) | TO FILL | | | |
| Normative Ward (B) | TO FILL | | | |
| UMAP + HDBSCAN topics (C) | TO FILL | | | |
| Top-down HLEG 7 / Jobin 11 (F) | TO FILL | | — | |
| Random | TO FILL | | | |
| M3 r0 / rc / r1 | TO FILL (if `laws_nohead` was copied) | | | |

## B7 · LLM outputs (`results/tier1/m3/llm_outputs/`)
| Fact | Value |
|---|---|
| Model | Qwen 2.5 7B through Ollama, temperature 0; exact tag/digest: TO FILL (`model.json`) |

## Choices and their reasons (5 lines)
1. k = 12: inside the elbow range (12–14 with headings), close to the 10–15 dimensions asked; k = 10 / 15 change r0 less than the seed spread.
2. k-means rather than Ward or HDBSCAN: highest ARI between seeds (0.61–0.65 vs 0.37–0.47 with headings; no-headings values in B4).
3. mpnet: best before review and best or tied after (report §13.2); BGE and E5 kept in B4/B5 for comparison.
4. Seeds 0–4 for stability, 0–2 for the LLM runs; seeds s > 0 on 80 % of the units: stability to the data, not only to initialisation.
5. Baselines rerun on the final corpus (no headings) so that they compare with M3 on the same units, seeds and grid rule.

## Known limits (one line each)
- Baselines are named by keywords, M3 by the LLM: the grid matching (cosine of descriptions) favours fluent labels.
- Top-down baselines have one partition only: no stability between seeds.
- The r0 sensitivity to k needs the LLM; it comes from the Colab runs with headings and is not rerun.
- Embeddings rebuilt on Kuma (L40S) may differ in the last digits from Colab (T4); the job reports the ARI between saved and rebuilt clusters.
- Five texts are read through a 7B machine translation (SOURCES.csv, column note).
- Some official sites block scripts: those texts must be downloaded by hand (the script prints where to put them).
