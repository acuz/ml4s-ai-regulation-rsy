# Facts sheet — part B (Yahya): data and Tier 1 clustering

Every number: its file, its command, its seed. Seed 0 everywhere (k-means `random_state=seed`, seeds s > 0 fitted
on a random 80 % of the units drawn with `default_rng(s)`). Commands: `scripts/kuma/b_tier1.sbatch` (B3–B6) and the
`command.json` file next to each result (exact command and seed).

## B2 · Raw texts
| Fact | Value | File | Command |
|---|---|---|---|
| Texts with URL, date and SHA-256 | 24 | `data/raw/SOURCES.csv` | `python scripts/download_laws.py --write-sources` |
| Local copies matching the hashes | 24 / 24 (PC and Kuma) | — | `python scripts/download_laws.py --check --dest data` |

## B3 · Corpus (`results/tier1/corpus_stats.csv`)
| Fact | Value |
|---|---|
| Laws without headings: units / words | 3,778 / 304,307 (mean 80.5, median 62 words) |
| Laws with headings: units / words | 3,996 / 311,760 |
| Units removed with the headings | 218 |
| By bloc, no headings (units) | EU 1,828 · International 822 · US 539 · Other national 332 · Asia 257 |
| By bloc, with headings (units) | EU 1,895 · International 860 · US 627 · Other national 347 · Asia 267 |
| EU share of units (no headings) | 48.4 % |
| Rebuilt corpus vs saved final corpus (`data/processed/m3/laws_nohead/corpus.csv`) | identical: same 3,778 texts, same order |

## B4 · Clustering stability, k = 12, 5 seeds (`results/tier1/clustering_summary.csv`, figure `.png`)
ARI between seeds, mean ± std over the 10 pairs of seeds.

| Method | mpnet | BGE | E5 |
|---|---|---|---|
| k-means, no headings | 0.64 ± 0.08 | 0.60 ± 0.05 | 0.59 ± 0.06 |
| Ward on k-means centres, no headings | 0.41 ± 0.08 | 0.38 ± 0.04 | 0.38 ± 0.03 |
| HDBSCAN on UMAP, no headings | 0.48 ± 0.03 | 0.45 ± 0.03 | 0.43 ± 0.06 |
| k-means, with headings (saved runs) | 0.64 ± 0.08 | 0.65 ± 0.06 | 0.61 ± 0.08 |
| Ward on centres, with headings | 0.47 ± 0.05 | 0.37 ± 0.03 | 0.39 ± 0.04 |
| HDBSCAN, with headings | 0.44 ± 0.06 | 0.42 ± 0.05 | 0.43 ± 0.03 |

Source purity of k-means, no headings: 0.43–0.45 (std ≤ 0.02). Largest cluster: 13–16 % of units.

## B5 · Choice of k (`results/tier1/k/`)
| Fact | Value |
|---|---|
| Elbow k, no headings (mpnet / BGE / E5) | 14 / 14 / 16 (`elbow_silhouette.csv`) |
| Best silhouette k (mpnet / BGE / E5) | 4 / 10 / 18: no clear peak, not used to choose k |
| Cluster ARI, k = 10 / 12 / 15, mpnet, seeds 0–2 | 0.60 ± 0.10 / **0.72 ± 0.03** / 0.67 ± 0.02 (`k_sensitivity.csv`) |
| Same for BGE / E5 at k = 12 | 0.60 ± 0.04 / 0.62 ± 0.04 |
| Grid groups found at r0, k = 10 / 12 / 15 | 4.0 / 5.0 / 4.7 (Colab, with headings; report §13.3, not rerun: needs the LLM) |

## B6 · Baselines in the settings of M3 (`results/tier1/baselines_grid/summary.csv`, `results/tier1/baselines_m3/summary.csv`)
Laws without headings, mpnet, k = 12, seeds 0–2, grid level 11, cosine ≥ 0.5. Groups found and precision use the
rule of A9 (`scripts/tier1/validate_grid.py`, many-to-many, as in the report). M3 rows: saved Qwen outputs, not rerun;
they equal A9 exactly (recall 0.39 / 0.36 / 0.48, precision 0.97 / 0.82 / 0.91). ARI and purity from `baselines_m3`.
Last column: groups found with the stricter rule of `src/tier1/crr.py validate` (one grid item per dimension).

| Approach | Dimensions | Groups found /11 | Precision | ARI between seeds | Source purity | Found, strict rule |
|---|---|---|---|---|---|---|
| k-means + keywords | 12 | 4.0 | 0.31 | 0.72 ± 0.03 | 0.44 | 3.3 |
| Ward (A) | 12 | 3.7 | 0.39 | 0.35 ± 0.04 | 0.41 | 2.7 |
| Normative Ward (B) | 12 | 3.3 | 0.25 | 0.46 ± 0.02 | 0.35 | 2.3 |
| UMAP + HDBSCAN topics (C) | 12 | 3.3 | 0.31 | 0.42 ± 0.02 | 0.44 | 2.7 |
| Top-down HLEG 7 (F) | 7 | 5.0 | 0.71 | — | 0.22 | 4.0 |
| Top-down Jobin 11 (F) | 11 | 1.0 | 0.09 | — | 0.21 | 1.0 |
| Random | 12 | 2.0 | 0.92 | 0.00 | 0.11 | 1.0 |
| M3 r0 | 8.3 | 4.3 | 0.97 | — | — | 3.3 |
| M3 rc | 11 | 4.0 | 0.82 | — | — | 3.0 |
| M3 r1 | 11 | **5.3** | **0.91** | — | — | 3.0 |

Reading: M3 r1 finds the most groups with high precision. HLEG 7 top-down comes close on groups found (5.0) because its
7 categories are broad, with lower precision (0.71); the bottom-up baselines find 3.3–4.0 with precision 0.25–0.39.

## B7 · LLM outputs (`results/tier1/m3/llm_outputs/laws_nohead`, `.../all_notitles`)
| Fact | Value |
|---|---|
| Model | Qwen 2.5 7B through Ollama, temperature 0; tag `qwen2.5:7b` (recorded in every `meta.json` of the saved run) |
| Files | 22 per run, listed with SHA-256 in `MANIFEST.csv`; command in `command.json` |

## Choices and their reasons (5 lines)
1. k = 12: highest cluster ARI for mpnet among 10 / 12 / 15 (0.72 vs 0.60 / 0.67), near the elbow (14), inside the 10–15 dimensions asked.
2. k-means rather than Ward or HDBSCAN: highest ARI between seeds (0.59–0.64 vs 0.38–0.48 without headings).
3. mpnet: best before review and best or tied after (report §13.2); highest k-means ARI without headings; BGE and E5 kept in B4/B5 for comparison.
4. Seeds 0–4 for stability, 0–2 for the LLM runs; seeds s > 0 on 80 % of the units: stability to the data, not only to initialisation.
5. Baselines rerun on the final corpus (no headings) and scored with the A9 rule, so that they compare with M3 on the same units, seeds and grid rule.

## Known limits (one line each)
- Precision does not penalise repeated or generic dimensions: random gets 0.92 with 1 group found; read it with groups found.
- Baselines are named by keywords (as in `src/tier1/approaches.py`), M3 by the LLM: the grid matching favours fluent labels.
- Groups found depend on the matching rule: the stricter rule of `src/tier1/crr.py validate` gives M3 r1 3.0 instead of 5.3; B6 reports both.
- Top-down baselines have one partition only: no stability between seeds.
- M3 purity and ARI are not recomputed: `labels.npy` is not in git.
- The r0 sensitivity to k needs the LLM; it comes from the Colab runs with headings and is not rerun.
- Saved cluster `.npy` files are not in git, so rebuilt and saved clusters are not compared; the rebuilt corpus is identical.
- Ollama model digest not recorded (only the tag `qwen2.5:7b`).
- Five texts are read through a 7B machine translation (SOURCES.csv, column note).

## Rerun on Kuma, 12 Dec 2026 (fresh clone, `scripts/kuma/run_all_b.sh`)
Details: `results/supplementary/reruns/rerun_20261212_0705/NOTES.md`, comparisons with git in `results/supplementary/reruns/rerun_20261212_0705/*/compare_with_git.csv`.
- Tier 1: 93 files identical (B3, B5 except inertia rounding, B6, B7, every k-means stability row). Only the WITH-headings
  HDBSCAN and Ward stability rows move (up to 0.09 on the mean ARI), because their clusters were rebuilt from the saved
  first-iteration corpus; the conclusion (k-means far more stable) is unchanged.
- Tier 2 NLI: identical to git. Llama try5: 16 of 1,320 rows differ (vLLM not bit-exact on GPU); 12/24 checks pass in
  both, no verdict changes.
- Full rerun of the evening (`scripts/kuma/run_all.sh all`, fresh clone and environment, commit `3bcba22`, run folder
  `results/supplementary/reruns/rerun_20261212_2027_all_v3/`; a first evening run at 18:54 on commit `464303d` is not
  kept in git): the Tier 1 corpus rebuilt from the 24 raw texts is identical to the saved one
  (3,778 units, same texts, same order); B3, B6 and B7 identical. The same three files differ as in the morning rerun,
  on nearly the same rows: `clustering_summary.csv` (5 of 19 rows), `clustering_summary_pairs.csv` (38 of 183) and
  `k/elbow_silhouette.csv` (28 of 42, as in the morning; 25 in the 18:54 run). These are the tables computed from the GPU embeddings
  (stability between seeds, inertia): floating-point noise of the embeddings on another run, not a code change; the
  conclusions (k-means the most stable, k = 12) are unchanged.
- Llama enforcement (v2): the model's own provision level is 0 on 1,306 of 1,320 rows; 223 of the 235 rows with final
  enforcement > 0 get it from the law level (`results/tier2/method_runs/llama_try5/enforcement_check/`). Limit for the report.
