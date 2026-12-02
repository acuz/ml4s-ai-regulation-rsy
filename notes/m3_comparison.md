# Method 3 — comparison to choose the final run

Date: 2026-11-25. Metrics in `data/processed/m3/comparison_rounds.csv` and `comparison_validation_r1.csv`.

Pipeline: cluster (k-means, k=12) → LLM rules → consensus on rules (≥2/3 seeds) → review → refine (r1).

## Stability of final dimensions (ARI between seeds, r1)

| Corpus | mpnet | BGE | E5 |
|---|---|---|---|
| **Laws** | **0.46** | 0.18 | 0.06 (seed1 empty taxonomy — flaky) |
| Abstracts | 0.20 | 0.14 | 0.16 |
| All (+gc) | 0.20 | 0.27 | 0.23 |

## Grid coverage / precision (r1, level 11, mean)

| Corpus | mpnet | BGE | E5 |
|---|---|---|---|
| **Laws** | **0.55–0.64 / ~0.92** | 0.55 / 0.92 | 0.55 / 0.91 (1 seed) |
| Abstracts | 0.45 / 0.90 | 0.36–0.45 / 0.80–0.89 | 0.36–0.45 / 0.89–1.0 |
| All (+gc) | **0.64 / 0.92–1.0** | 0.55–0.64 / 0.92–1.0 | 0.64 / 1.0 |

## Recommendation

**Final method for the dimensions: laws + mpnet + k-means + full pipeline (r1).**

Why:
1. Highest stability after review (ARI 0.46 vs ≤0.27 elsewhere).
2. Strong grid coverage on laws (up to 64%) with high precision.
3. Laws-only matches the Tier-2 use case (scoring legal texts), without abstracts drowning the vocabulary.
4. All+gc matches coverage but is less stable and mixes research noise.

Use `data/processed/m3/laws/rounds/mpnet_kmeans_k12/r1/` (prefer seed1 or seed2: 13 dims, coverage 0.64) or the reviewed list in `laws/reviewed.json` as the canonical dimension set.
