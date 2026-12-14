# Facts sheet — part C (Rania): Mistral, M3, index robustness, bootstrap, Tier 1 "all" run

Every number: its file, its command, its seed. Run from the repository root. Seed 0 everywhere (Mistral run,
Snorkel label model, held-out split, bootstrap). Score sets: **final** = `results/tier2/final/scores/<method>/`
(codebook changelog 2026-12-11: enforcement per provision, law level at aggregation, rules v3); **frozen** = the
scores of 7 December (rules v2), kept for comparison. All commands refuse to overwrite an existing output.

## C1 · Tier 1, Method 3 on "all" without titles (`results/tier1/m3/all_noheadings/`)
Saved run `data/processed/m3/all_notitles/` (laws + abstracts, mpnet + gc, k-means k = 12, seeds 0-2, Qwen 2.5 7B,
30 November, `notebooks/gpu/tier1_pipeline.ipynb`); review `docs/tier1/crr_review_decisions_all_notitles.md` → 10 dimensions.
Validated with the A9 rule (cosine ≥ 0.5, many-to-many, recall at 11 / 18 / 23, precision; mean and min-max over seeds).
Command: `PYTHONPATH=src python scripts/tier1/validate_grid_all.py` (deterministic).

| Round | Dimensions (mean) | Recall 11 | Recall 18 | Recall 23 | Precision 11 |
|---|---|---|---|---|---|
| r0 | 10.3 | 0.36 (0.27–0.45) | 0.20 (0.17–0.22) | 0.25 (0.22–0.26) | 0.90 (0.90–0.91) |
| rc | 9.3 | 0.33 (0.27–0.36) | 0.22 (0.17–0.28) | 0.26 (0.22–0.30) | 0.75 (0.56–0.89) |
| r1 | 9.0 | 0.43 (0.36–0.45) | 0.37 (0.33–0.39) | 0.38 (0.35–0.39) | 0.89 (0.88–0.90) |
| reviewed (one list) | 10 | 0.45 | 0.39 | 0.39 | 0.90 |

Next to laws without headings (A9, `results/tier1/m3/validation_summary.csv`, recall 11 / 18 / 23, precision 11):
r0 0.39 / 0.20 / 0.22 / 0.97, rc 0.36 / 0.15 / 0.20 / 0.82, r1 0.48 / 0.33 / 0.35 / 0.91. Adding the abstracts gives
about the same recall at level 11 (0.43 vs 0.48 at r1) and a higher recall at 18 and 23 (0.37 / 0.38 vs 0.33 / 0.35):
same picture, so the laws corpus stays the main run. Same order in both corpora: rc below r0, r1 highest.

## C2 · Bootstrap 95 % intervals (`results/tier2/final/bootstrap/`)
Command: `PYTHONPATH=src python scripts/tier2/bootstrap.py` (final set, 1,000 draws, seed 0). Checks on the TEST side;
units resampled with replacement (edits for V7, known pairs for V8, rows for V9). Every point value equals
`validation_summary.csv` (asserted in the script). File `checks_ci.csv`.

| Method | V7 right | V7 specificity | V8 score | V9 AISR ≤ 1 | V9 off-topic |
|---|---|---|---|---|---|
| rules (v3) | 0.91 [0.88–0.94] | 0.85 [0.81–0.89] | 0.95 [0.86–1.00] | 1.00 [1.00–1.00] | 0.90 [0.85–0.94] |
| nli | 0.11 [0.07–0.16] | 0.91 [0.86–0.94] | 0.95 [0.82–1.00] | 0.64 [0.53–0.74] | 0.92 [0.87–0.96] |
| qwen | 0.27 [0.20–0.34] | 0.65 [0.57–0.72] | 1.00 [1.00–1.00] | 0.95 [0.90–0.99] | 0.85 [0.79–0.90] |
| llama | 0.34 [0.29–0.39] | 0.78 [0.74–0.82] | 0.45 [0.23–0.68] | 0.99 [0.96–1.00] | 0.20 [0.14–0.26] |
| mistral | 0.26 [0.22–0.30] | 0.72 [0.67–0.77] | 1.00 [1.00–1.00] | 0.96 [0.91–1.00] | 0.07 [0.03–0.11] |
| m3 | 0.62 [0.57–0.68] | 0.82 [0.77–0.87] | 0.86 [0.73–1.00] | 0.97 [0.94–1.00] | 0.94 [0.91–0.97] |
| baseline constant | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| baseline bm25_rank | 0.00 | 1.00 | 0.23 [0.09–0.41] | 0.57 [0.45–0.68] | 1.00 |
| baseline random | 0.35 [0.27–0.44] | 0.07 [0.03–0.12] | 0.45 [0.27–0.64] | 0.83 [0.75–0.91] | 0.62 [0.55–0.69] |

Readings: the V7 interval of the rules (0.88–0.94) is far from every other method (M3 0.57–0.68, LLMs ≤ 0.39): the
choice of the method kept does not depend on sampling. Thresholds inside the interval (`ci_contains_threshold`):
rules V9 off-topic (0.90 vs 0.85–0.94), nli V9 off-topic, qwen V9 AISR, llama V7 specificity, m3 V7 specificity and V8.
V8 has only 22 pairs: intervals of ±0.1–0.2.

Index (file `index_ci.csv`, figure `index_bootstrap.png` = F2): within each text × dimension, the 5 retrieved
provisions are resampled with replacement and the index recomputed as `index_and_stri.py` (point value asserted equal).
Rules (final), index [interval], rank [interval]: EU 0.91 [0.87–0.91] rank 1 [1–1] · Italy 0.71 [0.41–0.70] 2 [2–4] ·
China 0.70 [0.53–0.70] 3 [2–3] · Korea 0.54 [0.30–0.54] 4 [3–6] · US-Texas 0.47 [0.23–0.47] 5 [4–6] ·
Brazil 0.41 [0.25–0.41] 6 [4–6] · US 0.23 [0.14–0.23] 7 [7–7] · Japan 0.12 [0.00–0.12] 8 [8–8].
EU first and US / Japan last in every draw; the middle (Italy, China, Korea, Texas, Brazil) can swap.

Index, 95 % CI over the dimensions (columns `dim_*`, grey bars of F2): the index is a mean over 11 dimensions, so the
11 per-dimension scores are resampled with replacement (same draw for every jurisdiction, own seed [0, 1]); a standard
percentile CI of a mean, centred on the index. Rules (final), index [CI], rank [CI]: EU 0.91 [0.86–0.95] 1 [1–1] ·
Italy 0.71 [0.52–0.86] 2 [2–4] · China 0.70 [0.55–0.78] 3 [2–5] · Korea 0.54 [0.32–0.75] 4 [3–6] ·
US-Texas 0.47 [0.22–0.73] 5 [3–7] · Brazil 0.41 [0.38–0.45] 6 [4–6] · US 0.23 [0.17–0.29] 7 [6–8] ·
Japan 0.12 [0.00–0.25] 8 [7–8]. EU first in every draw; Texas and Korea, which regulate few dimensions strongly, have
the widest intervals; Brazil's is narrow because its one text (a proposal, weight 0.5) caps every dimension at 0.5.
Added on 14 December after the TA check-in (intervals on the index); the provision columns are unchanged.

## C4 · M3, Mistral, V6 and V12 rerun from the repository
Commands: `PYTHONPATH=src python scripts/tier2/run_m3_agreement.py --set final --steps agreement` →
`results/tier2/final/agreement_final/`; same with `--set frozen` → `results/tier2/method_runs/agreement_frozen/`;
`PYTHONPATH=src python scripts/tier2/run_m3_agreement.py --set frozen --steps m3` → `results/tier2/method_runs/m3_frozen/`
(needs bge-m3, computed and saved to `data/processed/tier2/emb_bge_m3.npy` if missing; not committed, so the M3 row
below is to confirm with the real embeddings). Each folder has
`command.json` with the comparison log.

| Check | Result |
|---|---|
| Index of the six methods vs `index_and_stri.py` (final and frozen) | max difference ≤ 5.2e-4 (rounding of `aggregate.py`), same ranks |
| V6 (frozen) vs `aggregation/agreement_v2_*.csv` | identical (max difference 0.0000) |
| Index (frozen) vs `aggregation/index_v2_*.csv` | identical |
| V12 (frozen) vs `aggregation/v12_v2_*.csv` | 29/30 ρ identical, same pass/fail; llama "mean over provisions" 0.905 → 0.952 (law level at aggregation) |
| M3 (frozen inputs) vs `results/tier2/method_runs/ws/scores_ws.csv` | relevant and enforcement_text identical; strength / breadth differ only on rows where every LF abstains (filled by the bge-m3 classifier) — to confirm with the real embeddings; enforcement now per provision (changelog 2026-12-11) |
| Mistral | validation reproduced by `run_validation_all.py` (A1); scores need a GPU: `notebooks/gpu/tier2_mistral_final.ipynb` |

V6, final set, TEST rows (α strength · breadth · enforcement, pass ≥ 0.67): all six methods 0.30 · 0.24 · 0.26;
three LLMs 0.40 · 0.21 · 0.19; Llama–Mistral 0.59 · 0.47 · 0.05; rules–M3 0.75 · 0.71 · 0.55 (not independent).
Enforcement agreement drops from the frozen set (all methods 0.43) because enforcement is now per provision.
V12, final set: 5/5 for qwen, llama, M3; 4/5 for rules v3 (soft weight 1, ρ 0.76), nli (0.43), mistral (0.60);
Brazil (a proposal) moves most.

## Mistral 7B (M4, person C)
`results/tier2/method_runs/mistral/` (frozen) and `results/tier2/final/scores/mistral/` (final). Model
`solidrust/Mistral-7B-Instruct-v0.3-AWQ`, vLLM on Colab T4, prompt try5, temperature 0, seed 0, JSON, ≤ 3 retries.
Mistral rejects the system role ("Conversation roles must alternate"): system and user prompts are merged into one
user message (`notebooks/gpu/tier2_mistral_final.ipynb`, cell 2b). Checks: 14/24 frozen, 11/24 final (V5 rerun
enforcement 0.79 and V11 enforcement fail once enforcement is per provision). V10 same content
`results/tier2/method_runs/mistral/validation_report/v10_summary.csv`: α 0.56 / 0.29 / 0.52, same relevance 100 % (n = 275).

## M3 weak supervision (person C)
Code `src/tier2/m3_ws.py`, `src/tier2/aggregate.py`; scores `results/tier2/method_runs/ws/` (frozen) and
`results/tier2/final/scores/m3/` (final, converted, not rerun). 7 labeling functions (rules, NLI, LLM majority
≥ 2 of 3, prohibition → S 3, soft → S 1, high-risk → B 2, fine → E 3), Snorkel LabelModel per target (500 epochs,
seed 0); M3 scores = label-model output; logistic regression on bge-m3 + dimension one-hot (80 % of each text's
provisions) fills rows where every LF abstains and is reported on the 20 % held out (κ 0.35–0.50, `ws/end_vs_label.csv`).
LLM majority votes relevant on 81 % of rows; relevance = rules on 99 % of rows where the rules vote (`ws/lf_summary.csv`).
Validation: `results/tier2/method_runs/ws_validation/` (`scripts/tier2/m3_validation.py`, label model fitted once on the 1,320
provisions, applied to the validation inputs): 21/24.

## Choices and their reasons
- Bootstrap units = the units each check counts (edits, pairs, rows); 1,000 draws, percentile interval, seed 0.
- Index bootstrap resamples provisions inside each text × dimension: the index depends on which 5 provisions were
  retrieved. Dimensions and texts are fixed by design, so they are not resampled.
- M3 scores = label model, not the end model (v1 end model predicted relevant on 169 / 1,320 rows only).
- Law level applied at aggregation in `aggregate.py` (as `index_and_stri.py`, changelog 2026-12-11); ties between
  texts with the same weighted score go to the first instrument id (reproducible per-axis columns).

## Known limits
- A bootstrap of a maximum is biased downwards: the index interval can lie below the index (a draw can miss the
  strongest provision). Read it as the spread when part of the retrieved provisions is missing.
- Final M3 (`results/tier2/final/scores/m3/`) was built with rules v2 as a labeling function, while the final rules are v3.
  `run_m3_agreement.py --set final --steps m3` reruns it with rules v3 (group decision: keep or rerun).
- Mistral merged system + user prompt: same text as Qwen and Llama, different chat format.
- vLLM version of the Mistral run not recorded (latest pip version at run time).
- M3 has no V10 (the rules and the lexicon LFs only read English).

## Scripts added to the repository
`scripts/tier2/bootstrap.py` (C2), `scripts/tier2/run_m3_agreement.py` (C4), `scripts/tier1/validate_grid_all.py`
(C1), `notebooks/gpu/tier2_mistral_final.ipynb` (Mistral run, Colab), change in `src/tier2/aggregate.py`
(law level at aggregation, deterministic ties).
