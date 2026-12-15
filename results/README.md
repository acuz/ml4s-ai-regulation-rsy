# Where each number of the report comes from

Every table and figure of the report, with the file that holds its numbers and the notebook section that shows
them. Paths are relative to the repository root. `T1 §n` and `T2 §n` are sections of
[`notebooks/tier1.ipynb`](../notebooks/tier1.ipynb) and [`notebooks/tier2.ipynb`](../notebooks/tier2.ipynb).
The command and seed that made each file are in [`docs/RESULTS.md`](../docs/RESULTS.md).
`python scripts/recompute_all.py --work <new folder>` recomputes the CPU files and compares them with git.

## Tier 1

| Report | File | Notebook |
|---|---|---|
| Table I (corpus by bloc and status), Table IV (the 24 texts) | `results/tier1/corpus_stats.csv`, `corpus_stats_by_text.csv`; status: `docs/tier2/codebook.yaml` (`instruments`, field `binding`); abstracts: `data/processed/m3/all_notitles/corpus.csv` | T1 §1 |
| Fig. 1a (stability per method and embedding) | `results/tier1/clustering_summary.csv` (corpus `laws_noheadings`) | T1 §4 |
| Fig. 1b, Fig. 6 (choice of k) | `results/tier1/k/k_sensitivity.csv`, `k/elbow_silhouette.csv` | T1 §3 |
| Table II (what each CRR step adds) | Found, Prec.: `results/tier1/baselines_grid/summary.csv` (level 11); Seeds: ARI of `data/processed/m3/laws_nohead/rounds/mpnet_kmeans_k12/{r0,rc,r1}/seed*/labels.npy`; With headings: `results/tier1/m3/validation_summary.csv` | T1 §7 |
| Section III-E (headings add 1.3 groups) | same files as Table II | T1 §7 |
| Review decisions | `docs/tier1/crr_review_decisions.yaml` → `results/tier1/m3/review/reviewed.json` | T1 §5 (rerun) |
| Table VI, Fig. 7 (Tier 1 approaches) | `results/tier1/baselines_grid/summary.csv`; Strict and ARI: `results/tier1/baselines_m3/summary.csv` (threshold 0.5) | T1 §8 |
| Table VII (recall at 11/18/23 levels) | `results/tier1/m3/validation_summary.csv`, `m3/all_noheadings/validation_summary.csv` | T1 §7 |
| Table VIII (the 11 dimensions) | `results/tier1/dimensions_final.csv` (same labels in `docs/tier2/codebook.yaml`) | T1 §6 |
| Table IX (reference grid) | `GRID`, `GRID_18` in `src/tier1/crr.py`; articles: `docs/tier1/ai_regulation_dimensions.pdf` | — |
| Appendix B-E (Tier 1 time) | `data/processed/m3_colab_ollama/times.csv` (sum 7.3 h), `times_table18.csv` | — |

## Tier 2

| Report | File | Notebook |
|---|---|---|
| Abstract, Fig. 3 (enforcement within 1 level of the expert) | before: `results/tier2/final/v13/v13_agreement.csv`; after: `results/tier2/final/scores/summary.csv`; rules after (v2, enforcement per provision): `results/supplementary/v13_variants/v13_variants.csv` (row `rules`, `provision_enforcement`); 33 of 35 items: `results/tier2/final/v13/v13_items.csv` (column `excluded_reason`) | T2 §7 |
| Section IV-A (1,320 pairs, 30/70 split) | `data/processed/tier2/provisions_v3/provisions.csv`, `data/processed/tier2/split_v1/split_summary.csv` | T2 §1 |
| Table XVI (rules ablation) | `results/tier2/supplementary/rules_ablation/m1_ablation.csv` | T2 §7 |
| Table III (methods on the test split) | checks and κ: `results/tier2/final/scores/summary.csv`; baseline: `results/tier2/final/baseline_constant/validation_report/validation_summary.csv`; STRI ρ: `results/tier2/final/scores/<method>/index/stri_summary.txt` (line `without US-Texas: n=7`); rules κ v2 vs v3: `results/tier2/method_runs/rules_v3/v13_rules_v2_vs_v3.csv` | T2 §3, §7, §8 |
| Fig. 2 (V7 and V9 with intervals) | `results/tier2/final/bootstrap/checks_ci.csv` | T2 §3 |
| Section IV-D (ρ between methods 0.81–0.98) | computed from `results/tier2/final/scores/<method>/index/index.csv` | T2 §4 |
| Fig. 4 (index with intervals), Section IV-F | `results/tier2/final/bootstrap/index_ci.csv` (provisions: `ci_low`, `ci_high`; dimensions: `dim_ci_low`, `dim_ci_high`), `results/tier2/final/scores/rules/index/index.csv` | T2 §4 |
| Table XIX (ranks) | `results/tier2/final/scores/<method>/index/index.csv` | T2 §4 |
| V6, V12 (Section IV-D, IV-F) | `results/tier2/final/agreement_final/agreement_final.csv`, `v12_final.csv` | T2 §6 |
| V10 (translation) | `results/tier2/final/v10/v10_summary.csv`, `v10_per_language.csv` | T2 §7 |
| Section IV-E (rules v2 vs v3 on the expert items) | `results/tier2/method_runs/rules_v3/v13_rules_v2_vs_v3.csv` | T2 §7 |
| Trivial baselines (Appendix D-B) | `results/tier2/final/baseline_{constant,random,bm25_rank}/validation_report/validation_summary.csv` | T2 §3 |
| Fig. 5 (pipeline) | no data: drawn in the report | — |
| Table V (settings): retrieval variants | `results/tier2/supplementary/retrieval_check_v2/{all,core50}/retrieval_check.csv` | T2 §10 |
| Table V: split, bootstrap, NLI, LLM, label model | `data/processed/tier2/split_v1/`, `results/tier2/final/bootstrap/command.json`, `scripts/kuma/b_final.sbatch`, `docs/tier2/codebook.yaml`, `src/tier2/m3_ws.py` | — |
| Table X (codebook scale) | `docs/tier2/codebook.yaml` | T2 §1 |
| Table XI (the 13 checks), Table XII (V7 edits) | `docs/tier2/validation_protocol.tex`; edits: `src/tier2/counterfactuals.py` | — |
| Table XIII (checks failed) | `results/tier2/final/scores/summary.csv` (column `failed`) | T2 §3 |
| Table XVII (LLM prompt versions) | `results/tier2/supplementary/qwen_tune_tries/` | T2 §10 |
| Table XVIII (rules v3 tries) | `data/processed/tier2/scores_rules_v3/tune/tries.csv` | T2 §10 |
| Table XIV (V3, worked examples one by one) | `results/tier2/final/scores/{rules,qwen}/validation_report/v3_calibration.csv` | T2 §3 |
| Table XV (V7 edit by edit, six methods) | `results/tier2/final/scores/<method>/validation_report/v7_per_transform.csv` (right × tested) | T2 §3 |
| Appendix D-B (V8, 21 of 22 orderings for the rules) | `results/tier2/final/scores/rules/validation_report/v8_orderings.csv` (level `score`) | — |
| Table XX (index of the rules: S/B/E, two intervals) | `results/tier2/final/scores/rules/index/index.csv`, `results/tier2/final/bootstrap/index_ci.csv` | T2 §4 |
| Table XXI (index of the other methods, STRI) | `results/tier2/final/scores/<method>/index/index.csv`, `results/tier2/final/scores/rules/index/stri_comparison.csv` | T2 §4 |
| Fig. 8 (profile per dimension) | `results/tier2/final/scores/rules/index/results.csv` (column `score`) | T2 §4 |
| Table XXII (V4 retrieval variants) | `results/tier2/supplementary/retrieval_check_v2/{all,core50}/retrieval_check.csv` (rows `ALL`) | T2 §10 |
| Tables XXIII–XXVI (why each choice) | Table XVI: `results/tier2/supplementary/rules_ablation/m1_ablation.csv`; V12: `results/tier2/final/agreement_final/v12_final.csv`; expert: `results/tier2/final/scores/summary.csv`; V4: as Table XXII | — |
| Appendix B-E (reruns) | `results/supplementary/reruns/rerun_20261212_v3/` | — |

## Folders

- `tier1/`: Tier 1 results (`m3/` = the CRR runs).
- `tier2/final/`: what the report uses (final v3 scores, bootstrap, agreement, V10, V13, baselines).
- `tier2/method_runs/`: the method runs as produced (v2 scores, tries).
- `tier2/supplementary/`: extra analyses (ablation, retrieval check, prompt tries).
- `supplementary/`: experiments not adopted and the cluster reruns.
