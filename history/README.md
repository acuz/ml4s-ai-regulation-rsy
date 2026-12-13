# History: files kept for the record, not used by the final results

Moved here on 12 Dec 2026 (team agreement), with their original paths under `history/`. Nothing in `src/`,
`scripts/` or `results/` reads them; `scripts/recompute_all.py` gives the same results with or without them.

| File | What it was | Replaced by |
|---|---|---|
| `notebooks/tier2/m4_qwen.ipynb` | first Qwen runs (Ollama), tries of the shared prompt; drew the V5 sample | `notebooks/gpu/tier2_qwen_final.ipynb`; the V5 sample is made by `scripts/tier2/make_validation_inputs.py` (identical file) |
| `notebooks/tier2/m4_llm_tries.ipynb`, `m4_try4_colab.ipynb`, `m4_try5_colab.ipynb` | prompt tries 1-5 of the LLMs on Colab (history of the prompt, for the appendix) | the frozen prompt try5 (codebook changelog 2026-12-05) |
| `scripts/tier2/pack_colab.sh` | packed the repository for `m4_llm_tries.ipynb` | — |
| `scripts/tier2/run_llm_all.py` | all LLM steps of one method, as `m4_qwen.ipynb` | `notebooks/gpu/tier2_qwen_final.ipynb`, `scripts/kuma/llm_vllm_a.py` |
| `scripts/queue_k23_*.sh` | local queues of early Method 3 runs (k = 23 reads, wide mode) | `notebooks/gpu/tier1_pipeline.ipynb` (k = 12) |
| `results/tier1/baselines/` | first run of the Tier 1 baselines (B6), without the Method 3 rows | `results/tier1/baselines_m3/` (same command plus `--m3-run`) |

The scripts here were written for their old place (paths relative to `scripts/`); run them from a checkout of
the commit before the move if needed (`git log -- history/`).

Moved here on 13 Dec 2026 (cleanup of the final version):

| File | What it was | Replaced by |
|---|---|---|
| `src/gold_ari.py`, `src/titles.py`, `src/evaluate.py`; `data/processed/m3/eu_ai_act_gold/`, `data/processed/titles/` | early Tier 1 comparisons: gold-label ARI on the EU AI Act, dimensions from the headings only, metrics and API costs | the grid validation (`scripts/tier1/validate_grid.py`) and the baselines (`scripts/tier1/baselines_grid.py`) |
| `docs/tier2/00_common_base.tex`, `WP_A.tex`, `WP_B.tex`, `WP_C.tex`, `m1_reference.py` | work-package briefs of 2 Dec and the first M1 sketch | `docs/tier2/codebook.yaml`, `docs/tier2/validation_protocol.tex`, `src/tier2/m1_rules.py` |
| `notes/gold_ari_eu_ai_act.md`, `m3_comparison.md`, `team_summary_method3.md`, `tier1_overview.md`, `week_method3_report.tex` | Tier 1 working notes and the weekly report | `notebooks/tier1.ipynb`, `results/tier1/FACTS_B.md`; the other notes moved to `docs/tier1/` |
| `notebooks/tier1/m3_review.ipynb` | the human review of rc applied by code (A8) | `notebooks/tier1.ipynb`, Section 5 (same code, `src/tier1/review.py`) |
| `README_tier1.md` | how to run the Tier 1 notebook | `README.md` and the first cells of `notebooks/gpu/tier1_pipeline.ipynb` |
| `results/tier2/final/baseline_*/` | trivial baselines computed before the law level moved to aggregation (11 Dec) | rerun on 13 Dec: `results/tier2/final/baseline_*/` |
| `results/tier2/supplementary/rules_ablation/` | M1 ablation, same date issue | rerun on 13 Dec, same path |
| `results/supplementary/v13_variants/` | V13 variants, same date issue | rerun on 13 Dec, same path |
