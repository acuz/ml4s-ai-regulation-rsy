# Results: file, command, what it is

Run from the repository root. Seed: none of the commands below makes a random choice (they only read
existing scores), so no seed is needed; the scores themselves were produced with seed 0 (see README,
"Reproducibility"). Every command refuses to overwrite an existing output.

| File | Command | What it is |
|---|---|---|
| `results/tier2/<folder>/validation_report_v2/` for rules, qwen, nli, llama_try5, mistral, ws_validation (m3) | `python scripts/tier2/run_validation_all.py` | A1. V1, V2, V3, V5, V7, V8, V9, V11 of the six methods on the TEST side of split_v1 (`src/tier2/validate.py`); identical to `validation_report/`. Checks passed: rules 17/18, qwen 15/24, nli 11/18, llama 12/24, mistral 14/24, m3 21/24 |
| `results/tier2/v7_counts/v7_counts_<method>.csv` (rules, qwen, nli, llama_try5, mistral, m3) | `PYTHONPATH=src python scripts/tier2/v7_counts.py` | A2. V7 per edit CF1-CF9: rows and words edited, exclusions, tested rows, mean before / after, shares right / unchanged / wrong, specificity, moves on the other axes, transitions T<before><after>; 54/54 (method, edit) pairs equal `v7_per_transform.csv` |
| `results/tier2/index/<method>/` (rules, qwen, nli, llama, mistral, m3) | `python scripts/tier2/index_and_stri.py --scores results/tier2/<scores file> --provisions data/processed/tier2/provisions_v3/provisions.csv --codebook docs/tier2/codebook.yaml --out results/tier2/index/<method> --method <method> --stri data/external/oecd_stri/oecd_digital_stri_2014_2025.csv --stri-country-col REF_AREA --stri-value-col OBS_VALUE --stri-year-col TIME_PERIOD --stri-filter "MEASURE=STRI"` | A3. Index per jurisdiction (`index.csv`), jurisdiction x dimension (`results.csv`), instrument x dimension, OECD Digital STRI comparison (`stri_comparison.csv`, `stri_summary.txt`) and figures. Scores files: `rules/scores_rules.csv`, `qwen/scores_qwen.csv`, `nli/scores_nli.csv`, `llama_try5/scores_llama.csv`, `mistral/scores_mistral.csv`, `ws/scores_ws.csv` (m3) |
