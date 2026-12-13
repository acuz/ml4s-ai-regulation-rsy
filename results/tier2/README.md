> Start with [`results/README.md`](../README.md), which maps every table and figure of the report to its file.
> The folders named below are in `method_runs/` (the runs as produced) unless the path says `final/`.

# Tier 2 results — person B (NLI and Llama)

**Final scores: version v3** (team decision of 12 Dec; `src/tier2/scoring_version.py`, default `TIER2_VERSION=v3`):
`final/scores/<method>/` for the six methods (rules = rules v3), with `final/scores/summary.csv`.
The method folders below (in `method_runs/`: `nli/`, `llama_try5/`, `rules/`, `qwen/`, ...) hold the v2 scores of 7-8 Dec (deck of
9 Dec), reproduced with `TIER2_VERSION=v2`. The index is the same in both versions.

Scores in the shared format (`provision_id, dimension, method, relevant, strength, breadth, enforcement,
enforcement_text, enforcement_source, evidence_*, confidence, notes`), one row per provision x dimension.

Input: `provisions_v3/provisions.csv` (A), 1,320 rows (24 texts x 11 dimensions x top 5).
Same rows, order and texts as Sara's file; B's copy was rebuilt on Kuma with A's code.

| Folder | Method | Settings | Use |
|---|---|---|---|
| `nli/` | M2 zero-shot NLI, scoring v2 | DeBERTa-v3-large-mnli-fever-anli-ling-wanli (English), mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (originals); cue hypotheses (`src/tier2/nli_cues.yaml`), prob mode entail3, cue threshold 0.9, relevance threshold 0.5 (codebook) | v2 |
| `llama_try5/` | M4 Llama 3.1 8B Instruct | bf16, vLLM 0.8.5 on Kuma (L40S); Sara's shared prompt **try5** (codebook 2026-12-05) and checks, unchanged; temperature 0, seed 0, JSON, up to 3 retries, scoring v2 | v2 |

**Final version: v3** (team decision of 12 Dec): `final/scores/nli/` and `final/scores/llama/`,
the same model answers with each provision's own enforcement level (law level at aggregation; codebook changelog
2026-12-11 and 2026-12-12). `nli/` and `llama_try5/` are the v2 scores (deck of 9 Dec), kept with
`TIER2_VERSION=v2`. The raw answers, originals, V10 and `enforcement_check/` below are the same for both versions.

In each folder:
- `scores_<method>.csv`: all 1,320 rows, English text.
- `scores_<method>_original.csv`: the 275 rows of the 5 non-English texts, scored on `text_original` (V10).
- `validation_report/`: output of A's `src/tier2/validate.py`.

Notes:
- Both are validated on the TEST side of split_v1 (70 %). For NLI, `validation_report/` was rerun on the
  test rows on 5 December (scores kept only for the test provisions; nothing rescored).
- V10 on the same content (codebook 2026-12-07): `scores_<m>_v10_segments.csv` = the method on the English translation
  of the whole original segment (`text_en` of A's provisions_v10.csv; NLI with the multilingual model, as the originals;
  Llama try5, context 16k), compared with `scores_<m>_original.csv` with the logic of A's `scripts/tier2/v10_originals.py`
  -> `validation_report/v10_summary.csv`, `v10_strength_differs.csv` (n = 275).
  NLI α 0.56 / 0.64 / 0.49, same relevance 84 %; Llama try5 α 0.65 / 0.41 / 0.63, same relevance 94 % (threshold 0.67).
  The earlier comparison (original segment vs short English provision) gave α around 0.2 for every method.
- Scripts for V10: `scripts/kuma/b_v10_segments.sbatch`, `llm_vllm_a.py --score-file`.
- Scripts: `scripts/kuma/b_final.sbatch` (NLI), `scripts/kuma/b_llama_final.sbatch` and `llm_vllm_a.py` (Llama);
  `scripts/kuma/collect_b.py` rebuilds these folders from the job outputs and compares them with git.

# Tier 2 results — person A (M1 rules and Qwen)

| Folder | Method | Settings | Use |
|---|---|---|---|
| `rules/` | M1 rules and lexicons | `src/tier2/m1_rules.py` (frozen 2026-12-02), English only | | v2 (v3: `rules_v3/`) |
| `qwen/` | M4 Qwen 2.5 7B Instruct | AWQ, vLLM on Colab (T4); shared prompt **try5**, frozen 2026-12-07; temperature 0, seed 0, JSON, up to 3 retries | | v2 |

Same layout as above, plus `validation/` (scores of the calibration examples, irrelevant controls and
counterfactuals) and `v5/` (rerun, and for Qwen reverse_fewshot and paraphrase). Validated on the TEST side of
split_v1 with `src/tier2/validate.py`: rules 17/18 checks (V9 irrelevant 0.89 fails), Qwen 15/24.

V10 for Qwen (`qwen/validation_report/v10_*.csv`, `scripts/tier2/v10_originals.py`, codebook changelog 2026-12-07):
- `text_original` is the whole original segment, median 7 times longer than `text_en`, so "original vs
  `text_en`" compares different texts: α 0.21 / 0.13 / 0.38 (`v10_provision_vs_segment_*.csv`).
- Same content: `scores_qwen_v10_segments.csv` = Qwen on the English translation of the same segments
  (`scripts/tier2/make_v10_segments.py`), vs `scores_qwen_original.csv`: α strength 0.71, breadth 0.63,
  enforcement 0.70 (n=275; `v10_summary.csv`), same relevance judgement 87 %.
- With the same script on B's files (original vs `text_en`, n=275): NLI α −0.06 / 0.06 / 0.02, Llama try5
  0.28 / 0.26 / 0.32. To compare like with like, score `text_en` of `v10_segments/provisions_v10.csv`
  (built by `make_v10_segments.py`, not in git: it holds the law texts).
