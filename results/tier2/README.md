# Tier 2 results — person B (NLI and Llama)

Scores in the shared format (`provision_id, dimension, method, relevant, strength, breadth, enforcement,
enforcement_text, enforcement_source, evidence_*, confidence, notes`), one row per provision x dimension.

Input: `provisions_v3/provisions.csv` (A), 1,320 rows (24 texts x 11 dimensions x top 5).
Same rows, order and texts as Sara's file; B's copy was rebuilt on Kuma with A's code.

| Folder | Method | Settings | Use |
|---|---|---|---|
| `nli/` | M2 zero-shot NLI | DeBERTa-v3-large-mnli-fever-anli-ling-wanli (English), mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (originals); cue hypotheses (`src/tier2/nli_cues.yaml`), prob mode entail3, cue threshold 0.9, relevance threshold 0.5 (codebook) | final |
| `llama_try5/` | M4 Llama 3.1 8B Instruct | bf16, vLLM 0.8.5 on Kuma (L40S); Sara's shared prompt **try5** (codebook 2026-12-05) and checks, unchanged; temperature 0, seed 0, JSON, up to 3 retries | final (if try5 stays frozen) |
| `llama_v1/` | M4 Llama 3.1 8B Instruct | same, with the shared prompt **v1.0** | comparison only |

In each folder:
- `scores_<method>.csv`: all 1,320 rows, English text.
- `scores_<method>_original.csv`: the 275 rows of the 5 non-English texts, scored on `text_original` (V10).
- `validation_report/`: output of A's `src/tier2/validate.py`.

Notes:
- All three are validated on the TEST side of split_v1 (70 %). For NLI, `validation_report/` was rerun on the
  test rows on 5 December (scores kept only for the test provisions; nothing rescored).
- V10 is not in `validate.py`; computed separately: NLI α −0.31 to 0.22, Llama v1.0 0.20–0.28, try5 0.22–0.28.
- Scripts: `scripts/kuma/b_final.sbatch` (NLI), `scripts/kuma/b_llama_final.sbatch` and `llm_vllm_a.py` (Llama).

# Tier 2 results — person A (M1 rules and Qwen)

| Folder | Method | Settings | Use |
|---|---|---|---|
| `rules/` | M1 rules and lexicons | `src/tier2/m1_rules.py` (frozen 2026-12-02), English only | final |
| `qwen/` | M4 Qwen 2.5 7B Instruct | AWQ, vLLM on Colab (T4); shared prompt **try5**, frozen 2026-12-07; temperature 0, seed 0, JSON, up to 3 retries | final |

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
