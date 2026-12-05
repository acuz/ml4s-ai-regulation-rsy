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
- Llama is validated on the TEST side of split_v1 (70 %); NLI on all validation inputs. To be made equal.
- V10 is not in `validate.py`; computed separately: NLI α −0.31 to 0.22, Llama v1.0 0.20–0.28, try5 0.22–0.28.
- Known issues in the shared code (affect every method): Chinese text is not split on "。" (Llama V10,
  evidence on Chinese originals); counterfactual CF6 also edits "high-risk AI systems".
- Scripts: `scripts/kuma/b_final.sbatch` (NLI), `scripts/kuma/b_llama_final.sbatch` and `llm_vllm_a.py` (Llama).
