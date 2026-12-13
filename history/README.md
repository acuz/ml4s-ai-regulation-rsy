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
