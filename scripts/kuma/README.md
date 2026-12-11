# GPU jobs on a SLURM cluster (EPFL Kuma): part B and the GPU steps of Tier 2

Every job runs from a fresh clone of this repository: no other folder, no second checkout. The jobs read their inputs
from `data/processed/` (in git) and write into new folders under `data/processed/`, never into `results/`. The
committed results in `results/` were copied from those folders (table below), so a rerun can never overwrite them.

## 1. Setup (once, on the login node, which has internet)

```bash
git clone https://github.com/acuz/ml4s-ai-regulation-rsy.git && cd ml4s-ai-regulation-rsy
mkdir -p logs                                   # SLURM writes the job logs there (gitignored)
bash scripts/kuma/setup_kuma.sh                 # .venv with vLLM 0.8.5.post1, transformers 4.51.3, ... (~10 min)
source scripts/kuma/env.sh
hf auth login                                   # READ token, after accepting the Llama 3.1 licence on huggingface.co
python scripts/kuma/download_models.py --tier1 --provisions   # NLI, Llama, embedding models -> /scratch (~20 GB)
python scripts/download_laws.py --dest data     # raw law texts (only a_provisions.sbatch needs them; see below)
```

- `scripts/kuma/env.sh` sets everything from the clone's location: `.venv` in the repository (`VENV` to change it),
  model caches in `/scratch/$USER/ml4s-ai-regulation-rsy` (`SCR` to change it), logs in `logs/`. It is sourced by
  every job; never put it in `~/.bashrc` (it runs `module purge`).
- `setup_kuma.sh` writes the exact package versions to `logs/pip_freeze_kuma.txt`: keep it with the results of a rerun.
- The jobs run offline (`HF_HUB_OFFLINE=1`): every model must be downloaded first.
- SLURM account `cs-433`, QOS `academic`, partition `l40s` are in the `#SBATCH` lines; adapt them on another cluster.

## 2. The jobs

Submit from the repository root: `sbatch scripts/kuma/<job>.sbatch`, then `squeue -u $USER` and
`tail -f logs/<job name>-<jobid>.out`. Each job checks its inputs and skips a step whose output already exists.

| Job | What | Output (new folder) | Committed copy |
|---|---|---|---|
| `b_tune_m2.sbatch` | how the NLI settings were chosen: `src/tier2/tune_m2.py` (section 4) | `data/processed/tier2/tuning_m2/` | not in `results/` (choice, not a result) |
| `b_final.sbatch` part 1 (`ONLY_NLI=1` for this part only) | M2 NLI, frozen settings, all 1,320 rows, originals, validation inputs, V5 paraphrase, `validate.py` | `data/processed/tier2/final_B_rel0.5/` | `results/tier2/nli/` |
| `b_final.sbatch` part 2 | Llama 3.1 8B, prompt v1.0 (comparison only) | `data/processed/tier2/llm_tries/llama/test/llama_bf16_final/` | `results/tier2/llama_v1/` |
| `b_llama_a.sbatch` | Llama tries on the tune side (prompt v1.0, plain and reasoning) | `data/processed/tier2/llm_tries/llama/tune/` | not in `results/` (tuning) |
| `b_llama_final.sbatch` | Llama 3.1 8B, frozen prompt try5: test side, all rows, originals, validation inputs, V5, `validate.py` | `data/processed/tier2/llm_tries/llama/test/llama_bf16_try5_final/` | `results/tier2/llama_try5/` (raw answers: `raw_answers/`) |
| `b_v10_segments.sbatch` | V10 same content: NLI and Llama try5 on the English segments | `data/processed/tier2/v10_segments/scores_*_v10_segments.csv` | `results/tier2/nli/`, `results/tier2/llama_try5/` |
| `b_tier1.sbatch` | Tier 1 part B: B3 corpus counts, B4 stability, B5 choice of k, B6 baselines (`README_TIER1_B.md`) | inputs: `data/processed/tier1/rebuild/` (gitignored); results: `$RES` | `results/tier1/` (`RES=results/tier1_rerun` to compare) |
| `a_provisions.sbatch` | Tier 2 provisions (person A's scripts): units, embeddings, hybrid retrieval | `data/processed/tier2/` (`T2_OUT=<new folder>` to compare) | `data/processed/tier2/provisions_v3/` (in git) |

Order for a full rerun: (`a_provisions` only to check the provisions) → `b_tune_m2` → `b_final` → `b_llama_final`
→ `b_v10_segments`; `b_tier1` is independent. To compare a rerun with the committed files, for example:
`diff <(sort data/processed/tier2/final_B_rel0.5/scores_nli.csv) <(sort results/tier2/nli/scores_nli.csv)`.
Even at temperature 0, another GPU or library version can change a few LLM answers: compare, do not expect identical files.

**Enforcement, until the group restores v2 in the code.** Commit `3516612` (11 Dec) changed the scoring code
(`src/tier2/common.py apply_backstop`, `src/tier2/llm_scoring.py to_row`, `src/tier2/m3_ws.py`): `enforcement` is now
the provision's own level, and the law level is applied only at aggregation. The committed v2 scores (the final
version) give each provision the law level. So a rerun from the current code gives a different `enforcement`
column (and V5, V7, V11 on enforcement); `enforcement_text`, the index and V8 are the same.

## 3. Llama: where the final enforcement comes from

`python scripts/tier2/llm_enforcement_check.py` (command in `docs/RESULTS.md`) compares the raw answers of the final
Llama run (`results/tier2/llama_try5/raw_answers/scores_llama.cache.jsonl`, the cache of the vLLM run) with the
committed scores. `enforcement_text` is exactly the model's answer on all 1,320 rows, and the model gives 0 on 1,306 of
them. Of the 235 rows whose final `enforcement` is above 0, 223 get it from the instrument's general enforcement level
(`enforcement_source = law`, codebook `enforcement.law_level_backstop`) and 12 from the model. For the report:
Llama's enforcement scores are almost entirely the law-level backstop.

## 4. Decisions about person B's files (11 Dec 2026)

| File | Decision | Why |
|---|---|---|
| `src/tier2/tune_m2.py` | kept, runs with `b_tune_m2.sbatch` | the only record of how the NLI settings were chosen (model, prob mode, cue threshold) |
| `src/tier2/fake_models.py` | kept | `tune_m2.py` uses its rule-based levels for the agreement with M1 on the dev sample; its fake models are only for tests without a GPU, never for reported numbers |
| `src/tier2/calibration_real.yaml` | kept | the 18 real calibration provisions (tune / test); `tune_m2.py` tunes on the 9 'tune' ones, `m2_nli.py --calib real_test` scores the others. Their labels were drafted by B and never validated by the team (`status: proposed`): a limit to state in the report, since the NLI settings were tuned on them |
| `scripts/kuma/b_tune_m2.sbatch` | new, replaces step 1 of `b_dev.sbatch` | runs only the tuning, from the repository root, on the dev sample in git (`dev_sample_v2`) |
| `b_dev.sbatch` (steps 2-3), `b_full.sbatch`, `b_llama_test.sbatch`, `src/tier2/llm_score.py`, `prompt_paraphrased.yaml`, `hypotheses_paraphrased.yaml`, `make_dev_sample.py`, `notebooks/tier2_B.ipynb`, the old `src/tier2/README.md` and `requirements.txt`, `README_KUMA.md` | moved to `_local_archive/` (gitignored, nothing deleted) | none produced a reported number: the final Llama runs use `llm_vllm_a.py` with the shared code (`src/tier2/llm_scoring.py`), and `b_full.sbatch` called an older interface of `validate.py`; keeping two LLM scorers would confuse readers |
| `src/tier2/codebook.yaml` (old draft copy) | moved to `_local_archive/` | `src/tier2/common.py` now defaults to the frozen `docs/tier2/codebook.yaml`; before, a run without `--codebook` read this draft |
| `counterfactuals_dev*.csv`, `dev_sample_fallback.csv` | moved to `_local_archive/` | development outputs of `b_dev.sbatch`, superseded by `data/processed/tier2/validation_inputs/` and `dev_sample_v2/` |
| all jobs | no `~/cs433`, no `~/cs433/ml4s-A` | the code used to live in two folders on Kuma (B's copy and A's branch); everything now runs from one clone |

NLI settings: `tune_m2.py` (3 Dec) chose DeBERTa-v3-large, cue hypotheses (`nli_cues.yaml`), `entail3`, cue
threshold 0.9 and relevance threshold 0.0. The relevance threshold was not kept: with 0.0 NLI judged almost every
provision relevant (V9 off-topic rejected 0 %), so the final runs use the codebook's `relevance.nli_threshold` 0.5.
`b_tune_m2.sbatch` uses `dev_sample_v2` (in git); the 3 Dec run used the dev sample available that day, so only
`tuning_dev.csv` can differ (the grids use the calibration examples only).
