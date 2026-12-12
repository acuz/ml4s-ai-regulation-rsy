# GPU jobs on a SLURM cluster (EPFL Kuma): part B and the GPU steps of Tier 2

Every result of person B (Tier 1 B2–B7, Tier 2 NLI and Llama) comes from a script in this folder, run from a
fresh clone of the repository: no other folder, no second checkout. The jobs read their inputs from `data/processed/`
(in git) and write into new folders, never over `results/`; `collect_b.py` then rebuilds the committed layout and
compares it with git, so a rerun can never overwrite the committed results.

## 1. Setup (once, on the login node, which has internet)

```bash
git clone https://github.com/acuz/ml4s-ai-regulation-rsy.git && cd ml4s-ai-regulation-rsy
mkdir -p logs                                   # SLURM writes the job logs there (gitignored)
bash scripts/kuma/setup_kuma.sh                 # .venv with vLLM 0.8.5.post1, transformers 4.51.3, ... (~10 min)
source scripts/kuma/env.sh
hf auth login                                   # READ token, after accepting the Llama 3.1 licence on huggingface.co
python scripts/kuma/download_models.py --tier1 --provisions   # NLI, Llama, embedding models -> /scratch (~20 GB)
python scripts/download_laws.py --dest data     # B2: raw law texts (b_tier1 and a_provisions read them)
```

- `scripts/kuma/env.sh` sets everything from the clone's location: `.venv` in the repository (`VENV` to change it),
  model caches in `/scratch/$USER/ml4s-ai-regulation-rsy` (`SCR` to change it), logs in `logs/`. It is sourced by
  every job; never put it in `~/.bashrc` (it runs `module purge`).
- `setup_kuma.sh` writes the exact package versions to `logs/pip_freeze_kuma.txt`: keep it with the results of a rerun.
- The jobs run offline (`HF_HUB_OFFLINE=1`): every model must be downloaded first.
- SLURM account `cs-433`, QOS `academic`, partition `l40s` are in the `#SBATCH` lines; adapt them on another cluster.

## 2. Rerun everything of part B with one command

```bash
bash scripts/kuma/run_all_b.sh            # login node: B2 download, models, then submits the 5 jobs below
squeue -u $USER                           # wait until the list is empty (about 4 hours of GPU in parallel)
python scripts/kuma/collect_b.py --tier1-rerun results/tier1_rerun   # Tier 1 rerun vs git, file by file
python scripts/kuma/collect_b.py          # Tier 2: rebuilds nli/ and llama_try5/ in results/tier2_rerun/ and compares
```

`collect_b.py` prints `same` or `DIFF (n of N rows differ)` for every file, and the number of files that differ.
Tested on 12 Dec with the outputs of the original Kuma runs: 38 / 38 Tier 2 files and the B7 files identical to git.
Steps that only read files (B3–B7, the validation reports) are deterministic; the GPU steps (embeddings, NLI,
Llama) can change a few rows on another GPU or library version: read the rows that differ.

## 3. The jobs

Submit from the repository root: `sbatch scripts/kuma/<job>.sbatch`, then `tail -f logs/<job name>-<jobid>.out`.
Each job checks its inputs and skips a step whose output already exists. Jobs never write into `results/` (except
`b_tier1` with its `RES` folder); `collect_b.py` rebuilds the committed layout from their outputs.

| Job | Results it makes (committed copy) | Output of the job |
|---|---|---|
| `b_tier1.sbatch` (`RES=<folder>`) | B3 `corpus_stats*`, B4 `clustering_summary*` (with and without headings), B5 `k/`, B6 `baselines/`, `baselines_m3/`, `baselines_grid/`, B7 `m3/llm_outputs/` — all in `results/tier1/` | `$RES/`; rebuilt inputs in `data/processed/tier1/rebuild/` and `rebuild_headings/` (gitignored) |
| `b_final.sbatch` | `results/tier2/nli/` (with `collect_b.py`) | `data/processed/tier2/final_B_rel0.5/` |
| `b_llama_final.sbatch` | `results/tier2/llama_try5/` (with `collect_b.py`) | `data/processed/tier2/llm_tries/llama/test/llama_bf16_try5_final/` |
| `b_v10_segments.sbatch` | `scores_nli_v10_segments.csv`, `scores_llama_v10_segments.csv` and the V10 files of the two validation reports | `data/processed/tier2/v10_segments/` |
| `b_tune_m2.sbatch` | none: how the NLI settings were chosen (section 5) | `data/processed/tier2/tuning_m2/` |
| `a_provisions.sbatch` | `data/processed/tier2/provisions_v3/` (person A's step 2A; `T2_OUT=<new folder>` to compare) | `data/processed/tier2/` |

B2 (raw law texts, `data/raw/SOURCES.csv`) needs internet, so it runs on the login node: `run_all_b.sh` does it,
or `python scripts/download_laws.py --dest data`. `validation_report_v2/` of every method is made by person A's
`scripts/tier2/run_validation_all.py` (A1), which reads `results/tier2/`.

**Enforcement.** The final version is v2 (team decision of 11 Dec): each provision gets its law's general
enforcement level when its strength is 2 or more (codebook `enforcement.law_level_backstop`). Commit `3516612`
(11 Dec) had moved this to aggregation (v3); the code and the codebook text were put back to v2 on 12 Dec
(codebook changelog 2026-12-12). Checked: the Llama scores rebuilt from the raw answers with this code are
byte-identical to `results/tier2/llama_try5/scores_llama.csv`, and NLI enforcement matches on 1,320 / 1,320 rows.

## 4. Llama: where the final enforcement comes from

`python scripts/tier2/llm_enforcement_check.py` (command in `docs/RESULTS.md`) compares the raw answers of the final
Llama run (`results/tier2/llama_try5/raw_answers/scores_llama.cache.jsonl`, the cache of the vLLM run) with the
committed scores. `enforcement_text` is exactly the model's answer on all 1,320 rows, and the model gives 0 on 1,306 of
them. Of the 235 rows whose final `enforcement` is above 0, 223 get it from the instrument's general enforcement level
(`enforcement_source = law`, codebook `enforcement.law_level_backstop`) and 12 from the model. For the report:
Llama's enforcement scores are almost entirely the law-level backstop.

## 5. Decisions about person B's files (11-12 Dec 2026)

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
| Llama with prompt v1.0 (`results/tier2/llama_v1/`, `b_final.sbatch` part 2, `b_llama_a.sbatch` tune tries) | removed (12 Dec) | not used in the report: the final Llama is prompt try5 |
| `collect_b.py`, `run_all_b.sh` | new | every committed result of part B now comes from a command: the jobs, then `collect_b.py` (same steps as the hand-made copies of 5-8 Dec, checked identical) |

NLI settings: `tune_m2.py` (3 Dec) chose DeBERTa-v3-large, cue hypotheses (`nli_cues.yaml`), `entail3`, cue
threshold 0.9 and relevance threshold 0.0. The relevance threshold was not kept: with 0.0 NLI judged almost every
provision relevant (V9 off-topic rejected 0 %), so the final runs use the codebook's `relevance.nli_threshold` 0.5.
`b_tune_m2.sbatch` uses `dev_sample_v2` (in git); the 3 Dec run used the dev sample available that day, so only
`tuning_dev.csv` can differ (the grids use the calibration examples only).
