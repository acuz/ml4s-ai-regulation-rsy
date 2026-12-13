# GPU jobs on a SLURM cluster (EPFL Kuma): part B and the GPU steps of Tier 2

Every result of person B (Tier 1 B2–B7, Tier 2 NLI and Llama) comes from a script in this folder, run from a
fresh clone of the repository: no other folder, no second checkout. The jobs read their inputs from `data/processed/`
(in git) and write into new folders, never over `results/`; `collect_b.py` then rebuilds the committed layout and
compares it with git, so a rerun can never overwrite the committed results.

## 0. Fresh start: everything from zero, one summary at the end

On the Kuma login node. The first block is needed only when a clone already exists: it keeps our versions of the 24 law
texts outside the clone (two official sites, Korea and Japan, now serve newer versions than ours) and deletes the rest.

```bash
# 1. keep the law texts, stop this project's jobs, delete the clone, the environment and the logs
cd ~/cs433/ml4s-ai-regulation-rsy && mkdir -p ~/cs433/law_texts
for d in policy national_laws eu_ai_act; do [ -d data/$d ] && cp -rn data/$d ~/cs433/law_texts/; done
squeue -u $USER                       # cancel this project's jobs if any: scancel <job ids>
cd ~ && rm -rf ~/cs433/ml4s-ai-regulation-rsy ~/venvs/cs433-ml4s ~/cs433/logs && mkdir -p ~/cs433/logs

# 2. clone, set up (about 10 min; ends with the environment check), run everything
cd ~/cs433 && git clone -b b-cleanup https://github.com/acuz/ml4s-ai-regulation-rsy.git && cd ml4s-ai-regulation-rsy
bash scripts/kuma/setup_kuma.sh
source scripts/kuma/env.sh && { hf auth whoami || hf auth login; }
nohup bash scripts/kuma/run_all.sh all > ~/cs433/logs/run_all.out 2>&1 &

# 3. when `squeue -u $USER` is empty (about 30 min of GPU jobs in parallel)
cat results/rerun_*_all_v3/SUMMARY.txt
```

`run_all.sh` copies the texts from `~/cs433/law_texts` (checked by SHA-256, 24/24 expected), downloads the models,
checks the environment (`check_env.py`) and submits nothing if a check fails. The summary separates the deterministic
steps (must be identical: `0 unexpected problem(s)`, known differences listed with their reason) from the model steps
(GPU: identical, float noise, or a few rows apart with the check verdicts compared).

## 1. Setup (once, on the login node, which has internet)

```bash
mkdir -p ~/cs433/logs && cd ~/cs433             # CS-433 in its own folder (logs: SLURM writes them here)
git clone https://github.com/acuz/ml4s-ai-regulation-rsy.git && cd ml4s-ai-regulation-rsy
bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/setup_kuma.sh        # ~/venvs/cs433-ml4s: vLLM 0.8.5.post1, transformers 4.51.3, ... (~10 min)
source ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh              # activates the environment and goes to ~/cs433/ml4s-ai-regulation-rsy
hf auth login                                   # READ token, after accepting the Llama 3.1 licence on huggingface.co
python scripts/kuma/download_models.py --tier1 --provisions --awq   # NLI, Llama, Qwen and Mistral (AWQ), embedding models -> /scratch
python scripts/download_laws.py --dest data     # B2: raw law texts (b_tier1 and a_provisions read them)
```

**Raw texts that changed online.** On 12 Dec the official sites of Korea (`KR_AIBASIC_2026`) and Japan
(`JP_AIPROMO_2025`) served a newer file than ours (`HASH DIFFERS`). Copy our versions over them (team shared folder,
or `scp` from a computer that has them), then `python scripts/download_laws.py --check --dest data` must say 24 / 24.
Until then `run_all.sh` uses the saved Tier 1 corpus and does not rebuild the provisions.

**Check the environment** before the first run (login node, after `source scripts/kuma/env.sh`):

```bash
pip check
python -c "import torch, transformers, vllm, sentence_transformers as st, snorkel, tier2.validate, google.protobuf as pb; print('torch', torch.__version__, '| transformers', transformers.__version__, '| vllm', vllm.__version__, '| st', st.__version__, '| snorkel', snorkel.__version__, '| protobuf', pb.__version__)"
python -c "from snorkel.labeling.model import LabelModel; LabelModel(cardinality=4, verbose=False); print('snorkel LabelModel ok')"
python -c "import sentencepiece, sentencepiece.sentencepiece_model_pb2; print('sentencepiece', sentencepiece.__version__, 'ok')"
```

Expected: `pip check` prints `No broken requirements found`, and the second command prints, with no error,
`transformers 4.51.3`, `vllm 0.8.5.post1`, `sentence-transformers` 4.x, `snorkel` (0.10.0 on 12 Dec) and the protobuf
version of the pinned install (4.25.9 on 12 Dec); the third prints `snorkel LabelModel ok` (M3); the
fourth prints `sentencepiece 0.2.0 ok` (the Mistral tokenizer; newer releases need protobuf >= 5 and fail). On the login node
vLLM also prints "No platform detected" (no GPU there): normal. `tier2.validate` importing shows that `src/` is on the path
(`pip install -e .` or `PYTHONPATH` from `env.sh`). If `pip check` reports protobuf (`opentelemetry-proto ...
requires protobuf<5.0`, or `tensorboard ... requires protobuf>=6.31.1`): `pip install "tensorboard==2.19.0"
"protobuf==4.25.9"`. On 12 Dec the snorkel install pulled tensorboard 2.22, which upgraded protobuf; `setup_kuma.sh`
now installs tensorboard 2.19.0 and keeps the pinned protobuf. Protobuf changes no score, but vLLM depends on it.
Then save the versions with the results: `pip freeze > ~/cs433/logs/pip_freeze_kuma.txt`.

- Everything of CS-433 on Kuma lives in its own folders, apart from other courses (as for the runs of 4-11 Dec):
  the clone in `~/cs433/ml4s-ai-regulation-rsy`, the virtual environment in `~/venvs/cs433-ml4s` (`VENV`), model
  caches in `/scratch/$USER/cs433` (`SCR`, not backed up), job logs in `~/cs433/logs` (`LOGS`), jobs named `cs433-…`.
  `~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh` sets these (a clone elsewhere: set `PROJ=<its path>` first).
  It is sourced by every job; never put it in `~/.bashrc` (it runs `module purge`).
- `setup_kuma.sh` writes the exact package versions to `~/cs433/logs/pip_freeze_kuma.txt`: keep it with the results of a rerun.
- The jobs run offline (`HF_HUB_OFFLINE=1`): every model must be downloaded first.
- SLURM account `cs-433`, QOS `academic`, partition `l40s` are in the `#SBATCH` lines; adapt them on another cluster.

## 2. Rerun everything (Tier 1, Tier 2 or both) with one command

```bash
nohup bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all.sh all > ~/cs433/logs/run_all.out 2>&1 &   # or: tier1, tier2
squeue -u $USER                           # the jobs; the last one (cs433-check-all) waits for the others
cat ~/cs433/ml4s-ai-regulation-rsy/results/rerun_<date>_<time>_all_v3/SUMMARY.txt                     # the result
```

`run_all.sh` downloads the texts and models (skip with `--no-download` as second argument), then submits:

| Tier | Job | What it reruns | Compared with |
|---|---|---|---|
| 1 | `b_tier1.sbatch` | corpus from the raw texts, embeddings (mpnet, BGE, E5), clusters, B3–B7 | `results/tier1/` (`collect_b.py --tier1-rerun`) |
| 2 | `a_provisions.sbatch` | units, embeddings, hybrid retrieval → `provisions.csv` | `data/processed/tier2/provisions_v3/` |
| 2 | `b_tune_m2.sbatch`, `b_final.sbatch` | NLI tuning, NLI (M2) | `results/tier2/final/scores/nli/` (`collect_b.py`) |
| 2 | `b_llama_final.sbatch`, `b_v10_segments.sbatch` | Llama (M4), V10 segments | `results/tier2/final/scores/llama/` (`collect_b.py`) |
| 2 | `llm_server.sbatch` (×2) | Qwen and Mistral (M4): vLLM server with the AWQ weights, as on Colab (`llm_server_run.py`) | `results/tier2/final/scores/{qwen,mistral}/` (`compare_scores.py`) |
| 2 | `m3.sbatch` | weak supervision (M3): bge-m3 embeddings, Snorkel label model | `results/tier2/final/scores/m3/` |
| last | `check_all.sbatch` | waits for the jobs, compares, then reruns every deterministic step of `docs/RESULTS.md` from the committed code (`scripts/recompute_all.py`) | git |

Every job writes into a folder tagged with the run (`data/processed/tier2/*_run<date>_<time>`), so nothing is
resumed from an earlier run and nothing is overwritten. The run folder `results/rerun_<date>_<time>_<tier>_v3/`
keeps `SUMMARY.txt`, the job states and logs, every comparison table and the small outputs of the model runs.
Not rerun: the LLM rounds of Tier 1 Method 3 (saved with SHA-256 in `results/tier1/m3/llm_outputs/`; rerun with
`notebooks/tier1_final.ipynb`, `MODE = "full"`) and the human review (applied by code, A8).
On an environment set up before 12 Dec, once: `pip install --no-deps -e . && pip install snorkel "tensorboard==2.19.0"
"protobuf==4.25.9" "sentencepiece==0.2.0" "transformers==4.51.3"`.

**After fixing a failed job**, resubmit it with the run's tag (`OUTTAG=_run<stamp>`, see `run_all.log`), then check
again into a new folder of the same run; the first check is kept:
`sbatch --export=ALL,RUN=<run folder>,TIER=all,OUTTAG=<tag>,CHECK_DIR=<run folder>/check2,CHECK_STEPS=models,recompute scripts/kuma/check_all.sbatch`
(`CHECK_STEPS`: any of `tier1`, `tier2`, `models`, `recompute`).

## 2b. Rerun only part B (NLI, Llama, Tier 1 B3–B7)

```bash
bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all_b.sh            # login node: B2 download, models, then submits the 5 jobs below
squeue -u $USER                           # wait until the list is empty (about 4 hours of GPU in parallel)
source ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh              # environment, and cd ~/cs433/ml4s-ai-regulation-rsy
python scripts/kuma/collect_b.py --tier1-rerun results/tier1_rerun   # Tier 1 rerun vs git, file by file
python scripts/kuma/collect_b.py          # Tier 2: rebuilds nli/ and llama_try5/ in results/tier2_rerun/ and compares
```

`collect_b.py` prints `same` or `DIFF (n of N rows differ)` for every file, and the number of files that differ.
Tested on 12 Dec with the outputs of the original Kuma runs: 38 / 38 Tier 2 files and the B7 files identical to git.
Steps that only read files (B3–B7, the validation reports) are deterministic; the GPU steps (embeddings, NLI,
Llama) can change a few rows on another GPU or library version: read the rows that differ.

## 3. The jobs

Submit from anywhere: `sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/<job>.sbatch`, then `tail -f ~/cs433/logs/<job name>-<jobid>.out`.
Each job checks its inputs and skips a step whose output already exists. Jobs never write into `results/` (except
`b_tier1` with its `RES` folder); `collect_b.py` rebuilds the committed layout from their outputs.

| Job | Results it makes (committed copy) | Output of the job |
|---|---|---|
| `b_tier1.sbatch` (`RES=<folder>`) | B3 `corpus_stats*`, B4 `clustering_summary*` (with and without headings), B5 `k/`, B6 `baselines/`, `baselines_m3/`, `baselines_grid/`, B7 `m3/llm_outputs/` — all in `results/tier1/` | `$RES/`; rebuilt inputs in `data/processed/tier1/rebuild/` and `rebuild_headings/` (gitignored) |
| `b_final.sbatch` | `results/tier2/method_runs/nli/` (with `collect_b.py`) | `data/processed/tier2/final_B_rel0.5/` |
| `b_llama_final.sbatch` | `results/tier2/method_runs/llama_try5/` (with `collect_b.py`) | `data/processed/tier2/llm_tries/llama/test/llama_bf16_try5_final/` |
| `b_v10_segments.sbatch` | `scores_nli_v10_segments.csv`, `scores_llama_v10_segments.csv` and the V10 files of the two validation reports | `data/processed/tier2/v10_segments/` |
| `b_tune_m2.sbatch` | none: how the NLI settings were chosen (section 5) | `data/processed/tier2/tuning_m2/` |
| `a_provisions.sbatch` | `data/processed/tier2/provisions_v3/` (person A's step 2A; `T2_OUT=<new folder>` to compare) | `data/processed/tier2/` |

B2 (raw law texts, `data/raw/SOURCES.csv`) needs internet, so it runs on the login node: `run_all_b.sh` does it,
or `python scripts/download_laws.py --dest data`. `validation_report_v2/` of every method is made by person A's
`scripts/tier2/run_validation_all.py` (A1), which reads `results/tier2/`.

**Scoring version: v3 (final) or v2.** One setting chooses the scoring rules: `TIER2_VERSION=v3|v2` (default
`v3`, set in `env.sh`), or `--version` on `m2_nli.py`, `llm_vllm_a.py`, `run_m1.py`, `m1_try.py`
(`src/tier2/scoring_version.py`). v3, the final version (Sara, 11 Dec, after V13; team decision of 12 Dec): each
provision keeps its own enforcement level, the law's general level is applied at aggregation (same index), and M1
uses the rules v3 switches. v2 (scores of 7-8 Dec, deck of 9 Dec), kept as an option: each provision gets its law's
general enforcement level when its strength is 2 or more (codebook `enforcement.law_level_backstop`). Job outputs
of v3 go to folders ending in `_v3`, those of v2 to the folders without suffix (the names of the 7-8 Dec runs), so
the two are never mixed. A v2 job: `sbatch --export=ALL,TIER2_VERSION=v2 ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/<job>.sbatch`.
`collect_b.py` compares a v3 run with `results/tier2/final/scores/{nli,llama}/` and a v2 run with
`results/tier2/method_runs/{nli,llama_try5}/`.
Checked on 12 Dec: v3 reproduces `results/tier2/final/scores/llama/`, `nli/` and `rules_v3/`, v2 reproduces
`results/tier2/method_runs/llama_try5/`, `nli/` and `rules/` (byte-identical scores; NLI enforcement on 1,320 / 1,320 rows).
Kuma reruns of 12 Dec: v3 in `results/supplementary/reruns/rerun_20261212_v3/` (NLI identical, Llama 2 of 1,320 rows differ, 11/24
checks as Sara), v2 in `results/supplementary/reruns/rerun_20261212_0705/`. For Llama, only the assembly from the cached answers
differs between versions: same prompt, same raw answers.

## 4. Llama: where the final enforcement comes from

`python scripts/tier2/llm_enforcement_check.py` (command in `docs/RESULTS.md`) compares the raw answers of the final
Llama run (`results/tier2/method_runs/llama_try5/raw_answers/scores_llama.cache.jsonl`, the cache of the vLLM run) with the
committed scores. `enforcement_text` is exactly the model's answer on all 1,320 rows, and the model gives 0 on 1,306 of
them. Of the 235 rows whose final `enforcement` is above 0, 223 get it from the instrument's general enforcement level
(`enforcement_source = law`, codebook `enforcement.law_level_backstop`) and 12 from the model. For the report:
Llama's enforcement scores are almost entirely the law-level backstop.

## 5. Decisions about person B's files (11-12 Dec 2026)

| File | Decision | Why |
|---|---|---|
| `src/tier2/tune_m2.py` | kept, runs with `b_tune_m2.sbatch` | the only record of how the NLI settings were chosen (model, prob mode, cue threshold) |
| `history/src/tier2/fake_models.py` | kept | `tune_m2.py` uses its rule-based levels for the agreement with M1 on the dev sample; its fake models are only for tests without a GPU, never for reported numbers |
| `src/tier2/calibration_real.yaml` | kept | the 18 real calibration provisions (tune / test); `tune_m2.py` tunes on the 9 'tune' ones, `m2_nli.py --calib real_test` scores the others. Their labels were drafted by B and never validated by the team (`status: proposed`): a limit to state in the report, since the NLI settings were tuned on them |
| `scripts/kuma/b_tune_m2.sbatch` | new, replaces step 1 of `b_dev.sbatch` | runs only the tuning, from the repository, on the dev sample in git (`dev_sample_v2`) |
| `b_dev.sbatch` (steps 2-3), `b_full.sbatch`, `b_llama_test.sbatch`, `src/tier2/llm_score.py`, `prompt_paraphrased.yaml`, `hypotheses_paraphrased.yaml`, `make_dev_sample.py`, `notebooks/tier2_B.ipynb`, the old `src/tier2/README.md` and `requirements.txt`, `README_KUMA.md` | moved to `_local_archive/` (gitignored, nothing deleted) | none produced a reported number: the final Llama runs use `llm_vllm_a.py` with the shared code (`src/tier2/llm_scoring.py`), and `b_full.sbatch` called an older interface of `validate.py`; keeping two LLM scorers would confuse readers |
| `src/tier2/codebook.yaml` (old draft copy) | moved to `_local_archive/` | `src/tier2/common.py` now defaults to the frozen `docs/tier2/codebook.yaml`; before, a run without `--codebook` read this draft |
| `counterfactuals_dev*.csv`, `dev_sample_fallback.csv` | moved to `_local_archive/` | development outputs of `b_dev.sbatch`, superseded by `data/processed/tier2/validation_inputs/` and `dev_sample_v2/` |
| all jobs | no `~/cs433`, no `~/cs433/ml4s-A` | the code used to live in two folders on Kuma (B's copy and A's branch); everything now runs from one clone |
| `collect_b.py`, `run_all_b.sh` | new | every committed result of part B now comes from a command: the jobs, then `collect_b.py` (same steps as the hand-made copies of 5-8 Dec, checked identical) |

NLI settings: `tune_m2.py` (3 Dec) chose DeBERTa-v3-large, cue hypotheses (`nli_cues.yaml`), `entail3`, cue
threshold 0.9 and relevance threshold 0.0. The relevance threshold was not kept: with 0.0 NLI judged almost every
provision relevant (V9 off-topic rejected 0 %), so the final runs use the codebook's `relevance.nli_threshold` 0.5.
`b_tune_m2.sbatch` uses `dev_sample_v2` (in git); the 3 Dec run used the dev sample available that day, so only
`tuning_dev.csv` can differ (the grids use the calibration examples only).
