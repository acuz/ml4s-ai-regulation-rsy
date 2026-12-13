# Measuring AI regulatory stringency from legal texts

ML4Science project, CS-433 Machine Learning, EPFL, autumn 2026. Hosted by the STIP lab.

How strict is AI regulation, and how does it compare across countries? The project builds a multilingual ML
pipeline in two tiers:

- **Tier 1** finds the dimensions of AI regulation from 24 texts (laws, soft law, reports) without a list fixed in
  advance: sentence embeddings, k-means, and an LLM that reads the clusters (Method 3), checked against the
  headings of the laws. Result: 11 dimensions.
- **Tier 2** scores each provision of these texts on the 11 dimensions, on three axes (strength, breadth,
  enforcement, 0–3), with six methods (rules, zero-shot NLI, three LLMs, weak supervision); validates them without
  hand labels (13 checks fixed in advance); and aggregates them into a stringency index per jurisdiction.

**Results:** [`notebooks/tier1.ipynb`](notebooks/tier1.ipynb) and
[`notebooks/tier2.ipynb`](notebooks/tier2.ipynb) show every result with explanations; they are
saved with their outputs, so they can be read on GitHub without running anything. Every result file, the command
that made it and its seed: [`docs/RESULTS.md`](docs/RESULTS.md).

## Where to start

| You want to… | Read | Then run |
|---|---|---|
| see the results, without running anything | [`notebooks/tier1.ipynb`](notebooks/tier1.ipynb), [`notebooks/tier2.ipynb`](notebooks/tier2.ipynb) | nothing (saved with their outputs) |
| check that the results come from the code, on a laptop (CPU) | "Mode 2" below | `python scripts/recompute_all.py --work /tmp/rc` |
| rerun everything with the models (GPU cluster) | [`scripts/kuma/README.md`](scripts/kuma/README.md), sections 1 and 2 | `bash scripts/kuma/run_all.sh all` (or `tier1`, `tier2`), then `SUMMARY.txt` |
| rerun one result | [`docs/RESULTS.md`](docs/RESULTS.md): one row per result file, with its command and seed | the command of that row |
| rerun Qwen or Mistral as they were made | "Mode 3" below | `notebooks/gpu/tier2_qwen_final.ipynb`, `tier2_mistral_final.ipynb` (Colab) |
| rerun the Tier 1 LLM rounds (Method 3) | [`README_tier1.md`](README_tier1.md) | `notebooks/gpu/tier1_pipeline.ipynb`, `MODE = "full"` |
| understand or change how a provision is scored | [`docs/tier2/codebook.yaml`](docs/tier2/codebook.yaml) (with its changelog), `docs/tier2/validation_protocol.tex` | then `scripts/recompute_all.py` to see what changed |

Labels used in the docs: **A, B, C** are the three work packages (A: Sara El Harti, B: Yahya Skalli, C: Rania El
Kasmi), and a result is named by its package and number (e.g. A4 = trivial baselines, B6 = Tier 1 baselines; the full
list is `docs/RESULTS.md`). **V1–V13** are the validation checks of Tier 2 (`docs/tier2/validation_protocol.tex`).

## Three ways to run

| Mode | What it does | Needs | Time |
|---|---|---|---|
| 1. Read | open the two results notebooks (outputs saved); `Run all` re-reads `results/` | Python, pandas, matplotlib | 1 min |
| 2. Recompute on CPU | `python scripts/recompute_all.py --work <new folder>`: reruns every deterministic step (validation, index, baselines, ablation, bootstrap, agreement, final v3 scores, ...) in a clean copy of the commit and compares each output with git | CPU | a few minutes |
| 3. Full rerun | the model runs: Tier 1 embeddings, clustering and LLM rounds; Tier 2 retrieval, NLI, the three LLMs, M3 | GPU (Kuma cluster or Colab T4), Ollama or vLLM | hours |

### Setup

```bash
git clone <repository> && cd ml4s-ai-regulation-rsy
python -m venv .venv && source .venv/bin/activate      # Python 3.13 (the pinned versions below); >= 3.10 works for modes 1-2
pip install -U pip                                      # an old pip cannot install pyproject.toml projects in editable mode
pip install -r requirements.txt
pip install -e .                                        # makes src/ importable: tier1, tier2, data, method3 (pyproject.toml)
```

Every command runs from the repository root. Without `pip install -e .`, prefix commands with `PYTHONPATH=src`.

### Mode 2: recompute on CPU (the safety net)

```bash
python scripts/recompute_all.py --list                         # the steps, their inputs and outputs
python scripts/recompute_all.py --work /tmp/recompute          # run them; table in /tmp/recompute/compare.csv
python scripts/recompute_all.py --work /tmp/rc2 --worktree     # test uncommitted code (e.g. after a change)
```

Nothing in the checkout is touched: the steps run in a copy and their outputs are compared with the committed
files (CSV within 1e-9; images and command logs listed, not compared). Expected result on the current commit:
everything `same`, except:

- **A4 / A5** (trivial baselines, "no law-level enforcement" ablation): their committed index and V8 files date from
  before the law level moved to aggregation (commit `a14e894`, 11 Dec); they reproduce exactly at the commit before.
- **A9, B6 grid, C1** need the embedding model `all-mpnet-base-v2` (downloaded from Hugging Face): skipped where
  it cannot be downloaded.

### Mode 3: full rerun

On the Kuma cluster, one command reruns all the model steps it can (Tier 1 corpus, embeddings and clusters; Tier 2
provisions, NLI, Llama, Qwen, Mistral, M3), then compares every output with git and reruns every deterministic step
from the committed code:

```bash
nohup bash scripts/kuma/run_all.sh all > ~/cs433/logs/run_all.out 2>&1 &     # or: tier1, tier2
cat results/rerun_<date>_<time>_all_v3/SUMMARY.txt                            # once the last job has finished
```

Setup, the environment check (`pip check` and the version line: transformers 4.51.3, vLLM 0.8.5.post1, snorkel,
protobuf of the pinned install) and details: [`scripts/kuma/README.md`](scripts/kuma/README.md), section 1. Expected: deterministic steps identical
(apart from the known gaps below); model steps identical or a few rows apart (other GPU or vLLM version), with the
same check verdicts. The table below lists how each part can also be run on its own.

| Part | How | Where it is documented |
|---|---|---|
| Tier 1 (corpus, embeddings, clustering, Qwen rounds r0 / rc / r1) | `notebooks/gpu/tier1_pipeline.ipynb`, `MODE = "full"` (GPU and Ollama `qwen2.5:7b`; `MODE = "reproduce"` recomputes the tables from the saved runs on CPU in about 10 minutes) | [`README_tier1.md`](README_tier1.md) |
| Tier 1 part B (corpus counts, stability, choice of k, baselines, saved LLM outputs) | `sbatch scripts/kuma/b_tier1.sbatch` | [`scripts/kuma/README_TIER1_B.md`](scripts/kuma/README_TIER1_B.md) |
| Tier 2 provisions (units, embeddings, hybrid retrieval) | `sbatch scripts/kuma/a_provisions.sbatch` | [`scripts/kuma/README.md`](scripts/kuma/README.md) |
| NLI and Llama (Tier 2), then the comparison with git | `bash scripts/kuma/run_all_b.sh` (all jobs, then `collect_b.py`) | [`scripts/kuma/README.md`](scripts/kuma/README.md) |
| Qwen (final run) | `notebooks/gpu/tier2_qwen_final.ipynb` on a Colab T4 (as run), or `sbatch --export=ALL,METHOD=qwen scripts/kuma/llm_server.sbatch` | settings below |
| Mistral | `notebooks/gpu/tier2_mistral_final.ipynb` on a Colab T4 (as run), or `sbatch --export=ALL,METHOD=mistral scripts/kuma/llm_server.sbatch` | [`results/tier2/FACTS_C.md`](results/tier2/FACTS_C.md) |
| M3 weak supervision | `python scripts/tier2/run_m3_agreement.py --set final --steps m3` (Kuma: `m3.sbatch`; needs `snorkel`) | `docs/RESULTS.md` (C4) |

LLM settings (all three models): temperature 0, seed 0, JSON output with the evidence quoted, up to 3 retries if
the JSON is invalid or the evidence is not a substring of the provision (`src/tier2/llm_scoring.py`). Qwen final
run: `Qwen/Qwen2.5-7B-Instruct-AWQ` served by vLLM on a Colab T4, `--dtype half --max-model-len 8192 --seed 0
--gpu-memory-utilization 0.90 --max-num-seqs 16`, max 512 tokens. Llama: `meta-llama/Llama-3.1-8B-Instruct`, bf16,
vLLM 0.8.5 on Kuma (L40S). A rerun on another GPU or library version can change a few rows (Llama rerun of
12 Dec: 2 of 1,320 rows, same checks; `results/supplementary/reruns/rerun_20261212_v3/`).

## Scoring version: v3 (final) or v2

One setting, `TIER2_VERSION` (default `v3`; also `--version` on the scoring scripts, `src/tier2/scoring_version.py`):

- **v3 (final)**: each provision keeps its own enforcement level; the law's general enforcement level is applied
  once, at aggregation. M1 uses the rules v3 switches. Final scores: `results/tier2/final/scores/<method>/`.
- **v2**: a provision with strength ≥ 2 gets its law's general enforcement level when it is scored (scores of
  7–8 Dec, `results/tier2/method_runs/<method>/`).

The index is identical in both versions; the checks that read single provisions differ (`notebooks/tier2.ipynb`,
Section 9). Codebook changelog: top of `docs/tier2/codebook.yaml`.

## Data

The 24 texts, their sources and their licences: [`data/README.md`](data/README.md). The raw texts are not in git
(`python scripts/download_laws.py --dest data` downloads them and checks their SHA-256 against
`data/raw/SOURCES.csv`). Everything derived from them that the results need is in `data/processed/` (in git).

## Repository map

| Folder | Contents |
|---|---|
| `src/` | the code, imported by the scripts (`pip install -e .`): Tier 1 modules at the top level, `tier1/`, `tier2/` |
| `scripts/` | command-line steps, one per result (`tier1/`, `tier2/`), the cluster jobs (`kuma/`), the safety net |
| `notebooks/` | the two results notebooks, the full Tier 1 notebook, the Colab notebooks of the LLM runs (`tier2/`) |
| `docs/` | `RESULTS.md` (every result: file, command, seed); `tier2/`: codebook, validation protocol, work packages |
| `data/` | sources and licences (`README.md`), reviewed dimension lists (`reviewed/`), processed inputs (`processed/`) |
| `results/` | every result: `tier1/`, `tier2/` (one folder per method or check), cluster reruns (`rerun_*`) |
| `notes/` | Tier 1 notes and the written review decisions (`m3_review_decisions*.md`, `.yaml`) |
| `history/` | files kept for the record and not used by the results: early prompt notebooks, old queues, a superseded run (`history/README.md`) |

### `src/`

| File | What it is |
|---|---|
| `data.py` | Tier 1 data: source texts, translation of non-English laws, units of 40–250 words, headings removed (`strip_heading`) |
| `method3.py` | Method 3: embeddings, clustering, then the LLM reads the most typical texts of each cluster (rounds r0, rc, r1) |
| `approaches.py` | other Tier 1 approaches, each assigning every unit to a dimension so that all are comparable |
| `evaluate.py`, `gold_ari.py`, `titles.py` | early Tier 1 comparisons: metrics and API costs, gold-label ARI on the EU AI Act, dimensions from the headings only |
| `tier1/review.py` | the human review of the rc round as code: applies `docs/tier1/crr_review_decisions.yaml` (A8) |
| `tier2/common.py` | shared helpers of every Tier 2 method: codebook, provisions, score format, law-level enforcement |
| `tier2/scoring_version.py` | the v2 / v3 setting |
| `tier2/units.py`, `retrieval.py`, `instruments.py` | provisions cut as in Tier 1; hybrid retrieval (BM25 + dense, RRF); codebook ids ↔ Tier 1 sources |
| `tier2/m1_rules.py` | M1: rules and lexicons (English), with the rules v3 switches |
| `tier2/m2_nli.py`, `tune_m2.py`, `nli_cues*.yaml` | M2: zero-shot NLI, its tuning on the dev sample, the hypotheses (and their paraphrases for V5) |
| `tier2/llm_scoring.py`, `llm_runs.py` | M4: LLM scoring (Ollama or vLLM), prompt from the codebook, retries; runs on the tune / test split |
| `tier2/m3_ws.py` | M3: weak supervision (labelling functions + Snorkel label model) |
| `tier2/validate.py`, `counterfactuals.py`, `format_check.py` | the validation protocol for one method (V1–V11, one function per check), the V7 edits, the format check |
| `tier2/aggregate.py` | index per jurisdiction, V6 agreement, V12 index sensitivity |
| `tier2/v13.py` | V13: comparison with the expert's 35 items |
| `tier2/check_runner.py`, `fake_models.py`, `postprocess.py`, `calibration_real.yaml` | shared steps of the CPU methods (baselines, ablation); quick rule levels used by tune_m2; post-processing tried after V13 (not adopted); calibration examples |

### `scripts/`

| File | What it makes |
|---|---|
| `recompute_all.py` | the safety net (mode 2) |
| `download_laws.py` | downloads the raw texts and checks their SHA-256 (B2) |
| `tier1/corpus_stats.py`, `clustering_summary.py`, `choose_k.py` | corpus counts (B3), clustering stability (B4), choice of k (B5) |
| `tier1/baselines.py`, `baselines_grid.py` | Tier 1 baselines in the settings of Method 3, and scored on the heading grid (B6) |
| `tier1/build_runs.py`, `export_llm_outputs.py`, `common.py` | rebuild corpus, embeddings and clusters without an LLM; save the LLM outputs with SHA-256 (B7); helpers |
| `tier1/validate_grid.py`, `validate_grid_all.py`, `dimensions_table.py` | Method 3 vs the heading grid (A9, and C1 on the "all" corpus); the table of the 11 dimensions (A10) |
| `tier1/rebuild_labels.py` | rebuilds the r1 label of every unit (input of A10) without the LLM, with two checks |
| `tier2/build_units.py`, `embed.py`, `retrieve.py` | provisions: units, embeddings, top 5 per text × dimension (`provisions.csv`) |
| `tier2/check_retrieval.py`, `silver_confidence.py`, `make_dev_sample.py` | V4 retrieval check against Tier 1 silver labels; silver-label confidence; dev sample for tuning |
| `tier2/make_validation_inputs.py`, `make_split.py` | the shared validation inputs (calibration, counterfactuals, controls, V5 sample); the tune / test split |
| `tier2/m1_try.py`, `run_m1.py`, `rules_v3_try.py` | M1 runs: on a split side (final rules v2: `--side test --name final`), on any file, rules v3 tries |
| `tier2/m3_validation.py`, `run_m3_agreement.py` | M3 on the validation inputs; M3 rerun, index of every method, V6, V12 (C4) |
| `tier2/run_validation_all.py`, `v7_counts.py` | validation reports of the six methods (A1); V7 counts per edit (A2) |
| `tier2/index_and_stri.py` | index per jurisdiction and the OECD Digital STRI comparison (A3) |
| `tier2/baselines.py`, `m1_ablation.py` | trivial baselines (A4); M1 with one rule off at a time (A5) |
| `tier2/make_v10_segments.py`, `v10_originals.py`, `v10_summary.py` | V10: original vs translation of the same segments (A6) |
| `tier2/v13_compare.py`, `v13_variants.py` | V13 expert check; fixes tested after it (experiment) |
| `tier2/make_v13_key.py` | rebuilds the key of the expert's sheet from `results/tier2/final/v13/v13_items.csv` |
| `tier2/provision_enforcement.py` | the final v3 scores of the six methods, their validation and index |
| `tier2/bootstrap.py` | bootstrap intervals of the checks and the index (C2) |
| `tier2/llm_enforcement_check.py` | checks that the LLM's `enforcement_text` is its own answer |
| `kuma/run_all.sh` | **the full rerun on Kuma** (mode 3): submits every job, then `check_all.sbatch` compares everything with git |
| `kuma/` | cluster jobs (`*.sbatch`), environment (`env.sh`, `setup_kuma.sh`), model download, vLLM scoring (`llm_vllm_a.py`; Qwen and Mistral through a vLLM server: `llm_server.sbatch`, `llm_server_run.py`), comparisons with git (`collect_b.py`, `compare_scores.py`); see `kuma/README.md` |

### `notebooks/`

| File | What it is |
|---|---|
| `tier1.ipynb`, `tier2.ipynb` | **one notebook per tier**: the pipeline (step, command, output), then every result with explanations; CPU, *Run all* in about a minute (Tier 1 also reruns the human review) |
| `gpu/tier1_pipeline.ipynb` | the full Tier 1 pipeline: `reproduce` (saved runs, CPU) or `full` (GPU + Ollama) mode |
| `gpu/tier2_qwen_final.ipynb`, `gpu/tier2_mistral_final.ipynb`, `gpu/tier2_qwen_v10_segments.ipynb` | Qwen and Mistral final runs, V10 segments (Colab T4, vLLM); each ends by comparing its output with git |

The `gpu/` notebooks start with the same setup cell: it unzips the repository (`python scripts/make_zip.py`,
uploaded to Google Drive) or clones it, installs `requirements-gpu.txt` (Tier 1: `requirements.txt`) and checks the GPU.

### `results/`

| Folder | What it is |
|---|---|
| `tier1/` | corpus, stability, choice of k, baselines, validation against the grid, final dimensions, saved LLM outputs; `FACTS_B.md` |
| `tier2/provision_enforcement/` | **final (v3) scores** of the six methods with validation reports and index; `summary.csv` |
| `tier2/rules`, `nli`, `qwen`, `llama_try5`, `mistral`, `ws`, `ws_validation` | v2 scores of each method (`README.md` in `tier2/`) |
| `tier2/rules_v3`, `bootstrap`, `agreement_final`, `agreement_frozen`, `v7_counts`, `v10`, `v13`, `rules_ablation`, `baseline_*`, `index` | the checks and comparisons of `docs/RESULTS.md`; `FACTS_C.md` |
| `rerun_20261212_0705`, `rerun_20261212_v3` | the cluster reruns of part B (v2 and v3) with their logs and comparison with git |

## Reproducibility

- Seed 0 everywhere (k-means `random_state`, splits, samples, bootstrap, LLM requests); Tier 1 uses seeds 0, 1, 2
  (and 0–4 for the stability study). The command and seed of every result are in `docs/RESULTS.md`; the part B
  and part C folders also hold a `command.json` with the exact command.
- No script overwrites an existing result: every run writes to a new file or folder.
- The r1 labels of the final Tier 1 run (`labels.npy`) were rebuilt from the repository on 12 Dec
  (`scripts/tier1/rebuild_labels.py`: no LLM call; the counts of every dimension equal those recorded by the run,
  and seed 0 equals the silver labels used by Tier 2); the expert's V13 sheet is in `results/tier2/final/v13_sample/`,
  with its key rebuilt from `results/tier2/final/v13/v13_items.csv` (`scripts/tier2/make_v13_key.py`).
- Limits: the vLLM version of the Qwen run was not recorded (the notebook installed the latest `vllm` at run time), so
    an exact rerun may differ slightly.

## Team

- Sara El Harti (sara.elharti@epfl.ch)
- Rania El Kasmi (rania.elkasmi@epfl.ch)
- Yahya Skalli (yahya.skalli@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.
