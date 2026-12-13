# Reproducing the project: details

The short version is in the main [`README.md`](../README.md). This file has the details: the full rerun on GPU,
Colab, the LLM settings, the two scoring versions, and what each file of `src/` and `scripts/` does.

## Mode 2: recompute on CPU

```bash
python scripts/recompute_all.py --list                         # the steps, their inputs and outputs
python scripts/recompute_all.py --work /tmp/recompute          # run them; table in /tmp/recompute/compare.csv
python scripts/recompute_all.py --work /tmp/rc2 --worktree     # test uncommitted code (e.g. after a change)
```

The steps: validation inputs, split, M1, validation, index, baselines, ablation, V10, V13, bootstrap, V6/V12, M3,
final v3 scores, Tier 1 validation and tables. Nothing in the checkout is touched: the steps run in a clean copy of
the commit and their outputs are compared with the committed files (CSV within 1e-9; images and command logs
listed, not compared). Expected: `0 unexpected problem(s), 0 step(s) with a known difference`. A9, B6 grid and C1
download the embedding model `all-mpnet-base-v2` from Hugging Face.

## Mode 3: full rerun (GPU)

| Part | How | Notes |
|---|---|---|
| Tier 1: corpus, embeddings, clustering, Qwen rounds r0 / rc / r1 | [`notebooks/gpu/tier1_pipeline.ipynb`](../notebooks/gpu/tier1_pipeline.ipynb), `MODE = "full"` (Colab T4 + Ollama `qwen2.5:7b`); `MODE = "reproduce"` recomputes its tables from the saved runs on CPU | needs the law texts (step 0) |
| Tier 1 part B: corpus counts, stability, choice of k, baselines | `sbatch scripts/kuma/b_tier1.sbatch` | [`scripts/kuma/README_TIER1_B.md`](../scripts/kuma/README_TIER1_B.md) |
| Tier 2 provisions: units, embeddings, hybrid retrieval | `sbatch scripts/kuma/a_provisions.sbatch` | [`scripts/kuma/README.md`](../scripts/kuma/README.md) |
| NLI and Llama, then the comparison with git | `bash scripts/kuma/run_all_b.sh` | [`scripts/kuma/README.md`](../scripts/kuma/README.md) |
| Qwen, Mistral (final runs), Qwen V10 segments | [`notebooks/gpu/`](../notebooks/gpu/) on a Colab T4, as they were run; or `sbatch --export=ALL,METHOD=qwen scripts/kuma/llm_server.sbatch` | each notebook ends with a comparison with git |
| Everything on the cluster, then every comparison | `bash scripts/kuma/run_all.sh all`, then `SUMMARY.txt` | [`scripts/kuma/README.md`](../scripts/kuma/README.md) |

GPU runs use `requirements-gpu.txt` (the pins of the cluster runs; vLLM 0.8.5 needs transformers 4.51.3).

**Step 0, the law texts** (only for the steps that read them: Tier 1 corpus and Tier 2 provisions):

```bash
python scripts/download_laws.py --dest data           # downloads the 24 texts and checks their SHA-256 (24/24)
python scripts/download_laws.py --check --dest data   # check only
```

Use `--dest data`: the code reads the texts from `data/policy/`, `data/national_laws/`, ... (the option's default,
`data/raw/`, is not where the code looks).

**Colab.** `python scripts/make_zip.py` writes `ml4s-ai-regulation-rsy.zip` (the committed files, without the
law texts that may not be redistributed). Upload it to Google Drive (`MyDrive/`), open a notebook of
`notebooks/gpu/` in Colab, choose a T4 GPU and *Run all*: the first cell unzips the repository (or clones it from
GitHub, with a token in the Colab secret `GITHUB_TOKEN` while the repository is private), installs the requirements
and checks the GPU. Outputs go to `outputs/` (gitignored); results in git are never overwritten.

**LLM settings** (all three models): temperature 0, seed 0, JSON output with the evidence given as a sentence
number, up to 3 retries (`src/tier2/llm_scoring.py`); vLLM `--dtype half --max-model-len 8192 --seed 0
--max-num-seqs 16`, max 512 new tokens. A rerun on another GPU or library version can change a few rows (Llama rerun
of 12 Dec: 2 of 1,320 rows, same checks; `results/supplementary/reruns/rerun_20261212_v3/`). Not recorded: the vLLM
version of the Colab runs (Qwen, Mistral) and the Ollama model digest of Tier 1.

**Models** (Hugging Face ids): `sentence-transformers/all-mpnet-base-v2` (mpnet), `BAAI/bge-base-en-v1.5`,
`intfloat/e5-base-v2`, `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3` (retrieval variant);
`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` and
`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (NLI); `Qwen/Qwen2.5-7B-Instruct(-AWQ)` (and Ollama
`qwen2.5:7b` for Tier 1 and the translations), `meta-llama/Llama-3.1-8B-Instruct`,
`mistralai/Mistral-7B-Instruct-v0.3` (AWQ: `solidrust/Mistral-7B-Instruct-v0.3-AWQ`).

## Scoring version: v3 (final) or v2

`TIER2_VERSION` (default `v3`; also `--version` on the scoring scripts; `src/tier2/scoring_version.py`):

- **v3 (final)**: each provision keeps its own enforcement level; the law's general enforcement level is applied
  once, at aggregation. M1 uses the rules v3. Final scores: `results/tier2/final/scores/<method>/`.
- **v2**: a provision with strength ≥ 2 gets its law's general enforcement level when it is scored (scores of
  7–8 Dec, `results/tier2/method_runs/<method>/`).

The index is identical in both versions; the checks that read single provisions differ (`notebooks/tier2.ipynb`,
Section 9). Codebook changelog: top of `docs/tier2/codebook.yaml`.

## Reproducibility

- Seed 0 everywhere (k-means `random_state`, split, samples, bootstrap, LLM requests); Tier 1 uses seeds 0–2 for the
  LLM rounds and 0–4 for the stability study. The command and seed of every result: `docs/RESULTS.md`; most result
  folders also hold a `command.json`.
- No script overwrites an existing result: every run writes to a new file or folder.
- Steps that need a GPU save their outputs (scores, LLM answers and caches, cluster labels), so every other step
  runs on a CPU from git. The embeddings are not in git (12–68 MB); they are rebuilt by `scripts/tier1/build_runs.py`.
- Experiments not adopted stay in the repository, labelled as such (`results/supplementary/`, `history/`).

## `src/`

| File | What it is |
|---|---|
| `data.py` | step 0, shared: the source texts, translations of the non-English laws, units of about 40–250 words, headings removed (`strip_heading`) |
| `tier1/crr.py` | CRR: embeddings, clustering, the LLM reads a sample of each cluster (rounds r0, rc, r1), validation against the grid |
| `tier1/approaches.py` | the other Tier 1 approaches (keywords, Ward, HDBSCAN, top-down lists, ...), each assigning every unit to a dimension |
| `tier1/review.py` | the human review of rc as code: applies `docs/tier1/crr_review_decisions.yaml`, never reads the grid |
| `tier2/common.py`, `format_check.py`, `instruments.py`, `scoring_version.py` | shared helpers: codebook, score format, codebook ids ↔ Tier 1 sources, the v2 / v3 setting |
| `tier2/units.py`, `retrieval.py` | provisions cut as in Tier 1; hybrid retrieval (BM25 + dense, reciprocal rank fusion) |
| `tier2/m1_rules.py` | M1: rules and lexicons, with the rules v3 switches |
| `tier2/m2_nli.py`, `tune_m2.py`, `fake_models.py`, `nli_cues*.yaml` | M2: zero-shot NLI, its tuning (with quick rule levels from `fake_models.py`), the hypotheses and their paraphrases (V5) |
| `tier2/llm_scoring.py`, `llm_runs.py` | M4: LLM scoring (Ollama or vLLM), prompt built from the codebook, retries; tries on the tune / test split |
| `tier2/m3_ws.py` | M3: weak supervision (labelling functions + Snorkel label model) |
| `tier2/validate.py`, `counterfactuals.py`, `check_runner.py` | the checks V1–V11 for one method, the V7 edits, the shared run of the CPU methods |
| `tier2/aggregate.py`, `v13.py` | index per jurisdiction, V6, V12; V13 comparison with the expert |
| `tier2/postprocess.py`, `calibration_real.yaml` | post-processing tried after V13 (not adopted); calibration examples |

## `scripts/`

| File | What it makes |
|---|---|
| `recompute_all.py` | the safety net (mode 2) |
| `download_laws.py`, `make_zip.py` | step 0: the law texts with their SHA-256; the zip for Colab |
| `tier1/corpus_stats.py`, `clustering_summary.py`, `choose_k.py` | corpus counts, clustering stability, choice of k |
| `tier1/build_runs.py`, `baselines.py`, `baselines_grid.py`, `export_llm_outputs.py`, `common.py` | rebuild corpus, embeddings and clusters; Tier 1 baselines, scored on the grid; the saved LLM outputs with SHA-256; helpers |
| `tier1/validate_grid.py`, `validate_grid_all.py`, `rebuild_labels.py`, `dimensions_table.py` | CRR against the grid (laws; laws + abstracts); r1 labels rebuilt without an LLM; the table of the 11 dimensions |
| `tier2/build_units.py`, `embed.py`, `retrieve.py`, `check_retrieval.py`, `silver_confidence.py`, `make_dev_sample.py` | provisions (top 5 per text × dimension); V4 against Tier 1 labels; dev sample |
| `tier2/make_validation_inputs.py`, `make_split.py` | validation inputs (calibration, counterfactuals, controls, V5 sample); the tune / test split |
| `tier2/m1_try.py`, `run_m1.py`, `rules_v3_try.py`, `m1_ablation.py` | M1 runs and tries; the ablation |
| `tier2/m3_validation.py`, `run_m3_agreement.py` | M3 on the validation inputs; M3 rerun, index of every method, V6, V12 |
| `tier2/run_validation_all.py`, `v7_counts.py`, `index_and_stri.py`, `baselines.py` | validation of the six methods; V7 per edit; index and OECD STRI; trivial baselines |
| `tier2/make_v10_segments.py`, `v10_originals.py`, `v10_summary.py` | V10: original vs translation of the same segments |
| `tier2/v13_compare.py`, `make_v13_key.py`, `v13_variants.py` | V13 expert check; its key; fixes tested after it (not adopted) |
| `tier2/provision_enforcement.py`, `bootstrap.py`, `llm_enforcement_check.py` | the final v3 scores, checks and index; bootstrap intervals; check of the LLM enforcement answers |
| `kuma/` | cluster jobs, environment, vLLM scoring, comparisons with git ([`scripts/kuma/README.md`](../scripts/kuma/README.md)) |
