# Tier 1 results: corpus, clustering stability, choice of k, baselines, LLM outputs

This guide reproduces the Tier 1 result files in `results/tier1/` from the repository code: corpus counts,
clustering stability over seeds, choice of k, baselines compared with Method 3 (M3), and the saved LLM outputs.
The scripts only read the Tier 1 code in `src/`, which is not changed, and write into new folders. A result file
that already exists is never overwritten: to rerun, delete it or write to a new `--out` / `RES=...`.
Next to every result there is a `command.json` with the exact command, the seed and the git commit.

## What you get

| Result | Script | Output | Needs |
|---|---|---|---|
| Raw law texts, checked by SHA-256 | `scripts/download_laws.py` | `data/policy/`, `data/national_laws/` (not in git), list in `data/raw/SOURCES.csv` | internet |
| Corpus counts (units, words, by bloc and text) | `scripts/tier1/corpus_stats.py` | `results/tier1/corpus_stats.csv`, `corpus_stats_by_text.csv` | CPU |
| Clustering stability, mean ± std over 5 seeds | `scripts/tier1/clustering_summary.py` | `results/tier1/clustering_summary.csv`, `_pairs.csv`, `.png` | CPU |
| Choice of k (elbow, silhouette, k = 10 / 12 / 15) | `scripts/tier1/choose_k.py` | `results/tier1/k/` | CPU |
| Baselines (Ward, normative, HDBSCAN topics, top-down, random) and M3 | `scripts/tier1/baselines.py` | `results/tier1/baselines_m3/` | GPU (or CPU, slower) |
| Same baselines scored with the A9 grid rule | `scripts/tier1/baselines_grid.py` | `results/tier1/baselines_grid/` | CPU |
| Saved Tier 1 LLM outputs (rules read, r0, rc, r1) and model tag | `scripts/tier1/export_llm_outputs.py` | `results/tier1/m3/llm_outputs/` | CPU |

The corpus, embeddings and clusters these results need are rebuilt by `scripts/tier1/build_runs.py`
(it calls `src/tier1/crr.py` unchanged) into `data/processed/tier1/rebuild/`. That folder is in `.gitignore`: it is a
local copy, rebuilt at every run, so the code in the repository is always the reference. The rule of `build_runs.py`
for a file that already exists: not in git → rebuilt; in git → kept, unless `--force` (`FORCE=1` for the job), so a
committed input is never replaced by accident. The laws corpus is built from the raw law texts when all 24 are
present (step 2), otherwise copied from the saved final corpus `data/processed/m3/laws_nohead/corpus.csv` (in git;
`--corpus-source auto|raw|saved`, `CORPUS_SOURCE=...` for the job). The numbers, their files and the known limits are
in `results/tier1/FACTS_B.md`.

## 1. Set up

Python 3.11 or later, from the repository root:

```bash
git clone https://github.com/acuz/ml4s-ai-regulation-rsy.git && cd ml4s-ai-regulation-rsy
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt umap-learn
python -c "from sentence_transformers import SentenceTransformer as S; [S(m) for m in ['sentence-transformers/all-mpnet-base-v2','BAAI/bge-base-en-v1.5','intfloat/e5-base-v2']]"
```

The last line downloads the three embedding models once (about 1.5 GB). On a cluster whose compute nodes have no
internet, run it on the login node; the jobs then set `HF_HUB_OFFLINE=1`.

## 2. Get the raw law texts

The law texts cannot be on GitHub. `data/raw/SOURCES.csv` lists each of the 24 texts with its official URL,
date consulted, file name and SHA-256. Download them where `src/data.py` reads them, then check:

```bash
python scripts/download_laws.py --dest data
python scripts/download_laws.py --check --dest data      # expected: 24 / 24 texts present with the expected SHA-256
```

Some official sites block scripts: for those, the script prints the URL and the exact path where to save the file
by hand. A file whose hash differs is never overwritten. Without the raw texts, step 3 still runs: it uses the
final corpus that is in git (`data/processed/m3/laws_nohead/corpus.csv`), which a full rebuild reproduces exactly.

## 3. Run: corpus, embeddings, clusters, counts, stability, choice of k, baselines, LLM outputs

One job makes every result of B3–B7. On Kuma (about 1 hour on one L40S GPU), from anywhere (setup of the cluster and of `~/cs433/ml4s-ai-regulation-rsy`:
`scripts/kuma/README.md`):

```bash
sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_tier1.sbatch
squeue -u $USER
tail -f ~/cs433/logs/cs433-b-tier1-<jobid>.out
```

The job script was written for the EPFL Kuma cluster: adapt `--partition`, `--qos` and `--account` to your cluster;
`VENV` and `SCR` (virtual environment, model cache) can be set before submitting. A result step whose
`command.json` already exists is skipped, so a failed job can be resubmitted after fixing the cause; to write the
results into a new folder, `sbatch --export=ALL,RES=results/tier1_rerun ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_tier1.sbatch`.

Without SLURM, the same script runs with bash from the repository root (the `#SBATCH` lines are comments):
`PROJ=$PWD VENV=.venv DEVICE=cpu bash scripts/kuma/b_tier1.sbatch` (or `DEVICE=mps` on a Mac), with the virtual
environment of step 1 (by default `PROJ` and `VENV` are the Kuma ones, `~/cs433/ml4s-ai-regulation-rsy` and
`~/venvs/cs433-ml4s`).

The job rebuilds its inputs twice: without headings (`data/processed/tier1/rebuild/`, the final corpus) and with
headings (`data/processed/tier1/rebuild_headings/`, a copy of the first-iteration corpus
`data/processed/m3/laws/corpus.csv`, which the current code cannot rebuild from the raw texts because it removes
headings). B4 compares both. To compare a rerun with git, write it to a new folder and run
`python scripts/kuma/collect_b.py --tier1-rerun results/tier1_rerun`.

What to check in the log:
- `laws mpnet (3778, 768)` and `laws mpnet (3996, 768)`: 3,778 units without headings, 3,996 with, as in the report;
- `saved 3778 units, rebuilt 3778 units, identical texts and order: True`.

## 4. Baselines next to M3, on the scale of A9

The job above writes `baselines/` (the baselines alone), `baselines_m3/` (the same plus M3 r0 / rc / r1 of the saved
run, `data/processed/m3/laws_nohead/rounds/`, no LLM call) and `baselines_grid/` (everything scored with the grid
rule of A9). The commands of these three steps:

```bash
python scripts/tier1/baselines.py --run data/processed/tier1/rebuild/laws --seeds 0 1 2 --device cuda \
    --out results/tier1/baselines
python scripts/tier1/baselines.py --run data/processed/tier1/rebuild/laws --seeds 0 1 2 --device cuda \
    --out results/tier1/baselines_m3 --m3-run data/processed/m3/laws_nohead --m3-cfg mpnet_kmeans_k12
PYTHONPATH=src python scripts/tier1/baselines_grid.py --baselines results/tier1/baselines_m3 \
    --out results/tier1/baselines_grid
```

Check: in `baselines_grid`, the M3 rows at level 11 equal A9 (`scripts/tier1/validate_grid.py`):
recall r0 0.39, rc 0.36, r1 0.48; precision 0.97, 0.82, 0.91.

## 5. Export the saved LLM outputs

Wherever `data/processed/m3/` is (it is in git). No LLM is run: the files of the Tier 1 run are copied with their
SHA-256, and the Ollama tag (`qwen2.5:7b`, recorded in every `meta.json` of the run) is written to `model.json`.

```bash
python scripts/tier1/export_llm_outputs.py --run data/processed/m3/laws_nohead --cfg mpnet_kmeans_k12 \
    --ollama-tag "qwen2.5:7b" --out results/tier1/m3/llm_outputs/laws_nohead
python scripts/tier1/export_llm_outputs.py --run data/processed/m3/all_notitles --cfg "mpnet+gc_kmeans_k12" \
    --ollama-tag "qwen2.5:7b" --out results/tier1/m3/llm_outputs/all_notitles
```

## 6. Bring the results back from a cluster

```bash
scp -r <user>@<cluster>:<path to the repository>/results/tier1 results/
```

## 7. Rerunning the LLM steps (optional, not needed for the results above)

The results above reuse the saved Tier 1 LLM outputs (`data/processed/m3/laws_nohead/rounds/`, exported in step 5).
To regenerate them with Qwen and compare with the saved run, use the commands of `src/tier1/crr.py`. Two rules:

- **Work in a fresh clone, never in your working copy.** `src/tier1/crr.py` writes into `data/processed/m3/laws/`,
  and `tier1.review` and `validate_grid.py` read `data/processed/m3/laws_nohead/`: the commands below move these
  folders around, which is only safe in a throwaway copy.
- **The human review is not rerun.** Its decisions (`docs/tier1/crr_review_decisions.yaml`) were written for the saved rc
  dimensions. r1 is regenerated from the saved reviewed list (`data/reviewed/reviewed_noheadings.json`).

Needs Ollama (https://ollama.com) with the same model, `ollama pull qwen2.5:7b`, and `ollama serve` running on the
machine that runs the steps (a GPU node on a cluster). About 1 hour on one GPU for laws, mpnet, k-means, seeds 0–2.
Even at temperature 0, another GPU or Ollama version can give slightly different answers: compare, do not expect
identical files.

```bash
git clone https://github.com/acuz/ml4s-ai-regulation-rsy.git rerun && cd rerun
python scripts/download_laws.py --dest data                     # raw texts, as in step 2
M=data/processed/m3
mv $M/laws $M/laws_saved && mv $M/laws_nohead $M/laws_nohead_saved
# corpus without headings, embeddings, clusters (seeds 0-2), then put them where src/tier1/crr.py reads them
python scripts/tier1/build_runs.py corpus  --out data/processed/m3_new --laws-only
python scripts/tier1/build_runs.py embed   --out data/processed/m3_new --corpus laws --models mpnet --device cuda
python scripts/tier1/build_runs.py cluster --out data/processed/m3_new --corpus laws --models mpnet --methods kmeans --seeds 0 1 2 --device cuda
mv data/processed/m3_new/laws $M/laws
# LLM rounds: r0 (read), rc (consensus), r1 (refine with the saved reviewed list)
python src/tier1/crr.py read      --corpus laws --models mpnet --methods kmeans --seeds 0 1 2 --device cuda
python src/tier1/crr.py consensus --corpus laws --models mpnet --methods kmeans --seeds 0 1 2
python src/tier1/crr.py refine    --corpus laws --models mpnet --methods kmeans --seeds 0 1 2 --device cuda \
    --revised data/reviewed/reviewed_noheadings.json
# score against the grid (A9 rule): no_headings rows = the rerun, with_headings rows = the saved run
mv $M/laws $M/laws_nohead && mv $M/laws_saved $M/laws
PYTHONPATH=src python scripts/tier1/validate_grid.py --out results/tier1/m3_rerun
```

Compare `results/tier1/m3_rerun/validation_summary.csv` (no headings, mpnet) with the saved run in
`results/tier1/m3/validation_summary.csv`: recall at level 11 0.39 / 0.36 / 0.48 for r0 / rc / r1, precision
0.97 / 0.82 / 0.91. This sequence has not yet been run end to end.

## Reproducibility

- Seeds: k-means `random_state = seed`; seeds 0–4 for stability, 0–2 for the baselines and the LLM runs; every seed
  s > 0 is fitted on a random 80 % of the units (`numpy.random.default_rng(s)`), as in `src/tier1/crr.py`.
- Embeddings computed on another GPU can differ in the last digits, so cluster labels can differ slightly;
  the corpus itself is identical.
- No result is overwritten; every result folder or file has a `command.json` with the command, seed and commit.
- The LLM rounds are not regenerated for these results: the saved outputs are used (step 5); see step 7 to rerun them.
