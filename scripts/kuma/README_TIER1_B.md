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
(it calls `src/method3.py` unchanged) into `data/processed/tier1/rebuild/`. That folder is not in git
(`.npy` files are ignored). The numbers, their files and the known limits are in `results/tier1/FACTS_B.md`.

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
by hand. A file whose hash differs is never overwritten. Everything after this step can also be checked without the
raw texts: the final corpus is in git (`data/processed/m3/laws_nohead/corpus.csv`).

## 3. Run: corpus, embeddings, clusters, counts, stability, choice of k, baselines

On a SLURM cluster (about 30 minutes on one L40S GPU):

```bash
sbatch scripts/kuma/b_tier1.sbatch
squeue -u $USER
tail -f ~/cs433/logs/cs433-b-tier1-<jobid>.out
```

The job script was written for the EPFL Kuma cluster: adapt `--partition`, `--qos`, `--account` and the paths in
`scripts/kuma/env.sh` (project folder, virtual environment, model cache) to your cluster. A step whose
`command.json` already exists is skipped, so a failed job can be resubmitted after fixing the cause.

Without SLURM, run the commands of `scripts/kuma/b_tier1.sbatch` one by one from the repository root,
with `--device cpu` (or `mps` on a Mac) instead of `--device cuda`.

What to check in the log:
- `laws mpnet (3778, 768)`: the corpus without headings has 3,778 units, as in the report;
- `saved 3778 units, rebuilt 3778 units, identical texts and order: True`.

## 4. Baselines next to M3, on the scale of A9

The job above writes `results/tier1/baselines/`, with the M3 rows only if `data/processed/m3/laws_nohead/rounds/`
was present (it is in git; the M3 rows reuse the saved run, no LLM call). The committed results come from a copy
without it, so M3 was added in a second run (`baselines_m3`). Then everything is scored with the grid rule of A9:

```bash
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

## Reproducibility

- Seeds: k-means `random_state = seed`; seeds 0–4 for stability, 0–2 for the baselines and the LLM runs; every seed
  s > 0 is fitted on a random 80 % of the units (`numpy.random.default_rng(s)`), as in `src/method3.py`.
- Embeddings computed on another GPU can differ in the last digits, so cluster labels can differ slightly;
  the corpus itself is identical.
- No result is overwritten; every result folder or file has a `command.json` with the command, seed and commit.
