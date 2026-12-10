# Part B (Yahya) — Tier 1 results before the freeze (Sat 12 Dec, 20:00)

All scripts only read the Tier 1 code in `src/` (no method is changed) and write into new folders.
A result file that already exists is never overwritten: to rerun, write to a new `--out` / `RES=...`.

| Task | Script | Output | Where it runs |
|---|---|---|---|
| B1 data layout | done in git by Sara's commit 99ae0e6 (processed data pushed); raw texts in `data/raw/` via B2 | | |
| B2 raw texts | `scripts/download_laws.py` (`--check`, `--write-sources`) | `data/raw/SOURCES.csv` (versioned) | PC or Kuma |
| B3 corpus counts | `scripts/tier1/corpus_stats.py` | `results/tier1/corpus_stats.csv`, `_by_text.csv` | Kuma job |
| B4 stability ± std | `scripts/tier1/clustering_summary.py` | `results/tier1/clustering_summary.csv`, `_pairs.csv`, `.png` | Kuma job |
| B5 choice of k | `scripts/tier1/choose_k.py` | `results/tier1/k/` | Kuma job |
| B6 baselines | `scripts/tier1/baselines.py` | `results/tier1/baselines/` | Kuma job |
| B7 LLM outputs | `scripts/tier1/export_llm_outputs.py` | `results/tier1/m3/llm_outputs/` | wherever `laws_nohead/` is |

The Kuma job rebuilds the corpus without headings (3,778 units), the embeddings (mpnet, BGE, E5) and the
clusters (k-means, Ward on k-means centres, HDBSCAN; k = 12; seeds 0–4) with `scripts/tier1/build_runs.py`,
which calls `src/method3.py` unchanged, into `data/processed/tier1/rebuild/`.

## 1. PC (PowerShell, in the repo folder): copy what git does not have

Since Sara's commit "Data: push processed data", the corpora, translations and rounds are in git, but not the
raw law texts (`data/national_laws/`) nor any `.npy` (cluster labels, embeddings, `labels.npy`).

```powershell
scp -r data\national_laws skalli@kuma.hpc.epfl.ch:~/cs433/ml4s-ai-regulation-rsy/data/
scp -r data\policy skalli@kuma.hpc.epfl.ch:~/cs433/ml4s-ai-regulation-rsy/data/
scp -r data\processed\m3\laws\clusters skalli@kuma.hpc.epfl.ch:~/cs433/ml4s-ai-regulation-rsy/data/processed/m3/laws/
```
The last line brings the cluster labels of the first iteration (with headings), for the comparison in B4.
If you get the `.npy` of the final run from the Drive (`laws_nohead/clusters/`, `rounds/*/labels.npy`), copy
them the same way: B6 then adds purity and stability for M3, and the job compares saved and rebuilt clusters.

## 2. Kuma, login node: get the branch, install the 3 missing packages, download the 3 models

```bash
cd ~/cs433/ml4s-ai-regulation-rsy && git fetch && git switch tier1-b-results && git pull
source scripts/kuma/env.sh && cd ~/cs433/ml4s-ai-regulation-rsy
pip install -q umap-learn pymupdf beautifulsoup4 sentence-transformers
python -c "from sentence_transformers import SentenceTransformer as S; [S(m) for m in ['sentence-transformers/all-mpnet-base-v2','BAAI/bge-base-en-v1.5','intfloat/e5-base-v2']]"
python scripts/download_laws.py --check --dest data        # 24 / 24 expected
```

## 3. Kuma: run (about 30 min), follow, check

```bash
sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_tier1.sbatch
squeue -u $USER
tail -f ~/cs433/logs/cs433-b-tier1-<jobid>.out
```
In the log: `laws: 3778 units` (same corpus as the report) and, if `laws_nohead` was copied, the ARI between
the saved and the rebuilt k-means clusters (1.000 = identical).

## 4. B7, where `data/processed/m3/laws_nohead/` is (Kuma after step 1, or the PC)

```bash
# the exact model: on the machine/Colab that ran Tier 1, save `ollama list` and `ollama show qwen2.5:7b`
python scripts/tier1/export_llm_outputs.py --run data/processed/m3/laws_nohead --cfg mpnet_kmeans_k12 \
    --ollama-tag "qwen2.5:7b" --ollama-info ollama_list.txt ollama_show.txt \
    --out results/tier1/m3/llm_outputs/laws_nohead
python scripts/tier1/export_llm_outputs.py --run data/processed/m3/all_notitles --cfg "mpnet+gc_kmeans_k12" \
    --ollama-tag "qwen2.5:7b" --ollama-info ollama_list.txt ollama_show.txt \
    --out results/tier1/m3/llm_outputs/all_notitles
```

## 5. Bring the results back to the PC and commit them on the branch

```powershell
scp -r skalli@kuma.hpc.epfl.ch:~/cs433/ml4s-ai-regulation-rsy/results/tier1 results\
git add results/tier1
git commit -m "Tier 1 B: corpus counts, clustering stability with std, choice of k, baselines (no headings)"
git push
```
