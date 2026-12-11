#!/bin/bash
# Part B, Tier 1 results (plan of 10 Dec, tasks B3-B6): corpus counts, clustering stability with std,
# choice of k, baselines in the settings of M3. No LLM. From the repository root:
#     sbatch scripts/kuma/b_tier1.sbatch            (or: bash scripts/kuma/b_tier1.sbatch, with DEVICE=cpu)
#     sbatch --export=ALL,FORCE=1 ...                also rebuild inputs that are in git (see below)
#     sbatch --export=ALL,ALL=1 ...                  also the mixed corpus (laws + abstracts, mpnet+gc): needs data/scholarship/
#     sbatch --export=ALL,RES=results/tier1_rerun ... write the result files into a new folder
# Inputs rebuilt by scripts/tier1/build_runs.py into data/processed/tier1/rebuild/ (gitignored, never data/processed/m3/):
#   a file there that is not in git is rebuilt at every run; a file in git is kept unless FORCE=1.
#   The laws corpus comes from the raw law texts if all 24 are there (scripts/download_laws.py), otherwise from the
#   saved final corpus data/processed/m3/laws_nohead/corpus.csv (CORPUS_SOURCE=auto|raw|saved).
# Result files in $RES (default results/tier1/): a step whose command.json exists is skipped (never overwritten).
# Models: python scripts/kuma/download_models.py --tier1 (once, on the login node).
#SBATCH --job-name=ml4s-b-tier1
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$REPO/scripts/kuma/env.sh" ] || { echo "run from the repository root: sbatch scripts/kuma/b_tier1.sbatch"; exit 1; }
source "$REPO/scripts/kuma/env.sh"      # venv, model caches, cd to the repository root
export HF_HUB_OFFLINE=1
R="data/processed/tier1/rebuild"
RES="${RES:-results/tier1}"
DEVICE="${DEVICE:-cuda}"
F=""; [ "${FORCE:-0}" = "1" ] && F="--force"
B="python scripts/tier1/build_runs.py"
echo "commit: $(git rev-parse HEAD 2>/dev/null || echo 'none (not a git clone)')"
# a step whose command.json exists has finished and is skipped (so the job can be resubmitted after a failure)
done_() { [ -f "$1" ] && echo "already done ($1), skipped"; }

echo "=== B2 check: raw texts = our version (SHA-256)"
python scripts/download_laws.py --check --dest data || echo "!! some raw texts differ or are missing (see above)"

echo "=== corpora (headings removed by src/data.py), laws must have 3,778 units"
if [ "${ALL:-0}" = "1" ]; then $B corpus --out "$R" $F; else $B corpus --out "$R" --laws-only --corpus-source "${CORPUS_SOURCE:-auto}" $F; fi
echo "=== embeddings"
$B embed --out "$R" --corpus laws --models mpnet bge e5 --device "$DEVICE" $F
echo "=== clusters: 3 models x 3 methods x 5 seeds, k = 12 (as in the report, now without headings)"
$B cluster --out "$R" --corpus laws --models mpnet bge e5 --methods kmeans ward_km hdbscan --seeds 0 1 2 3 4 --device "$DEVICE" $F
if [ "${ALL:-0}" = "1" ]; then
  $B embed --out "$R" --corpus abstracts --models mpnet --device "$DEVICE" $F
  $B embed --out "$R" --corpus all --models mpnet --device "$DEVICE" $F
  $B cluster --out "$R" --corpus all --models mpnet+gc --methods kmeans --seeds 0 1 2 3 4 --device "$DEVICE" $F
fi

echo "=== B3 corpus counts"
C="--corpus laws_noheadings=$R/laws/corpus.csv"
[ -f data/processed/m3/laws/corpus.csv ] && C="$C --corpus laws_headings=data/processed/m3/laws/corpus.csv"
for c in abstracts all all_bal; do [ -f "$R/$c/corpus.csv" ] && C="$C --corpus ${c}_noheadings=$R/$c/corpus.csv"; done
done_ "$RES/corpus_stats.command.json" || python scripts/tier1/corpus_stats.py --out "$RES/corpus_stats.csv" $C

echo "=== B4 clustering stability with std over 5 seeds"
S="--run laws_noheadings=$R/laws"
[ -d data/processed/m3/laws/clusters ] && S="$S --run laws_headings=data/processed/m3/laws"
[ -d "$R/all/clusters" ] && S="$S --run all_noheadings=$R/all"
done_ "$RES/clustering_summary.command.json" || python scripts/tier1/clustering_summary.py --out "$RES/clustering_summary.csv" $S

echo "=== B5 choice of k (elbow, silhouette, k = 10 / 12 / 15)"
done_ "$RES/k/command.json" || python scripts/tier1/choose_k.py --run "$R/laws" --models mpnet bge e5 --out "$RES/k"

echo "=== B6 baselines in the settings of M3 (laws without headings, mpnet, k = 12, seeds 0 1 2)"
M=""
[ -d data/processed/m3/laws_nohead/rounds ] && M="--m3-run data/processed/m3/laws_nohead --m3-cfg mpnet_kmeans_k12"
done_ "$RES/baselines/command.json" || python scripts/tier1/baselines.py --run "$R/laws" --seeds 0 1 2 --device "$DEVICE" --out "$RES/baselines" $M

echo "=== check: the rebuilt corpus against the saved final corpus (in git)"
python - <<'PY'
import pandas as pd
a = pd.read_csv("data/processed/m3/laws_nohead/corpus.csv"); b = pd.read_csv("data/processed/tier1/rebuild/laws/corpus.csv")
same = len(a) == len(b) and (a.text.values == b.text.values).all() and (a.source.values == b.source.values).all()
print(f"saved {len(a)} units, rebuilt {len(b)} units, identical texts and order: {same}")
PY
echo "=== check: the rebuilt k-means clusters against the saved final run (if its .npy files are there)"
if [ -f data/processed/m3/laws_nohead/clusters/mpnet_kmeans_k12/seed0.npy ]; then
python - <<'PY'
import numpy as np
from sklearn.metrics import adjusted_rand_score
for s in range(3):
    a = np.load(f"data/processed/m3/laws_nohead/clusters/mpnet_kmeans_k12/seed{s}.npy")
    b = np.load(f"data/processed/tier1/rebuild/laws/clusters/mpnet_kmeans_k12/seed{s}.npy")
    print(f"seed {s}: ARI(saved, rebuilt) = {adjusted_rand_score(a, b):.3f}  (1.000 = identical)")
PY
fi
echo "done -> $RES"
