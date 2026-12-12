#!/bin/bash
# Part B, Tier 1 results (plan of 10 Dec, B3-B7): corpus counts, clustering stability with std, choice of k,
# baselines in the settings of M3 (+ the A9 grid rule), export of the saved LLM outputs. No LLM is run.
# From anywhere on Kuma:
#     sbatch --export=ALL,RES=results/tier1_rerun ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_tier1.sbatch   (rerun into a new folder, then
#                                                     python scripts/kuma/collect_b.py --tier1-rerun results/tier1_rerun)
#     sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_tier1.sbatch              (RES=results/tier1: only the result files that are missing)
#     DEVICE=cpu bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_tier1.sbatch     (without SLURM)
#     FORCE=1 ...   also rebuild inputs that are in git;   ALL=1 ...   also the mixed corpus (needs data/scholarship/)
# Inputs rebuilt by scripts/tier1/build_runs.py (gitignored; a file there that is not in git is rebuilt at every run):
#   data/processed/tier1/rebuild/laws/            final corpus WITHOUT headings: from the raw law texts if all 24
#                                                 are there, else the saved corpus (CORPUS_SOURCE=auto|raw|saved)
#   data/processed/tier1/rebuild_headings/laws/   first iteration WITH headings: copy of data/processed/m3/laws/corpus.csv
#   each with embeddings (mpnet, bge, e5) and k-means / Ward / HDBSCAN clusters (k = 12, seeds 0-4; + mpnet k-means
#   k = 23, seeds 0-2, with headings: the wide option of the report).
# Result files in $RES (default results/tier1/): a step whose command.json exists is skipped (never overwritten).
# Models: python scripts/kuma/download_models.py --tier1 (once, on the login node).
#SBATCH --job-name=cs433-b-tier1
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
export HF_HUB_OFFLINE=1
R="data/processed/tier1/rebuild"
RH="data/processed/tier1/rebuild_headings"
RES="${RES:-results/tier1}"
DEVICE="${DEVICE:-cuda}"
F=""; [ "${FORCE:-0}" = "1" ] && F="--force"
B="python scripts/tier1/build_runs.py"
echo "commit: $(git rev-parse HEAD 2>/dev/null || echo 'none (not a git clone)') | results -> $RES"
# a step whose command.json exists has finished and is skipped (so the job can be resubmitted after a failure)
done_() { [ -f "$1" ] && echo "already done ($1), skipped"; }

echo "=== B2 check: raw texts = our version (SHA-256)"
python scripts/download_laws.py --check --dest data || echo "!! some raw texts differ or are missing (the saved corpus is used)"

echo "=== inputs without headings (final corpus: 3,778 units)"
if [ "${ALL:-0}" = "1" ]; then $B corpus --out "$R" $F; else $B corpus --out "$R" --laws-only --corpus-source "${CORPUS_SOURCE:-auto}" $F; fi
$B embed --out "$R" --corpus laws --models mpnet bge e5 --device "$DEVICE" $F
$B cluster --out "$R" --corpus laws --models mpnet bge e5 --methods kmeans ward_km hdbscan --seeds 0 1 2 3 4 --device "$DEVICE" $F
if [ "${ALL:-0}" = "1" ]; then
  $B embed --out "$R" --corpus abstracts --models mpnet --device "$DEVICE" $F
  $B embed --out "$R" --corpus all --models mpnet --device "$DEVICE" $F
  $B cluster --out "$R" --corpus all --models mpnet+gc --methods kmeans --seeds 0 1 2 3 4 --device "$DEVICE" $F
fi
echo "=== inputs with headings (first iteration: 3,996 units, saved corpus)"
$B corpus --out "$RH" --laws-only --corpus-source saved --saved-corpus data/processed/m3/laws/corpus.csv $F
$B embed --out "$RH" --corpus laws --models mpnet bge e5 --device "$DEVICE" $F
$B cluster --out "$RH" --corpus laws --models mpnet bge e5 --methods kmeans ward_km hdbscan --seeds 0 1 2 3 4 --device "$DEVICE" $F
$B cluster --out "$RH" --corpus laws --models mpnet --methods kmeans --k 23 --seeds 0 1 2 --device "$DEVICE" $F

echo "=== B3 corpus counts"
C="--corpus laws_noheadings=$R/laws/corpus.csv --corpus laws_headings=data/processed/m3/laws/corpus.csv"
for c in abstracts all all_bal; do [ -f "$R/$c/corpus.csv" ] && C="$C --corpus ${c}_noheadings=$R/$c/corpus.csv"; done
done_ "$RES/corpus_stats.command.json" || python scripts/tier1/corpus_stats.py --out "$RES/corpus_stats.csv" $C

echo "=== B4 clustering stability with std over 5 seeds"
S="--run laws_noheadings=$R/laws --run laws_headings=$RH/laws"
[ -d "$R/all/clusters" ] && S="$S --run all_noheadings=$R/all"
done_ "$RES/clustering_summary.command.json" || python scripts/tier1/clustering_summary.py --out "$RES/clustering_summary.csv" $S

echo "=== B5 choice of k (elbow, silhouette, k = 10 / 12 / 15)"
done_ "$RES/k/command.json" || python scripts/tier1/choose_k.py --run "$R/laws" --models mpnet bge e5 --out "$RES/k"

echo "=== B6 baselines in the settings of M3 (laws without headings, mpnet, k = 12, seeds 0 1 2), then the A9 grid rule"
done_ "$RES/baselines/command.json" || python scripts/tier1/baselines.py --run "$R/laws" --seeds 0 1 2 --device "$DEVICE" --out "$RES/baselines"
done_ "$RES/baselines_m3/command.json" || python scripts/tier1/baselines.py --run "$R/laws" --seeds 0 1 2 --device "$DEVICE" \
    --out "$RES/baselines_m3" --m3-run data/processed/m3/laws_nohead --m3-cfg mpnet_kmeans_k12
done_ "$RES/baselines_grid/command.json" || PYTHONPATH=src python scripts/tier1/baselines_grid.py --baselines "$RES/baselines_m3" --out "$RES/baselines_grid"

echo "=== B7 saved Tier 1 LLM outputs (no LLM call: copies with SHA-256)"
done_ "$RES/m3/llm_outputs/laws_nohead/command.json" || python scripts/tier1/export_llm_outputs.py \
    --run data/processed/m3/laws_nohead --cfg mpnet_kmeans_k12 --ollama-tag "qwen2.5:7b" --out "$RES/m3/llm_outputs/laws_nohead"
done_ "$RES/m3/llm_outputs/all_notitles/command.json" || python scripts/tier1/export_llm_outputs.py \
    --run data/processed/m3/all_notitles --cfg "mpnet+gc_kmeans_k12" --ollama-tag "qwen2.5:7b" --out "$RES/m3/llm_outputs/all_notitles"

echo "=== check: the rebuilt corpus against the saved final corpus (in git)"
python - <<'PY'
import pandas as pd
a = pd.read_csv("data/processed/m3/laws_nohead/corpus.csv"); b = pd.read_csv("data/processed/tier1/rebuild/laws/corpus.csv")
same = len(a) == len(b) and (a.text.values == b.text.values).all() and (a.source.values == b.source.values).all()
print(f"saved {len(a)} units, rebuilt {len(b)} units, identical texts and order: {same}")
PY
echo "done -> $RES"
