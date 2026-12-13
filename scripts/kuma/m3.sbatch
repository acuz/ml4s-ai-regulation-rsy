#!/bin/bash
# M3 weak supervision (Tier 2) rerun from the repository: bge-m3 embeddings of the 1,320 provisions (recomputed on
# the GPU), labelling functions on the final scores of the other five methods, Snorkel label model
# (scripts/tier2/run_m3_agreement.py --set final --steps m3). From anywhere on Kuma:
#     sbatch --export=ALL,RUN=<run folder> ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/m3.sbatch
# Output: $RUN/tier2/m3/m3_final/ (scores_ws.csv, command.json with the share of rows identical to
# results/tier2/provision_enforcement/m3/scores_ws.csv). Model: BAAI/bge-m3 (download_models.py --provisions).
#SBATCH --job-name=cs433-m3
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
export HF_HUB_OFFLINE=1
: "${RUN:?RUN (run folder) is not set}"
# without Snorkel, m3_ws.py falls back to a majority vote: different scores, so stop instead
python -c "import snorkel; print('snorkel', snorkel.__version__)" || { echo "snorkel missing: pip install snorkel (setup_kuma.sh)"; exit 1; }
OUT="$RUN/tier2/m3"
mkdir -p "$OUT"
echo "commit: $(git rev-parse HEAD) | scoring version: $TIER2_VERSION | output: $OUT"
python scripts/tier2/run_m3_agreement.py --set final --steps m3 --emb "$OUT/emb_bge_m3.npy" --out "$OUT"
echo "done -> $OUT/m3_final"
