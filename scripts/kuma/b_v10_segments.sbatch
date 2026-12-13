#!/bin/bash
# V10 with the same content on both sides (codebook 2026-12-07): score text_en of provisions_v10.csv
# (English translation of the WHOLE original segment; 275 rows) with NLI and Llama try5, same settings.
# The originals are not rescored: scores_<m>_original.csv stay valid. From anywhere on Kuma:
#     sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_v10_segments.sbatch
# Input (in git): data/processed/tier2/v10_segments/provisions_v10.csv (scripts/tier2/make_v10_segments.py).
# Output: data/processed/tier2/v10_segments/scores_{nli,llama}_v10_segments.csv ;
#   committed copies: results/tier2/method_runs/nli/ and results/tier2/method_runs/llama_try5/scores_*_v10_segments.csv.
#SBATCH --job-name=cs433-b-v10seg
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
export HF_HUB_OFFLINE=1
P10="$T2/v10_segments/provisions_v10.csv"   # input (in git)
OUT="$T2/v10_segments${OUTTAG:-}"           # outputs; OUTTAG (run_all.sh): a fresh folder per run
mkdir -p "$OUT"
CB="docs/tier2/codebook.yaml"
[ -f "$P10" ] || { echo "missing $P10 (python scripts/tier2/make_v10_segments.py)"; exit 1; }
echo "commit: $(git rev-parse HEAD) | scoring version: $TIER2_VERSION"
echo "=== NLI on the English segments: multilingual model, the same one that scored the originals"
python src/tier2/m2_nli.py --codebook "$CB" --model MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 \
    --hypothesis-set cues --prob-mode entail3 --cue-threshold 0.9 --rel-threshold 0.5 --batch-size 64 \
    --input "$P10" --output "$OUT/scores_nli_v10_segments$VSUF.csv"
echo "=== Llama try5 on the English segments (segments are long: context 16k)"
python scripts/kuma/llm_vllm_a.py --method llama \
    --score-file "$P10" --out "$OUT/scores_llama_v10_segments$VSUF.csv" --max-model-len 16384
echo "done -> $OUT"
