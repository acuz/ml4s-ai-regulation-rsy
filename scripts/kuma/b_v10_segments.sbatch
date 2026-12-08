#!/bin/bash
# V10 with the same content on both sides (Sara, codebook 2026-12-07): score text_en of provisions_v10.csv
# (English translation of the WHOLE original segment; 275 rows) with NLI and Llama try5, same settings.
# The originals are not rescored: scores_<m>_original.csv stay valid.
# Put Sara's provisions_v10.csv in ~/cs433/ml4s-A/data/processed/tier2/ first (not on git: law texts).
#      sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_v10_segments.sbatch
#SBATCH --job-name=cs433-b-v10seg
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
source "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"   # cd into B's src/tier2
export HF_HUB_OFFLINE=1
export A_REPO="$HOME/cs433/ml4s-A"
T="$A_REPO/data/processed/tier2"
P10="$T/provisions_v10.csv"
OUT="$T/v10_segments"
CB="$A_REPO/docs/tier2/codebook.yaml"
[ -f "$P10" ] || { echo "missing $P10 (Sara's file)"; exit 1; }
mkdir -p "$OUT"
echo "=== NLI on the English segments: multilingual model, the same one that scored the originals"
python m2_nli.py --codebook "$CB" --model MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 \
    --hypothesis-set cues --prob-mode entail3 --cue-threshold 0.9 --rel-threshold 0.5 --batch-size 64 \
    --input "$P10" --output "$OUT/scores_nli_v10_segments.csv"
echo "=== Llama try5 on the English segments (segments are long: context 16k)"
python "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/llm_vllm_a.py" --method llama \
    --score-file "$P10" --out "$OUT/scores_llama_v10_segments.csv" --max-model-len 16384
echo "done -> $OUT"
