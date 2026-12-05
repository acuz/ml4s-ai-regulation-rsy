#!/bin/bash
# Llama final run with the CURRENT shared prompt of the team (Sara's code in ~/cs433/ml4s-A, updated from main).
# Same steps as part 2 of b_final.sbatch, under a new try name: her code refuses to resume a try whose prompt
# files changed, so every prompt version gets its own folder (nothing is overwritten).
#   TEST side + full provisions.csv: all/scores_llama.csv, all/scores_llama_original.csv,
#   validation inputs, V5 variants, V10 originals, her validate.py.
#      sbatch --export=ALL,LLAMA_TRY=llama_bf16_try5_final ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_llama_final.sbatch
#SBATCH --job-name=cs433-b-llama-final
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
source "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"
export HF_HUB_OFFLINE=1
export A_REPO="$HOME/cs433/ml4s-A"
T="$A_REPO/data/processed/tier2"
P="$T/provisions_v3/provisions.csv"
TRY="${LLAMA_TRY:-llama_bf16_try5_final}"
for f in "$P" "$T/validation_inputs/counterfactuals.csv" "$T/split_v1/split.csv"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"
echo "provisions md5: $(md5sum "$P" | cut -c1-32)   (Sara's file: cd890295f86e406894516eee6b259b58)"
echo "prompt version (last codebook changelog lines):"
grep -n "^# 2026-" "$A_REPO/docs/tier2/codebook.yaml" | tail -3
grep -q '"duty"' "$A_REPO/docs/tier2/codebook.yaml" && echo "  -> prompt try4/try5 (topic, duty, who)" || echo "  -> WARNING: old prompt v1.0, update ~/cs433/ml4s-A first"
echo "=== Llama, try $TRY"
python "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/llm_vllm_a.py" --method llama \
    --split "$T/split_v1" --side test --root "$T/llm_tries/llama" --try "$TRY" \
    --full-provisions "$P" --steps main,inputs,v5,v10,validate
echo "done: $T/llm_tries/llama/test/$TRY/all/scores_llama.csv (+ _original.csv, validation_report/)"
