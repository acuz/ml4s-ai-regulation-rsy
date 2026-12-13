#!/bin/bash
# Llama 3.1 8B final run with the frozen shared prompt (try5, codebook 2026-12-05). From anywhere on Kuma:
#     sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_llama_final.sbatch
#     sbatch --export=ALL,TIER2_VERSION=v2 ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_llama_final.sbatch   (v2 rules; default v3)
#     sbatch --export=ALL,LLAMA_TRY=<new name> scripts/kuma/b_llama_final.sbatch   (another prompt version)
# Same steps as part 2 of b_final.sbatch, under its own try name: src/tier2/llm_runs.py refuses to resume a try
# whose prompt files changed, so every prompt version gets its own folder (nothing is overwritten).
#   TEST side + full provisions.csv: all/scores_llama.csv, all/scores_llama_original.csv,
#   validation inputs, V5 variants, V10 originals, src/tier2/validate.py.
# Output: data/processed/tier2/llm_tries/llama/test/<try>/ ; committed copy: results/tier2/method_runs/llama_try5/.
#SBATCH --job-name=cs433-b-llama-final
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
export HF_HUB_OFFLINE=1
P="$T2/provisions_v3/provisions.csv"
TRY="${LLAMA_TRY:-llama_bf16_try5_final$VSUF${OUTTAG:-}}"   # v3 runs: llama_bf16_try5_final_v3; OUTTAG: run_all.sh
for f in "$P" "$T2/validation_inputs/counterfactuals.csv" "$T2/split_v1/split.csv"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"
echo "commit: $(git rev-parse HEAD) | scoring version: $TIER2_VERSION"
echo "provisions md5: $(md5sum "$P" | cut -c1-32)   (final file: cd890295f86e406894516eee6b259b58)"
echo "prompt version (last codebook changelog lines):"
grep -n "^# 2026-" docs/tier2/codebook.yaml | tail -3
grep -q '"duty"' docs/tier2/codebook.yaml && echo "  -> prompt try4/try5 (topic, duty, who)" || echo "  -> WARNING: not the frozen prompt try5"
echo "=== Llama, try $TRY"
python scripts/kuma/llm_vllm_a.py --method llama \
    --split "$T2/split_v1" --side test --root "$T2/llm_tries/llama" --try "$TRY" \
    --full-provisions "$P" --steps main,inputs,v5,v10,validate
echo "done: $T2/llm_tries/llama/test/$TRY/all/scores_llama.csv (+ _original.csv, validation_report/)"
