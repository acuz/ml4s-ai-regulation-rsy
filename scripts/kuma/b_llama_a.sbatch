#!/bin/bash
# Llama with Sara's shared prompt and validation (branch tier2-person-a in ~/cs433/ml4s-A), TUNE side of her
# tune / test split. Two tries, one engine: plain prompt, and the "reasoning" variant (comparison of methods).
#   1) her validation inputs (calibration, counterfactuals, irrelevant controls, V5 sample) if missing
#   2) her split_v1 (30 % tune / 70 % test, seed 0) if missing
#   3) the two Llama tries on tune: main, inputs, V5, her validate.py, then the comparison table
# Everything is written under ~/cs433/ml4s-A/data/processed/tier2/ ; nothing is ever overwritten (resumable).
#      sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_llama_a.sbatch
#SBATCH --job-name=cs433-b-llama-a
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
source "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"
export HF_HUB_OFFLINE=1
export A_REPO="$HOME/cs433/ml4s-A"
cd "$A_REPO"
T="$A_REPO/data/processed/tier2"
P="$T/provisions_v3/provisions.csv"
I="$T/validation_inputs"
[ -f "$P" ] || { echo "missing $P (run a_provisions.sbatch first, or put Sara's file there)"; exit 1; }
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"

echo "=== 1/3 validation inputs"
[ -f "$I/counterfactuals.csv" ] || python scripts/tier2/make_validation_inputs.py --provisions "$P" --out "$I"
[ -f "$I/v5_sample.csv" ] || python -c "import pandas as pd; pd.read_csv('$P', keep_default_na=False).sample(100, random_state=0).to_csv('$I/v5_sample.csv', index=False)"
echo "=== 2/3 tune / test split"
[ -d "$T/split_v1" ] || python scripts/tier2/make_split.py --provisions "$P" --inputs "$I" --tune 0.3 --out "$T/split_v1"
echo "=== 3/3 Llama tries on tune (bf16, vLLM offline)"
python "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/llm_vllm_a.py" --method llama \
    --split "$T/split_v1" --side tune --root "$T/llm_tries/llama" \
    --try llama_bf16_v1 --try-reasoning llama_bf16_reasoning_v1
echo "done: $T/llm_tries/llama/tune/*/validation_report/"
