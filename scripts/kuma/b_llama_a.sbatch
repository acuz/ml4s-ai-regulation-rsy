#!/bin/bash
# Llama tries on the TUNE side of split_v1 (prompt v1.0, 4-5 Dec), with the shared prompt and validation.
# Two tries, one engine: plain prompt, and the "reasoning" variant (comparison of methods). From the repository root:
#     sbatch scripts/kuma/b_llama_a.sbatch
#   1) validation inputs (calibration, counterfactuals, irrelevant controls, V5 sample) if missing (they are in git)
#   2) split_v1 (30 % tune / 70 % test, seed 0) if missing (in git)
#   3) the two Llama tries on tune: main, inputs, V5, validate.py, then the comparison table
# Output: data/processed/tier2/llm_tries/llama/tune/ ; nothing is ever overwritten (resumable).
#SBATCH --job-name=ml4s-b-llama-tune
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$REPO/scripts/kuma/env.sh" ] || { echo "run from the repository root: sbatch scripts/kuma/b_llama_a.sbatch"; exit 1; }
source "$REPO/scripts/kuma/env.sh"      # venv, model caches, cd to the repository root
export HF_HUB_OFFLINE=1
P="$T2/provisions_v3/provisions.csv"
I="$T2/validation_inputs"
[ -f "$P" ] || { echo "missing $P"; exit 1; }
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"
echo "commit: $(git rev-parse HEAD)"

echo "=== 1/3 validation inputs"
[ -f "$I/counterfactuals.csv" ] || python scripts/tier2/make_validation_inputs.py --provisions "$P" --out "$I"
[ -f "$I/v5_sample.csv" ] || python -c "import pandas as pd; pd.read_csv('$P', keep_default_na=False).sample(100, random_state=0).to_csv('$I/v5_sample.csv', index=False)"
echo "=== 2/3 tune / test split"
[ -d "$T2/split_v1" ] || python scripts/tier2/make_split.py --provisions "$P" --inputs "$I" --tune 0.3 --out "$T2/split_v1"
echo "=== 3/3 Llama tries on tune (bf16, vLLM offline)"
python scripts/kuma/llm_vllm_a.py --method llama \
    --split "$T2/split_v1" --side tune --root "$T2/llm_tries/llama" \
    --try llama_bf16_v1 --try-reasoning llama_bf16_reasoning_v1
echo "done: $T2/llm_tries/llama/tune/*/validation_report/"
