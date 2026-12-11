#!/bin/bash
# How the frozen NLI (M2) settings were chosen (3 Dec): src/tier2/tune_m2.py on the codebook calibration examples
# (V3, 24 scores), the 9 real 'tune' examples of src/tier2/calibration_real.yaml (27 scores) and the dev sample.
# Never uses the counterfactuals, the AI Safety Reports (V9) or the real 'test' examples. From the repository root:
#     sbatch scripts/kuma/b_tune_m2.sbatch
# Output: data/processed/tier2/tuning_m2/ (sanity_*.csv, grid_v1.csv, grid_v2.csv, detail_v2_best.csv,
#   tuning_dev.csv) and a "Suggested FROZEN" line at the end of the log. Skipped if the folder exists.
# Kept from this tuning: DeBERTa-v3-large, cue hypotheses, entail3, cue threshold 0.9. Not kept: relevance
#   threshold 0.0 (best on the calibration examples, but NLI then calls everything relevant: V9 = 0 %); the final
#   runs use the codebook value 0.5 (b_final.sbatch). See scripts/kuma/README.md.
#SBATCH --job-name=ml4s-b-tune-m2
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$REPO/scripts/kuma/env.sh" ] || { echo "run from the repository root: sbatch scripts/kuma/b_tune_m2.sbatch"; exit 1; }
source "$REPO/scripts/kuma/env.sh"      # venv, model caches, cd to the repository root
export HF_HUB_OFFLINE=1
DEV="$T2/dev_sample_v2/dev_sample.csv"
OUT="${OUT:-$T2/tuning_m2}"
[ -d "$OUT" ] && { echo "$OUT exists: not overwritten (set OUT to a new folder)"; exit 0; }
[ -f "$DEV" ] || { echo "missing $DEV"; exit 1; }
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"
echo "commit: $(git rev-parse HEAD) | dev sample: $DEV"
python src/tier2/tune_m2.py --dev "$DEV" --out-dir "$OUT"
echo "done - read: $OUT/*.csv and the 'Suggested FROZEN' line above"
