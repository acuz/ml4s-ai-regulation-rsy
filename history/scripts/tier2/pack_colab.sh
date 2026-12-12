#!/bin/sh
# Zip for Colab: code + Tier 2 prompt files + Tier 2 inputs (no results, no law files).
# Upload the zip to MyDrive/, then run notebooks/tier2/m4_llm_tries.ipynb on Colab.
#   sh scripts/tier2/pack_colab.sh   (from the repo root)
set -e
REPO=$(basename "$PWD")
OUT=data/processed/tier2/colab_upload/ml4s_tier2_colab_$(date +%Y%m%d_%H%M).zip
mkdir -p "$(dirname "$OUT")"
cd ..
zip -q -r "$REPO/$OUT" "$REPO/src" "$REPO/docs/tier2" "$REPO/notebooks/tier2" "$REPO/scripts/tier2" \
  "$REPO/data/processed/tier2/provisions_v3/provisions.csv" "$REPO/data/processed/tier2/split_v1" "$REPO/data/processed/tier2/scores_qwen_v3/tune/try0_old_prompt" \
  -x "*/__pycache__/*" "*.pdf"
cd "$REPO"
echo "-> $OUT  (rename it ml4s_tier2_colab.zip on Drive)"
