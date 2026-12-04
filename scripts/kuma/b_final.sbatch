#!/bin/bash
# FINAL RUN of person B (Mon 7 - Tue 8), on 100 % of provisions.csv. Run ONCE, after the team has frozen the prompt.
#   Part 1  NLI (M2, frozen settings, Sara's frozen codebook v1.0):
#           scores_nli.csv (English), scores_nli_original.csv (ko/zh/it/pt, multilingual model),
#           scores on Sara's validation inputs, then her validate.py
#   Part 2  Llama 3.1 8B with Sara's shared prompt (llm_vllm_a.py): her run_try on the TEST side + full file:
#           all/scores_llama.csv, all/scores_llama_original.csv, validation inputs, V5, V10, her validate.py
# Inputs: ~/cs433/ml4s-A/data/processed/tier2/provisions_v3/provisions.csv (put Sara's official file there),
#         validation_inputs/ and split_v1/ (made by b_llama_a.sbatch). Nothing is ever overwritten (resumable).
# NLI relevance threshold: NLI_REL (default 0.5 = codebook relevance.nli_threshold and WP_B; the 0.0 of the dev
#   tuning made NLI call everything relevant, V9 = 0 %). ONLY_NLI=1 skips Llama.
#      sbatch --export=ALL,ONLY_NLI=1 ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_final.sbatch
# Llama variant: VARIANT=plain (default) or VARIANT=reasoning, e.g.
#      sbatch --export=ALL,VARIANT=plain ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_final.sbatch
#SBATCH --job-name=cs433-b-final
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
source "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"   # cd into B's src/tier2
export HF_HUB_OFFLINE=1
export A_REPO="$HOME/cs433/ml4s-A"
T="$A_REPO/data/processed/tier2"
P="$T/provisions_v3/provisions.csv"
I="$T/validation_inputs"
CB="$A_REPO/docs/tier2/codebook.yaml"
NLI_REL="${NLI_REL:-0.5}"
OUT="$T/final_B_rel$NLI_REL"        # NLI outputs; Llama outputs in $T/llm_tries/llama/test/<try>/
VARIANT="${VARIANT:-plain}"
for f in "$P" "$I/counterfactuals.csv" "$I/v5_sample.csv" "$T/split_v1/split.csv"; do
  [ -e "$f" ] || { echo "missing $f (run b_llama_a.sbatch first)"; exit 1; }
done
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"
mkdir -p "$OUT/validation"
echo "provisions: $P ($(md5sum "$P" | cut -c1-12)) | Llama variant: $VARIANT"

# ---------------- Part 1: NLI (frozen settings, see b_full.sbatch)
NLI_ARGS="--codebook $CB --hypothesis-set cues --prob-mode entail3 --cue-threshold 0.9 --rel-threshold $NLI_REL --batch-size 64"
NLI_EN="python m2_nli.py --model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli $NLI_ARGS"
NLI_ML="python m2_nli.py --model MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 $NLI_ARGS"
echo "=== NLI main, originals, validation inputs"
$NLI_EN --input "$P" --output "$OUT/scores_nli.csv"
$NLI_ML --input "$P" --output "$OUT/scores_nli_original.csv" --text-col text_original
$NLI_ML --input "$P" --output "$OUT/v10en/scores_nli.csv"     # V10 like for like: multilingual model on English
for f in calibration controls_irrelevant counterfactuals; do
  $NLI_EN --input "$I/$f.csv" --output "$OUT/validation/scores_$f.csv"
done
$NLI_EN --input "$I/v5_sample.csv" --output "$OUT/v5/paraphrase/scores_nli.csv" --cues-file nli_cues_paraphrased.yaml
echo "=== NLI: Sara's format check and validate.py"
python "$A_REPO/src/tier2/format_check.py" scores "$OUT/scores_nli.csv" --provisions "$P" || true
[ -f "$OUT/validation_report/validation_summary.csv" ] || \
  python "$A_REPO/src/tier2/validate.py" --method nli --provisions "$P" --scores "$OUT/scores_nli.csv" \
    --inputs "$I" --input-scores "$OUT/validation" --rerun-scores "$OUT/v5/paraphrase/scores_nli.csv" \
    --out "$OUT/validation_report"

# ---------------- Part 2: Llama, frozen shared prompt, test side + full provisions.csv
[ "${ONLY_NLI:-0}" = "1" ] && { echo "done (NLI only) -> $OUT"; exit 0; }
echo "=== Llama ($VARIANT)"
if [ "$VARIANT" = "reasoning" ]; then TRY="--try-reasoning llama_bf16_reasoning_final"; else TRY="--try llama_bf16_final"; fi
python "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/llm_vllm_a.py" --method llama \
    --split "$T/split_v1" --side test --root "$T/llm_tries/llama" $TRY \
    --full-provisions "$P" --steps main,inputs,v5,v10,validate
echo "done"
echo "  NLI:   $OUT/scores_nli.csv  $OUT/scores_nli_original.csv  $OUT/validation_report/"
echo "  Llama: $T/llm_tries/llama/test/llama_bf16_*final/all/scores_llama.csv (+ _original.csv, validation_report/)"
