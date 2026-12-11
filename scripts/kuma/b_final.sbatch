#!/bin/bash
# FINAL RUN of person B (Mon 7 - Tue 8 Dec), on 100 % of provisions.csv. From the repository root:
#     sbatch scripts/kuma/b_final.sbatch
#   Part 1  NLI (M2, frozen settings below, frozen codebook docs/tier2/codebook.yaml):
#           scores_nli.csv (English), scores_nli_original.csv (ko/zh/it/pt, multilingual model),
#           scores on the validation inputs, then src/tier2/validate.py
#   Part 2  Llama 3.1 8B, shared prompt (scripts/kuma/llm_vllm_a.py), prompt v1.0 -> try llama_bf16_final
#           (= results/tier2/llama_v1/). The final Llama (prompt try5) is b_llama_final.sbatch.
# Inputs (in git): data/processed/tier2/provisions_v3/provisions.csv, validation_inputs/, split_v1/.
# Outputs: data/processed/tier2/final_B_rel<NLI_REL>/ (NLI) and data/processed/tier2/llm_tries/llama/ (Llama);
#   never results/: the committed copies are results/tier2/nli/ and results/tier2/llama_v1/ (scripts/kuma/README.md).
# Frozen NLI settings: DeBERTa-v3-large (English) / mDeBERTa-v3-base (originals), cue hypotheses (nli_cues.yaml),
#   prob mode entail3, cue threshold 0.9 (from src/tier2/tune_m2.py, b_tune_m2.sbatch), relevance threshold
#   NLI_REL = 0.5 (codebook relevance.nli_threshold; the tuned 0.0 made NLI call everything relevant, V9 = 0 %).
# ONLY_NLI=1 skips Llama:          sbatch --export=ALL,ONLY_NLI=1 scripts/kuma/b_final.sbatch
# Llama variant (plain|reasoning): sbatch --export=ALL,VARIANT=reasoning scripts/kuma/b_final.sbatch
#SBATCH --job-name=ml4s-b-final
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$REPO/scripts/kuma/env.sh" ] || { echo "run from the repository root: sbatch scripts/kuma/b_final.sbatch"; exit 1; }
source "$REPO/scripts/kuma/env.sh"      # venv, model caches, cd to the repository root
export HF_HUB_OFFLINE=1
P="$T2/provisions_v3/provisions.csv"
I="$T2/validation_inputs"
CB="docs/tier2/codebook.yaml"
NLI_REL="${NLI_REL:-0.5}"
OUT="$T2/final_B_rel$NLI_REL"
VARIANT="${VARIANT:-plain}"
for f in "$P" "$I/counterfactuals.csv" "$I/v5_sample.csv" "$T2/split_v1/split.csv"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"
mkdir -p "$OUT/validation"
echo "commit: $(git rev-parse HEAD) | provisions: $P ($(md5sum "$P" | cut -c1-12)) | Llama variant: $VARIANT"

# ---------------- Part 1: NLI (frozen settings)
NLI_ARGS="--codebook $CB --hypothesis-set cues --prob-mode entail3 --cue-threshold 0.9 --rel-threshold $NLI_REL --batch-size 64"
NLI_EN="python src/tier2/m2_nli.py --model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli $NLI_ARGS"
NLI_ML="python src/tier2/m2_nli.py --model MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 $NLI_ARGS"
echo "=== NLI main, originals, validation inputs"
$NLI_EN --input "$P" --output "$OUT/scores_nli.csv"
$NLI_ML --input "$P" --output "$OUT/scores_nli_original.csv" --text-col text_original
$NLI_ML --input "$P" --output "$OUT/v10en/scores_nli.csv"     # V10 like for like: multilingual model on English
for f in calibration controls_irrelevant counterfactuals; do
  $NLI_EN --input "$I/$f.csv" --output "$OUT/validation/scores_$f.csv"
done
$NLI_EN --input "$I/v5_sample.csv" --output "$OUT/v5/paraphrase/scores_nli.csv" --cues-file src/tier2/nli_cues_paraphrased.yaml
echo "=== NLI: format check and validate.py"
python src/tier2/format_check.py scores "$OUT/scores_nli.csv" --provisions "$P" || true
[ -f "$OUT/validation_report/validation_summary.csv" ] || \
  python src/tier2/validate.py --method nli --provisions "$P" --scores "$OUT/scores_nli.csv" \
    --inputs "$I" --input-scores "$OUT/validation" --rerun-scores "$OUT/v5/paraphrase/scores_nli.csv" \
    --out "$OUT/validation_report"

# ---------------- Part 2: Llama, shared prompt, test side + full provisions.csv
[ "${ONLY_NLI:-0}" = "1" ] && { echo "done (NLI only) -> $OUT"; exit 0; }
echo "=== Llama ($VARIANT)"
if [ "$VARIANT" = "reasoning" ]; then TRY="--try-reasoning llama_bf16_reasoning_final"; else TRY="--try llama_bf16_final"; fi
python scripts/kuma/llm_vllm_a.py --method llama \
    --split "$T2/split_v1" --side test --root "$T2/llm_tries/llama" $TRY \
    --full-provisions "$P" --steps main,inputs,v5,v10,validate
echo "done"
echo "  NLI:   $OUT/scores_nli.csv  $OUT/scores_nli_original.csv  $OUT/validation_report/"
echo "  Llama: $T2/llm_tries/llama/test/llama_bf16_*final/all/scores_llama.csv (+ _original.csv, validation_report/)"
