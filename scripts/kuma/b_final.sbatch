#!/bin/bash
# Final M2 NLI run (person B, 7-8 Dec), on 100 % of provisions.csv. From anywhere on Kuma:
#     sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_final.sbatch
#     sbatch --export=ALL,TIER2_VERSION=v2 ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_final.sbatch   (v2 rules; default v3)
#   scores_nli.csv (English), scores_nli_original.csv (ko/zh/it/pt, multilingual model), scores on the validation
#   inputs, V5 paraphrase, then src/tier2/validate.py. Frozen codebook docs/tier2/codebook.yaml.
# Inputs (in git): data/processed/tier2/provisions_v3/provisions.csv, validation_inputs/, split_v1/.
# Output: data/processed/tier2/final_B_rel<NLI_REL>/ ; never results/: scripts/kuma/collect_b.py rebuilds
#   results/tier2/method_runs/nli/ from it (TEST side, validation report, V10) and compares with git.
# Frozen NLI settings: DeBERTa-v3-large (English) / mDeBERTa-v3-base (originals), cue hypotheses (nli_cues.yaml),
#   prob mode entail3, cue threshold 0.9 (from src/tier2/tune_m2.py, b_tune_m2.sbatch), relevance threshold
#   NLI_REL = 0.5 (codebook relevance.nli_threshold; the tuned 0.0 made NLI call everything relevant, V9 = 0 %).
#SBATCH --job-name=cs433-b-final
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
export HF_HUB_OFFLINE=1
P="$T2/provisions_v3/provisions.csv"
I="$T2/validation_inputs"
CB="docs/tier2/codebook.yaml"
NLI_REL="${NLI_REL:-0.5}"
OUT="$T2/final_B_rel$NLI_REL$VSUF${OUTTAG:-}"   # v3 runs: final_B_rel0.5_v3; OUTTAG (run_all.sh): a fresh folder per run
for f in "$P" "$I/counterfactuals.csv" "$I/v5_sample.csv" "$T2/split_v1/split.csv"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU visible:', ok); sys.exit(0 if ok else 'no GPU')"
mkdir -p "$OUT/validation"
echo "commit: $(git rev-parse HEAD) | scoring version: $TIER2_VERSION | provisions: $P ($(md5sum "$P" | cut -c1-12))"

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

echo "done -> $OUT/scores_nli.csv  $OUT/scores_nli_original.csv  $OUT/validation_report/"
