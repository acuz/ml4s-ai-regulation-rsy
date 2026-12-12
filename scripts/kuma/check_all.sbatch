#!/bin/bash
# Last job of run_all.sh: waits for the other jobs (afterany: it also runs if one failed), then compares everything
# with git and writes one summary. Nothing in results/tier1 or results/tier2 is overwritten. In the run folder:
#   SUMMARY.txt                     state of every job, every comparison, what to look at
#   jobs_state.txt, logs/           sacct and the log of every job
#   tier1/compare_with_git.csv      Tier 1 model steps (b_tier1: corpus, embeddings, clusters, B3-B7) vs git
#   tier2/compare_with_git.csv      NLI and Llama rebuilt from the job outputs (collect_b.py) vs git (v3: provision_enforcement)
#   tier2/compare_models.csv        Qwen, Mistral, M3 and the rebuilt provisions vs git (compare_scores.py)
#   recompute/compare.csv           every deterministic step of docs/RESULTS.md rerun from the committed code (recompute_all.py)
# Submitted by run_all.sh with RUN, JOBS (job ids), TIER (all, tier1, tier2) and OUTTAG.
#SBATCH --job-name=cs433-check-all
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -uo pipefail                        # no -e: compare as much as possible even if one step fails
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
export HF_HUB_OFFLINE=1                 # recompute_all.py loads all-mpnet-base-v2 from the cache (download_models.py --tier1)
: "${RUN:?RUN (run folder) is not set}"
TIER="${TIER:-all}"
OUTTAG="${OUTTAG:-}"
JOBS="$(echo "${JOBS:-}" | tr ':' ' ')"
PE="results/tier2/provision_enforcement"
mkdir -p "$RUN/logs" "$RUN/tier2"
S="$RUN/SUMMARY.txt"
{
  echo "Full rerun ($TIER), checked $(date '+%Y-%m-%d %H:%M') | commit $(git rev-parse HEAD) | scoring version $TIER2_VERSION"
  echo
  echo "== jobs (sacct)"
} > "$S"
if [ -n "$JOBS" ]; then
  sacct -j "$(echo $JOBS | tr ' ' ',')" -X --format=JobID,JobName%22,State,Elapsed,ExitCode > "$RUN/jobs_state.txt" 2>&1
  cat "$RUN/jobs_state.txt" >> "$S"
  for id in $JOBS; do cp "$LOGS"/*-"$id".out "$RUN/logs/" 2>/dev/null || echo "no log found for job $id" >> "$S"; done
  cp "$LOGS"/vllm-server-*.log "$RUN/logs/" 2>/dev/null
fi
pip freeze > "$RUN/pip_freeze_kuma.txt" 2>/dev/null

if [ "$TIER" != "tier2" ]; then
  echo "== Tier 1: model steps (b_tier1) vs git" | tee -a "$S"
  python scripts/kuma/collect_b.py --tier1-rerun "$RUN/tier1" > "$RUN/collect_tier1.log" 2>&1
  echo "collect_b.py (Tier 1) exit code: $?" >> "$S"
fi

if [ "$TIER" != "tier1" ]; then
  echo "== Tier 2: NLI and Llama (collect_b.py)" | tee -a "$S"
  python scripts/kuma/collect_b.py --out "$RUN/tier2/collected" \
      --nli-run "$T2/final_B_rel0.5$VSUF$OUTTAG" --llama-try5 "$T2/llm_tries/llama/test/llama_bf16_try5_final$VSUF$OUTTAG" \
      --v10-run "$T2/v10_segments$OUTTAG" > "$RUN/collect_tier2.log" 2>&1
  echo "collect_b.py (Tier 2) exit code: $?" >> "$S"
  cp "$RUN/tier2/collected/compare_with_git.csv" "$RUN/tier2/compare_with_git.csv" 2>/dev/null

  echo "== Tier 2: Qwen, Mistral, M3, provisions (compare_scores.py)" | tee -a "$S"
  Q="$T2/llm_server$OUTTAG/qwen/test/qwen_awq_try5_final$VSUF"
  M="$T2/llm_server$OUTTAG/mistral/test/mistral_awq_try5_final$VSUF"
  python scripts/kuma/compare_scores.py --out "$RUN/tier2/compare_models.csv" \
      --pair provisions "$T2/rerun$OUTTAG/provisions_v3/provisions.csv" "$T2/provisions_v3/provisions.csv" \
      --pair qwen "$Q/all/scores_qwen.csv" "$PE/qwen/scores_qwen.csv" \
      --pair mistral "$M/all/scores_mistral.csv" "$PE/mistral/scores_mistral.csv" \
      --pair m3 "$RUN/tier2/m3/m3_final/scores_ws.csv" "$PE/m3/scores_ws.csv" \
      --report qwen "$Q/validation_report/validation_summary.csv" "$PE/qwen/validation_report/validation_summary.csv" \
      --report mistral "$M/validation_report/validation_summary.csv" "$PE/mistral/validation_report/validation_summary.csv" \
      > "$RUN/compare_models.log" 2>&1
  echo "compare_scores.py exit code: $?" >> "$S"
  for d in "$Q" "$M" "$RUN/tier2/m3/m3_final"; do   # keep the small outputs of the model runs in the run folder
    [ -d "$d" ] && mkdir -p "$RUN/tier2/runs" && cp -r "$d" "$RUN/tier2/runs/"   # *.npy stay out of git (.gitignore)
  done
fi

echo "== deterministic steps from the committed code (recompute_all.py)" | tee -a "$S"
case "$TIER" in
  tier1) ONLY="--only A8 A9 A10 B6g C1" ;;
  tier2) ONLY="--only VI SP M1 A1 A2 A3 A4 A5 A6 V13 V13v R3 PE LE C2 C4" ;;
  *)     ONLY="" ;;
esac
python scripts/recompute_all.py --work "$RUN/recompute_work" $ONLY > "$RUN/recompute.log" 2>&1
echo "recompute_all.py exit code: $? (1 = some file differs: see below)" >> "$S"
cp "$RUN/recompute_work/compare.csv" "$RUN/recompute_compare.csv" 2>/dev/null
mv "$RUN/recompute_work/logs" "$RUN/recompute_logs" 2>/dev/null
rm -rf "$RUN/recompute_work"            # the work copy (a whole checkout) is not kept

{
  echo
  echo "== results (all other files: same)"
  for f in "$RUN/tier1/compare_with_git.csv" "$RUN/tier2/compare_with_git.csv"; do
    [ -f "$f" ] || continue
    echo "-- $f: $(tail -n +2 "$f" | cut -d, -f3 | sort | uniq -c | tr '\n' ';')"
    grep -v ',same,' "$f" | tail -n +2 | sed 's#^#   #'
  done
  [ -f "$RUN/compare_models.log" ] && { echo "-- Qwen, Mistral, M3, provisions:"; sed 's#^#   #' "$RUN/compare_models.log"; }
  [ -f "$RUN/recompute.log" ] && { echo "-- deterministic steps:"; grep -E "^[A-Z0-9a-z]{2,4} |problem" "$RUN/recompute.log" | sed 's#^#   #'; }
  echo
  echo "Expected differences (not caused by the code):"
  echo " - LLM and NLI reruns: a few rows (other GPU or vLLM version); compare the verdicts of the checks."
  echo " - A4 / A5 (baselines, 'no law-level enforcement' ablation): committed files predate the law level at"
  echo "   aggregation (commit a14e894); team decision pending."
  echo " - A10: needs the r1 labels.npy of the final Tier 1 run (not yet in git)."
  echo " - V13 / V13v skipped, PE 'differs as expected': the expert's sheet is not in git."
  echo " - provisions: rebuilt only if the 24 raw texts were downloaded (B2)."
  echo "What to look at: jobs not COMPLETED (read logs/), FAILED or MISSING rows, DIFF rows of deterministic steps."
} >> "$S"
cat "$S"
