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
# Check again after fixing a job (the first check is kept): CHECK_DIR=<new folder> and CHECK_STEPS=<list>, e.g.
#     sbatch --export=ALL,RUN=<run>,TIER=all,OUTTAG=<tag>,CHECK_DIR=<run>/check2,CHECK_STEPS=models,recompute \
#         ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/check_all.sbatch
# CHECK_STEPS (default all): tier1 (b_tier1 vs git), tier2 (NLI, Llama), models (Qwen, Mistral, M3, provisions),
# recompute (deterministic steps).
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
CHECK_DIR="${CHECK_DIR:-$RUN}"          # where this check writes (the run's outputs are read from $RUN)
STEPS=",${CHECK_STEPS:-tier1,tier2,models,recompute},"
has() { [[ "$STEPS" == *",$1,"* ]]; }
OUTTAG="${OUTTAG:-}"
JOBS="$(echo "${JOBS:-}" | tr ':' ' ')"
PE="results/tier2/provision_enforcement"
mkdir -p "$CHECK_DIR/logs" "$CHECK_DIR/tier2"
S="$CHECK_DIR/SUMMARY.txt"
{
  echo "Full rerun ($TIER), checked $(date '+%Y-%m-%d %H:%M') | commit $(git rev-parse HEAD) | scoring version $TIER2_VERSION | steps ${STEPS:1:-1}"
  echo
  echo "== jobs (sacct)"
} > "$S"
if [ -n "$JOBS" ]; then
  sacct -j "$(echo $JOBS | tr ' ' ',')" -X --format=JobID,JobName%22,State,Elapsed,ExitCode > "$CHECK_DIR/jobs_state.txt" 2>&1
  cat "$CHECK_DIR/jobs_state.txt" >> "$S"
  for id in $JOBS; do cp "$LOGS"/*-"$id".out "$CHECK_DIR/logs/" 2>/dev/null || echo "no log found for job $id" >> "$S"; done
  for id in $JOBS; do cp "$LOGS"/vllm-server-*-"$id".log "$CHECK_DIR/logs/" 2>/dev/null; done
fi
pip freeze > "$CHECK_DIR/pip_freeze_kuma.txt" 2>/dev/null

if [ "$TIER" != "tier2" ] && has tier1; then
  echo "== Tier 1: model steps (b_tier1) vs git" | tee -a "$S"
  python scripts/kuma/collect_b.py --tier1-rerun "$RUN/tier1" > "$CHECK_DIR/collect_tier1.log" 2>&1
  echo "collect_b.py (Tier 1) exit code: $?" >> "$S"
fi

if [ "$TIER" != "tier1" ] && has tier2; then
  echo "== Tier 2: NLI and Llama (collect_b.py)" | tee -a "$S"
  python scripts/kuma/collect_b.py --out "$CHECK_DIR/tier2/collected" \
      --nli-run "$T2/final_B_rel0.5$VSUF$OUTTAG" --llama-try5 "$T2/llm_tries/llama/test/llama_bf16_try5_final$VSUF$OUTTAG" \
      --v10-run "$T2/v10_segments$OUTTAG" > "$CHECK_DIR/collect_tier2.log" 2>&1
  echo "collect_b.py (Tier 2) exit code: $?" >> "$S"
  cp "$CHECK_DIR/tier2/collected/compare_with_git.csv" "$CHECK_DIR/tier2/compare_with_git.csv" 2>/dev/null
fi

if [ "$TIER" != "tier1" ] && has models; then
  echo "== Tier 2: Qwen, Mistral, M3, provisions (compare_scores.py)" | tee -a "$S"
  Q="$T2/llm_server$OUTTAG/qwen/test/qwen_awq_try5_final$VSUF"
  M="$T2/llm_server$OUTTAG/mistral/test/mistral_awq_try5_final$VSUF"
  python scripts/kuma/compare_scores.py --out "$CHECK_DIR/tier2/compare_models.csv" \
      --pair provisions "$T2/rerun$OUTTAG/provisions_v3/provisions.csv" "$T2/provisions_v3/provisions.csv" \
      --pair qwen "$Q/all/scores_qwen.csv" "$PE/qwen/scores_qwen.csv" \
      --pair mistral "$M/all/scores_mistral.csv" "$PE/mistral/scores_mistral.csv" \
      --pair m3 "$RUN/tier2/m3/m3_final/scores_ws.csv" "$PE/m3/scores_ws.csv" \
      --report qwen "$Q/validation_report/validation_summary.csv" "$PE/qwen/validation_report/validation_summary.csv" \
      --report mistral "$M/validation_report/validation_summary.csv" "$PE/mistral/validation_report/validation_summary.csv" \
      > "$CHECK_DIR/compare_models.log" 2>&1
  echo "compare_scores.py exit code: $?" >> "$S"
  for d in "$Q" "$M" "$RUN/tier2/m3/m3_final"; do   # keep the small outputs of the model runs in the run folder
    [ -d "$d" ] && mkdir -p "$CHECK_DIR/tier2/runs" && cp -r "$d" "$CHECK_DIR/tier2/runs/"   # *.npy stay out of git (.gitignore)
  done
fi

if has recompute; then
echo "== deterministic steps from the committed code (recompute_all.py)" | tee -a "$S"
case "$TIER" in
  tier1) ONLY="--only A8 A9 A10 B6g C1" ;;
  tier2) ONLY="--only VI SP M1 A1 A2 A3 A4 A5 A6 V13 V13v R3 PE LE C2 C4" ;;
  *)     ONLY="" ;;
esac
W="$PWD/$CHECK_DIR/recompute_work"     # absolute (recompute_all.py also makes it absolute)
python scripts/recompute_all.py --work "$W" $ONLY > "$CHECK_DIR/recompute.log" 2>&1
echo "recompute_all.py exit code: $? (1 = some file differs: see below)" >> "$S"
cp "$W/compare.csv" "$CHECK_DIR/recompute_compare.csv" 2>/dev/null
mv "$W/logs" "$CHECK_DIR/recompute_logs" 2>/dev/null
rm -rf "$W"                             # the work copy (a whole checkout) is not kept
fi

{
  echo
  echo "== results (all other files: same)"
  for f in "$RUN/tier1/compare_with_git.csv" "$CHECK_DIR/tier2/compare_with_git.csv"; do
    [ -f "$f" ] || continue
    echo "-- $f: $(tail -n +2 "$f" | cut -d, -f3 | sort | uniq -c | tr '\n' ';')"
    grep -v ',same,' "$f" | tail -n +2 | sed 's#^#   #'
  done
  [ -f "$CHECK_DIR/compare_models.log" ] && { echo "-- Qwen, Mistral, M3, provisions:"; sed 's#^#   #' "$CHECK_DIR/compare_models.log"; }
  [ -f "$CHECK_DIR/recompute.log" ] && { echo "-- deterministic steps:"; grep -E "^[A-Z0-9a-z]{2,4} |problem|known difference:" "$CHECK_DIR/recompute.log" | sed 's#^#   #'; }
  echo
  echo "How to read this:"
  echo " - Deterministic steps must be identical: '0 unexpected problem(s)'. Known differences are listed with their"
  echo "   reason (A4, A5: committed files predate the law level at aggregation; A10: labels.npy not in git)."
  echo "   V13 / V13v are skipped and PE 'differs as expected' in its V13 columns: the expert's sheet is not in git."
  echo " - Model steps (embeddings, NLI, LLMs, M3) run on a GPU: identical, 'same except float noise', or a few rows"
  echo "   apart with the check verdicts compared (another GPU or library version gives slightly different numbers)."
  echo " - Tier 1: the stability and inertia tables (clustering_summary*, k/elbow_silhouette) come from GPU embeddings"
  echo "   and differ in a few rows by float noise (as in every rerun since 12 Dec); the rebuilt corpus must be identical."
  echo " - Look at: jobs not COMPLETED (logs/), 'NOT COLLECTED' or 'NOT FOUND' rows, unexpected problems."
} >> "$S"
cat "$S"
