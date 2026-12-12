#!/bin/bash
# Last job of run_all_b.sh: waits for the other jobs (afterany: it also runs if one failed), then stores in the run
# folder everything needed to check the rerun without being there:
#   $RUN/SUMMARY.txt                 state of every job, files that differ from git, what to look at
#   $RUN/jobs_state.txt              sacct: job, name, state, elapsed time, exit code
#   $RUN/logs/                       the log of every job (copied from ~/cs433/logs)
#   $RUN/tier1/compare_with_git.csv  Tier 1 rerun (b_tier1) vs git, one row per file
#   $RUN/tier2/compare_with_git.csv  Tier 2 rebuilt from the job outputs (collect_b.py) vs git, one row per file
#   $RUN/tier2/tuning_m2/            the NLI tuning tables (b_tune_m2)
#   $RUN/collect.log                 full output of collect_b.py
#   $RUN/pip_freeze_kuma.txt         package versions of the environment
# Submitted by run_all_b.sh with RUN and JOBS (job ids); by hand:
#     sbatch --dependency=afterany:<id1:id2:...> --export=ALL,RUN=<folder>,JOBS=<id1:id2:...> ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/b_collect.sbatch
#SBATCH --job-name=cs433-b-collect
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -uo pipefail                        # no -e: collect as much as possible even if one step fails
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
: "${RUN:?RUN (run folder) is not set}"
JOBS="$(echo "${JOBS:-}" | tr ':' ' ')"     # ids separated by ":" (sbatch --export) -> spaces
mkdir -p "$RUN/logs"
S="$RUN/SUMMARY.txt"
{
  echo "Rerun of part B, collected $(date '+%Y-%m-%d %H:%M') | commit $(git rev-parse HEAD) | scoring version $TIER2_VERSION"
  echo
  echo "== jobs (sacct)"
} > "$S"
if [ -n "$JOBS" ]; then
  sacct -j "$(echo $JOBS | tr ' ' ',')" -X --format=JobID,JobName%22,State,Elapsed,ExitCode > "$RUN/jobs_state.txt" 2>&1
  cat "$RUN/jobs_state.txt" >> "$S"
  for id in $JOBS; do cp "$LOGS"/*-"$id".out "$RUN/logs/" 2>/dev/null || echo "no log found for job $id" >> "$S"; done
  grep -l -i -E "error|traceback|killed|oom|cancelled" "$RUN"/logs/*.out 2>/dev/null | sed 's#^#   log with an error message: #' >> "$S"
fi
cp "$LOGS/pip_freeze_kuma.txt" "$RUN/" 2>/dev/null
[ -d "$T2/tuning_m2" ] && mkdir -p "$RUN/tier2" && cp -r "$T2/tuning_m2" "$RUN/tier2/"

echo "== collect and compare with git" | tee -a "$S"
python scripts/kuma/collect_b.py --out "$RUN/tier2" --tier1-rerun "$RUN/tier1" > "$RUN/collect.log" 2>&1
echo "collect_b.py exit code: $?" >> "$S"
{
  echo
  echo "== files that differ from git (all other files: same)"
  for f in "$RUN"/tier1/compare_with_git.csv "$RUN"/tier2/compare_with_git.csv; do
    [ -f "$f" ] || { echo "   missing $f"; continue; }
    echo "-- $f: $(tail -n +2 "$f" | cut -d, -f3 | sort | uniq -c | tr '\n' ';')"
    grep -v ',same,' "$f" | tail -n +2 | sed 's#^#   #'
  done
  echo
  tail -1 "$RUN/collect.log"
  echo
  echo "What to look at: jobs not COMPLETED, 'NOT COLLECTED' rows (a job failed: read its log in logs/),"
  echo "and DIFF rows (rows_differing / rows). Deterministic steps should all be 'same'."
} >> "$S"
cat "$S"
