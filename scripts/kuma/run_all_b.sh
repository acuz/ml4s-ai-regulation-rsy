#!/bin/bash
# Rerun ALL of person B's results on Kuma from a fresh clone: Tier 1 B2-B7 and Tier 2 NLI + Llama try5, then compare
# with git. Everything is stored in ONE run folder, to read the next morning or to share:
#     results/rerun_<date>_<time>/  SUMMARY.txt, jobs_state.txt, logs/, tier1/, tier2/, collect.log, run_all_b.log
# On the Kuma login node (it has internet), after the one-time setup (scripts/kuma/README.md):
#     nohup bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all_b.sh > ~/cs433/logs/run_all_b.out 2>&1 &
#     bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all_b.sh --no-download    # texts and models already there
# nohup: the downloads (B2 texts, models) go on after you log out. The jobs are then submitted, and a last job
# (b_collect.sbatch) waits for them and writes the comparisons and SUMMARY.txt into the run folder.
# Nothing in results/tier1 or results/tier2 is overwritten. Set RUN=<folder> to choose the run folder.
set -euo pipefail
source "${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}/scripts/kuma/env.sh"   # cd to the repository
RUN="${RUN:-results/rerun_$(date +%Y%m%d_%H%M)$VSUF}"
[ -e "$RUN" ] && { echo "$RUN exists: set RUN=<new folder>"; exit 1; }
mkdir -p "$RUN"
exec > >(tee -a "$RUN/run_all_b.log") 2>&1          # everything this script prints is also kept in the run folder
echo "run folder: $RUN | commit $(git rev-parse HEAD) | scoring version $TIER2_VERSION | $(date '+%Y-%m-%d %H:%M')"
for d in "final_B_rel0.5$VSUF" "llm_tries/llama/test/llama_bf16_try5_final$VSUF" \
         "v10_segments/scores_nli_v10_segments$VSUF.csv" "v10_segments/scores_llama_v10_segments$VSUF.csv" tuning_m2; do
  [ -e "$T2/$d" ] && echo "note: data/processed/tier2/$d exists: the jobs resume from it (remove it for a full rerun)"
done
if [ "${1:-}" != "--no-download" ]; then
  echo "=== B2: raw law texts, checked by SHA-256 (sites that block scripts: see the message and data/raw/SOURCES.csv)"
  python scripts/download_laws.py --dest data || echo "!! some texts are missing: Tier 1 then uses the saved corpus in git"
  echo "=== models (NLI, Llama 3.1 8B, Tier 1 embeddings) into the cache; already downloaded files are kept"
  python scripts/kuma/download_models.py --tier1
fi
sub() { sbatch --parsable "$@"; }
echo "=== submitting (logs in $LOGS)"
J1=$(sub --export=ALL,RES="$RUN/tier1" scripts/kuma/b_tier1.sbatch);  echo "b_tier1         job $J1  Tier 1 B3-B7 -> $RUN/tier1"
J2=$(sub scripts/kuma/b_tune_m2.sbatch);      echo "b_tune_m2       job $J2  NLI tuning"
J3=$(sub scripts/kuma/b_final.sbatch);        echo "b_final         job $J3  NLI"
J4=$(sub scripts/kuma/b_llama_final.sbatch);  echo "b_llama_final   job $J4  Llama try5"
J5=$(sub scripts/kuma/b_v10_segments.sbatch); echo "b_v10_segments  job $J5  V10"
JOBS="$J1:$J2:$J3:$J4:$J5"
echo "$JOBS" > "$RUN/jobs.txt"
J6=$(sub --dependency=afterany:$JOBS --export=ALL,RUN="$RUN",JOBS="$JOBS" scripts/kuma/b_collect.sbatch)
echo "b_collect       job $J6  waits for the 5 jobs, then writes $RUN/SUMMARY.txt"
echo "done submitting. Next morning: cat ~/cs433/ml4s-ai-regulation-rsy/$RUN/SUMMARY.txt"
