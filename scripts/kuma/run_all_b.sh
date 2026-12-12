#!/bin/bash
# Rerun ALL of person B's results on a SLURM cluster from a fresh clone: Tier 1 B2-B7 and Tier 2 NLI + Llama.
# On the Kuma login node (it has internet), after the one-time setup (scripts/kuma/README.md):
#     bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all_b.sh                  # B2 download, models, then submits the jobs
#     bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all_b.sh --no-download    # texts and models already there
# When every job is done (squeue -u $USER is empty), still on the login node, in ~/cs433/ml4s-ai-regulation-rsy:
#     python scripts/kuma/collect_b.py --tier1-rerun results/tier1_rerun   # Tier 1 vs git
#     python scripts/kuma/collect_b.py                                     # Tier 2 (NLI, Llama try5) vs git
# Nothing in results/ is overwritten: Tier 1 goes to results/tier1_rerun/ (RES1), Tier 2 to data/processed/tier2/
# and then results/tier2_rerun/.
set -euo pipefail
source "${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}/scripts/kuma/env.sh"   # cd to the repository
RES1="${RES1:-results/tier1_rerun}"
[ -e "$RES1" ] && { echo "$RES1 exists: set RES1=<new folder>"; exit 1; }
for d in final_B_rel0.5 llm_tries/llama/test/llama_bf16_try5_final \
         v10_segments/scores_nli_v10_segments.csv v10_segments/scores_llama_v10_segments.csv tuning_m2; do
  [ -e "$T2/$d" ] && echo "note: data/processed/tier2/$d exists: the jobs resume from it (remove it for a full rerun)"
done
if [ "${1:-}" != "--no-download" ]; then
  echo "=== B2: raw law texts, checked by SHA-256 (sites that block scripts: see the message and data/raw/SOURCES.csv)"
  python scripts/download_laws.py --dest data || echo "!! some texts are missing: Tier 1 then uses the saved corpus in git"
  echo "=== models (NLI, Llama 3.1 8B, Tier 1 embeddings) into the cache; already downloaded files are kept"
  python scripts/kuma/download_models.py --tier1
fi
mkdir -p "$LOGS"
sub() { sbatch --parsable "$@"; }   # submitted from $PROJ
echo "=== submitting (independent jobs; logs in $LOGS)"
echo "b_tier1         job $(sub --export=ALL,RES="$RES1" scripts/kuma/b_tier1.sbatch)  Tier 1 B3-B7 -> $RES1"
echo "b_tune_m2       job $(sub scripts/kuma/b_tune_m2.sbatch)  NLI tuning -> data/processed/tier2/tuning_m2/"
echo "b_final         job $(sub scripts/kuma/b_final.sbatch)  NLI -> data/processed/tier2/final_B_rel0.5/"
echo "b_llama_final   job $(sub scripts/kuma/b_llama_final.sbatch)  Llama try5 -> data/processed/tier2/llm_tries/llama/test/"
echo "b_v10_segments  job $(sub scripts/kuma/b_v10_segments.sbatch)  V10 -> data/processed/tier2/v10_segments/"
echo "then: python scripts/kuma/collect_b.py --tier1-rerun $RES1 ; python scripts/kuma/collect_b.py"
