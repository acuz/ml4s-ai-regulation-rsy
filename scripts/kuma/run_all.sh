#!/bin/bash
# Rerun EVERYTHING (or one tier) from this clone with the committed code, then compare every result with git.
# One command on the Kuma login node, after the one-time setup (scripts/kuma/README.md):
#     nohup bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all.sh all   > ~/cs433/logs/run_all.out 2>&1 &
#     nohup bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all.sh tier1 > ~/cs433/logs/run_all.out 2>&1 &
#     nohup bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/run_all.sh tier2 > ~/cs433/logs/run_all.out 2>&1 &
#     add --no-download as second argument when the texts and models are already there.
# What runs (GPU jobs on Kuma; every job writes to a fresh tagged folder, nothing is resumed or overwritten):
#   tier1  b_tier1.sbatch      corpus from the raw texts, embeddings (mpnet, BGE, E5), clusters, B3-B7
#   tier2  a_provisions.sbatch units, embeddings, hybrid retrieval -> provisions.csv (needs the 24 raw texts)
#          b_tune_m2.sbatch    NLI tuning on the dev sample;  b_final.sbatch  NLI (M2)
#          b_llama_final.sbatch Llama (M4);  llm_server.sbatch  Qwen and Mistral (M4), AWQ weights as on Colab
#          b_v10_segments.sbatch V10 segments (NLI, Llama);  m3.sbatch  weak supervision (M3)
#   last   check_all.sbatch    waits for the jobs, compares their outputs with git, reruns every deterministic step of
#                              docs/RESULTS.md from the committed code (scripts/recompute_all.py), writes SUMMARY.txt
# Not rerun: the LLM rounds of Tier 1 Method 3 (Ollama qwen2.5:7b; saved with SHA-256 in results/tier1/m3/llm_outputs/,
# rerun with notebooks/gpu/tier1_pipeline.ipynb MODE="full") and the human review (data/reviewed/, applied by code in A8).
# Run folder: results/rerun_<date>_<time>_<tier>[_v3]/ (SUMMARY.txt, logs/, comparisons). Set RUN=<folder> to choose it.
# Raw law texts: copied first from LAW_TEXTS (default ~/cs433/law_texts, a copy of data/policy, data/national_laws,
# data/eu_ai_act kept outside the clone), then the missing ones are downloaded; all 24 are checked by SHA-256.
# Two official sites serve newer versions than ours since 12 Dec (Korea, Japan): keep our copies in LAW_TEXTS.
# Before submitting anything, the environment is checked (setup_kuma.sh); on a problem nothing is submitted.
set -euo pipefail
TIER="${1:-all}"
case "$TIER" in all|tier1|tier2) ;; *) echo "usage: run_all.sh all|tier1|tier2 [--no-download]"; exit 1 ;; esac
source "${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}/scripts/kuma/env.sh"   # cd to the repository
STAMP="$(date +%Y%m%d_%H%M)"
RUN="${RUN:-results/rerun_${STAMP}_${TIER}$VSUF}"
OUTTAG="_run$STAMP"                  # suffix of every job output folder of this run (data/processed/tier2/*_run<stamp>)
[ -e "$RUN" ] && { echo "$RUN exists: set RUN=<new folder>"; exit 1; }
mkdir -p "$RUN"
exec > >(tee -a "$RUN/run_all.log") 2>&1
echo "run folder: $RUN | tier: $TIER | commit $(git rev-parse HEAD) | scoring version $TIER2_VERSION | $(date '+%Y-%m-%d %H:%M')"
python -c "import snorkel" 2>/dev/null || echo "WARNING: snorkel is not installed: the M3 job will stop (run: pip install snorkel \"transformers==4.51.3\")"
python -c "import tier2.scoring_version" || { echo "src/ is not importable: source scripts/kuma/env.sh (PYTHONPATH) or pip install --no-deps -e ."; exit 1; }
git diff --quiet HEAD -- src scripts docs || echo "WARNING: uncommitted changes in src/ scripts/ docs/: the jobs run them, the deterministic check runs the commit"

echo "=== environment check (nothing is submitted if it fails)"
python scripts/kuma/check_env.py || { echo "!! environment not ready: fix it (scripts/kuma/README.md, section 1) and run again"; exit 1; }

LAW_TEXTS="${LAW_TEXTS:-$HOME/cs433/law_texts}"
if [ -d "$LAW_TEXTS" ]; then         # our versions of the texts, kept outside the clone: never overwrite a file there
  echo "=== raw law texts from $LAW_TEXTS"
  for d in policy national_laws eu_ai_act; do
    [ -d "$LAW_TEXTS/$d" ] && mkdir -p "data/$d" && cp -rn "$LAW_TEXTS/$d/." "data/$d/"
  done
fi
TEXTS_OK=1                           # all 24 raw texts present with the SHA-256 of data/raw/SOURCES.csv
if [ "${2:-}" != "--no-download" ]; then
  echo "=== B2: raw law texts, checked by SHA-256"
  python scripts/download_laws.py --dest data || TEXTS_OK=0
  echo "=== models into the cache (already downloaded files are kept)"
  python scripts/kuma/download_models.py --tier1 --provisions --awq
else
  python scripts/download_laws.py --check --dest data || TEXTS_OK=0
fi
if [ "$TEXTS_OK" = 0 ]; then         # a site may serve a newer version (12 Dec: Korea, Japan): never rebuild from it
  echo "!! not all 24 texts match SOURCES.csv: Tier 1 uses the saved corpus (CORPUS_SOURCE=saved), the provisions are"
  echo "   not rebuilt. To rebuild them: copy our versions over the files listed above (shared folder), then rerun."
fi

sub() { sbatch --parsable "$@"; }
JOBS=""
add() { JOBS="${JOBS:+$JOBS:}$1"; }
echo "=== submitting (logs in $LOGS)"
if [ "$TIER" != "tier2" ]; then
  CS=auto; [ "$TEXTS_OK" = 1 ] || CS=saved
  J=$(sub --export=ALL,RES="$RUN/tier1",CORPUS_SOURCE=$CS scripts/kuma/b_tier1.sbatch); add "$J"; echo "b_tier1          $J  Tier 1 B3-B7 -> $RUN/tier1 (corpus: $CS)"
fi
if [ "$TIER" != "tier1" ]; then
  if [ "$TEXTS_OK" = 1 ]; then
    J=$(sub --export=ALL,T2_OUT="$T2/rerun$OUTTAG" scripts/kuma/a_provisions.sbatch); add "$J"; echo "a_provisions     $J  provisions -> data/processed/tier2/rerun$OUTTAG"
  else
    echo "a_provisions     skipped: the raw texts do not all match SOURCES.csv"
  fi
  J=$(sub --export=ALL,OUT="$T2/rerun$OUTTAG/tuning_m2" scripts/kuma/b_tune_m2.sbatch); add "$J"; echo "b_tune_m2        $J  NLI tuning"
  J=$(sub --export=ALL,OUTTAG="$OUTTAG" scripts/kuma/b_final.sbatch); add "$J"; echo "b_final          $J  NLI"
  J=$(sub --export=ALL,OUTTAG="$OUTTAG" scripts/kuma/b_llama_final.sbatch); add "$J"; echo "b_llama_final    $J  Llama"
  J=$(sub --export=ALL,OUTTAG="$OUTTAG" scripts/kuma/b_v10_segments.sbatch); add "$J"; echo "b_v10_segments   $J  V10 segments"
  J=$(sub --export=ALL,OUTTAG="$OUTTAG",METHOD=qwen scripts/kuma/llm_server.sbatch); add "$J"; echo "llm_server qwen  $J  Qwen (AWQ)"
  J=$(sub --export=ALL,OUTTAG="$OUTTAG",METHOD=mistral scripts/kuma/llm_server.sbatch); add "$J"; echo "llm_server mistr $J  Mistral (AWQ)"
  J=$(sub --export=ALL,RUN="$RUN" scripts/kuma/m3.sbatch); add "$J"; echo "m3               $J  M3 weak supervision"
fi
echo "$JOBS" > "$RUN/jobs.txt"
J=$(sub --dependency=afterany:$JOBS --export=ALL,RUN="$RUN",JOBS="$JOBS",TIER="$TIER",OUTTAG="$OUTTAG" scripts/kuma/check_all.sbatch)
echo "check_all        $J  waits for the jobs, compares with git, writes $RUN/SUMMARY.txt"
echo "done submitting. Follow: squeue -u \$USER ; result: cat ~/cs433/ml4s-ai-regulation-rsy/$RUN/SUMMARY.txt"
