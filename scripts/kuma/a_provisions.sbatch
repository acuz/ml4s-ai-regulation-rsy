#!/bin/bash
# Rebuild provisions.csv with Sara's (person A) own scripts, on Kuma, while waiting for her file.
# Same steps as her branch tier2-person-a (codebook changelog 2026-12-02, "provisions_v3"):
#   units -> embeddings (mpnet, bge-m3) -> hybrid retrieval BM25 + mpnet (RRF, sub-queries), top 5.
# Her code lives in its own folder ~/cs433/ml4s-A (never mixed with B's repo); outputs in
# ~/cs433/ml4s-A/data/processed/tier2/. Her scripts refuse to overwrite: a step already done is skipped.
# The FINAL runs must use Sara's file (everyone scores the same rows): compare with hers when it arrives.
#      sbatch ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/a_provisions.sbatch
#SBATCH --job-name=cs433-a-provisions
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
source "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"   # venv, HF cache on /scratch
export HF_HUB_OFFLINE=1
A="$HOME/cs433/ml4s-A"
cd "$A"
[ -f docs/tier2/codebook.yaml ] || { echo "missing $A (Sara's branch)"; exit 1; }
T="$A/data/processed/tier2"
mkdir -p "$T"

echo "=== 1/4 units"
[ -f "$T/units/units.csv" ] || python scripts/tier2/build_units.py --out "$T/units/units.csv"
echo "=== 2/4 embeddings mpnet"
[ -f "$T/emb/emb_mpnet.npy" ] || python scripts/tier2/embed.py --units "$T/units/units.csv" --model mpnet --out "$T/emb/" --device cuda
echo "=== 3/4 embeddings bge-m3 (needed by retrieve.py, reported in V4)"
[ -f "$T/emb/emb_bge-m3.npy" ] || python scripts/tier2/embed.py --units "$T/units/units.csv" --model bge-m3 --out "$T/emb/" --device cuda
echo "=== 4/4 retrieval v3 (BM25 + mpnet, sub-queries, no reranker)"
[ -f "$T/provisions_v3/provisions.csv" ] || python scripts/tier2/retrieve.py --units "$T/units/units.csv" --emb "$T/emb/" --sub-queries --dense-model mpnet --out "$T/provisions_v3/"
python - <<PY
import pandas as pd
p = pd.read_csv("$T/provisions_v3/provisions.csv", keep_default_na=False)
print(len(p), "rows |", p.provision_id.nunique(), "provisions |", p.instrument_id.nunique(), "instruments")
print(p.language.replace("", "en").value_counts().to_string())
PY
echo "done -> $T/provisions_v3/provisions.csv"
