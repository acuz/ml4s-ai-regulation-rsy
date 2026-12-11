#!/bin/bash
# Rebuild provisions.csv (Tier 2 step 2A, person A's scripts) on a GPU. From the repository root:
#     sbatch scripts/kuma/a_provisions.sbatch
# Steps (codebook changelog 2026-12-02, "provisions_v3"):
#   units -> embeddings (mpnet, bge-m3) -> hybrid retrieval BM25 + mpnet (RRF, sub-queries), top 5.
# Needs the raw law texts (python scripts/download_laws.py --dest data) and the models
# (python scripts/kuma/download_models.py --provisions). Outputs in data/processed/tier2/ ; a step whose output
# exists is skipped. units/ and provisions_v3/ are in git: to rebuild and compare, set T2_OUT to a new folder.
#SBATCH --job-name=ml4s-a-provisions
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$REPO/scripts/kuma/env.sh" ] || { echo "run from the repository root: sbatch scripts/kuma/a_provisions.sbatch"; exit 1; }
source "$REPO/scripts/kuma/env.sh"      # venv, model caches, cd to the repository root
export HF_HUB_OFFLINE=1
T="${T2_OUT:-$T2}"
mkdir -p "$T"
echo "commit: $(git rev-parse HEAD) | output: $T"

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
