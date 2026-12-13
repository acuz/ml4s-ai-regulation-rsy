#!/bin/bash
# After laws k=23 read finishes: consensus+validate laws, then abstracts, then all(+gc).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=".venv/bin/python"
LOG="data/processed/m3/k23_queue.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date) queue start ==="

wait_laws() {
  while pgrep -f "method3.py read --corpus laws.*--k 23" >/dev/null 2>&1; do
    echo "$(date +%H:%M:%S) waiting for laws read…"
    sleep 60
  done
  # also wait if somehow still writing seed caches without finishing r0
  local n=0
  while [[ $n -lt 3 ]]; do
    n=$(find data/processed/m3/laws/rounds/mpnet_kmeans_k23/r0 -name dimensions.json 2>/dev/null | wc -l | tr -d ' ')
    [[ "$n" -ge 3 ]] && break
    echo "$(date +%H:%M:%S) laws r0 seeds done: $n/3 — waiting…"
    sleep 30
  done
}

wait_laws
echo "=== laws read done → consensus + validate ==="
caffeinate -i $PY src/method3.py consensus --corpus laws --models mpnet --methods kmeans --k 23 --seeds 0 1 2 --llm qwen2.5:7b
caffeinate -i $PY src/method3.py validate --corpus laws --round r0
caffeinate -i $PY src/method3.py validate --corpus laws --round rc

echo "=== abstracts mpnet k=23 ==="
caffeinate -i $PY src/method3.py read --corpus abstracts --models mpnet --methods kmeans --k 23 --seeds 0 1 2 --llm qwen2.5:7b
caffeinate -i $PY src/method3.py consensus --corpus abstracts --models mpnet --methods kmeans --k 23 --seeds 0 1 2 --llm qwen2.5:7b
caffeinate -i $PY src/method3.py validate --corpus abstracts --round r0
caffeinate -i $PY src/method3.py validate --corpus abstracts --round rc

echo "=== all mpnet+gc k=23 ==="
caffeinate -i $PY src/method3.py read --corpus all --models mpnet+gc --methods kmeans --k 23 --seeds 0 1 2 --llm qwen2.5:7b
caffeinate -i $PY src/method3.py consensus --corpus all --models mpnet+gc --methods kmeans --k 23 --seeds 0 1 2 --llm qwen2.5:7b
caffeinate -i $PY src/method3.py validate --corpus all --round r0
caffeinate -i $PY src/method3.py validate --corpus all --round rc

echo "=== $(date) queue finished ==="
$PY - <<'PY'
import json
from pathlib import Path
import pandas as pd
rows=[]
for corp, run in [("laws","mpnet_kmeans_k23"),("abstracts","mpnet_kmeans_k23"),("all","mpnet+gc_kmeans_k23")]:
  for rnd in ["r0","rc"]:
    p=Path(f"data/processed/m3/{corp}/rounds/{run}/{rnd}")
    if not p.exists(): continue
    for seed in sorted(p.glob("seed*")):
      dims=json.loads((seed/"dimensions.json").read_text())
      rows.append({"corpus":corp,"round":rnd,"seed":seed.name,"n_dims":len(dims)})
    m=Path(f"data/processed/m3/{corp}/validation_{rnd}_matches.csv")
    if m.exists():
      df=pd.read_csv(m)
      df=df[(df.run.str.contains(run.split("_k")[0].split("+")[0])) & (df.run.str.contains("k23")) & (df.level.astype(str)=="23")]
      # fallback: any k23
      df=pd.read_csv(m)
      df=df[(df.run.str.contains("k23")) & (df.level.astype(str)=="23")]
      for run_id,g in df.groupby("run"):
        rows.append({"corpus":corp,"round":rnd,"seed":run_id,"n_dims":None,"found23":int((g.cosine>=0.5).sum())})
print(pd.DataFrame(rows).to_string(index=False))
PY
