#!/bin/bash
# Resume abstracts k=23 --wide (all seeds), then all mpnet+gc.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
PY=".venv/bin/python -u"
LOG="data/processed/m3/k23_wide_queue.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date) resume abstracts+all wide ==="

wait_method3() {
  while pgrep -f "method3.py" >/dev/null 2>&1; do
    echo "$(date +%H:%M:%S) waiting for other method3…"
    sleep 60
  done
}

wait_method3

echo "=== abstracts mpnet k=23 --wide seeds 0 1 2 ==="
caffeinate -dims $PY src/method3.py read --corpus abstracts --models mpnet --methods kmeans --k 23 --seeds 0 1 2 --llm qwen2.5:7b --wide
caffeinate -dims $PY src/method3.py validate --corpus abstracts --round r0w || true

echo "=== all mpnet+gc k=23 --wide ==="
caffeinate -dims $PY src/method3.py read --corpus all --models mpnet+gc --methods kmeans --k 23 --seeds 0 1 2 --llm qwen2.5:7b --wide
caffeinate -dims $PY src/method3.py validate --corpus all --round r0w || true

echo "=== $(date) done ==="
$PY - <<'PY'
import json
from pathlib import Path
for corp, run in [("laws","mpnet_kmeans_k23"),("abstracts","mpnet_kmeans_k23"),("all","mpnet+gc_kmeans_k23")]:
  p=Path(f"data/processed/m3/{corp}/rounds/{run}/r0w")
  if not p.exists():
    print(corp, "no r0w"); continue
  for s in sorted(p.glob("seed*/dimensions.json")):
    print(corp, s.parent.name, len(json.loads(s.read_text())), "dims")
PY
