"""Score the saved baseline and CRR dimensions against the grid with the A9 matching rule (task B6 on the scale of A9).

B6 on the scale of A9: the baselines and CRR scored against the grid with the matching rule of
scripts/tier1/validate_grid.py (many-to-many, cosine >= 0.5, all-mpnet-base-v2), the rule of the report and of A9.

Reads the dimension descriptions saved by scripts/tier1/baselines.py (<baselines>/descriptions.json), so nothing is
clustered or asked to the LLM again. Deterministic (embeddings only). Check: the CRR rows (M3_*) must equal A9
(results/tier1/m3/validation_summary.csv, no headings, mpnet).

    PYTHONPATH=src python scripts/tier1/baselines_grid.py --baselines results/tier1/baselines_m3 \\
        --out results/tier1/baselines_grid

Output: <out>/per_seed.csv, <out>/summary.csv (level 11: groups found = recall x 11), <out>/command.json.

Inputs:  <baselines>/descriptions.json (written by scripts/tier1/baselines.py)
Outputs: <out>/per_seed.csv, <out>/summary.csv, <out>/command.json
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from common import write_run_info
import validate_grid as vg


def score(texts: list[str], grid_emb: dict, encode) -> list[dict]:
    """Same computation as validate_grid.seed_rows, on a list of descriptions."""
    rows = []
    for level, items in vg.LEVELS.items():
        if not texts:
            rows.append({"level": level, "dims": 0, "recall": 0.0, "precision": float("nan")})
            continue
        sim = grid_emb[level] @ encode(texts).T  # grid items x dimensions
        rows.append({"level": level, "dims": len(texts), "recall": float((sim.max(1) >= vg.MATCH).mean()),
                     "precision": float((sim.max(0) >= vg.MATCH).mean())})
    return rows


def main():
    """Score every saved description list, write the tables (refuses a non-empty --out) and print level 11."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baselines", type=Path, default=Path("results/tier1/baselines_m3"))
    ap.add_argument("--out", type=Path, default=Path("results/tier1/baselines_grid"))
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} exists and is not empty: not overwritten")
    desc = json.loads((a.baselines / "descriptions.json").read_text())
    encode = vg.encoder()
    grid_emb = {lvl: encode(items) for lvl, items in vg.LEVELS.items()}
    rows = [{"approach": ap_, "seed": int(s), **r}
            for ap_, seeds in desc.items() for s, texts in seeds.items() for r in score(list(texts), grid_emb, encode)]
    ps = pd.DataFrame(rows)
    s = (ps.groupby(["approach", "level"], sort=False)
         .agg(seeds=("seed", "count"), dims=("dims", "mean"), recall=("recall", "mean"), recall_min=("recall", "min"),
              recall_max=("recall", "max"), precision=("precision", "mean")).reset_index())
    s["found"] = s.recall * s.level.map({k: len(v) for k, v in vg.LEVELS.items()})
    a.out.mkdir(parents=True, exist_ok=True)
    ps.round(4).to_csv(a.out / "per_seed.csv", index=False)
    s.round(4).to_csv(a.out / "summary.csv", index=False)
    write_run_info(a.out, sys.argv, {"rule": "many-to-many, cosine >= %s (validate_grid.py)" % vg.MATCH})
    print(s[s.level == "11"].round(2).to_string(index=False))
    print("\nA9 (deck, no headings, level 11): recall r0 0.39, rc 0.36, r1 0.48; precision 0.97, 0.82, 0.91")


if __name__ == "__main__":
    main()
