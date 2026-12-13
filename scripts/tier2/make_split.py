"""Split provisions and validation inputs into a TUNE part and a held-out TEST part.

Methods may be changed after looking at TUNE; TEST is run once, with the frozen method, and reported.
Codebook changelog 2026-12-04.

The split is by provision: a provision, its counterfactual edits, its V5 rows and its irrelevant controls all
fall on the same side. Stratified by instrument (share `--tune` of each instrument's provisions), so V8 can still
be computed on both sides. Seed 0. The 8 calibration examples (V3) are copied to both sides.

    python scripts/tier2/make_split.py --provisions data/processed/tier2/provisions_v3/provisions.csv \
        --inputs data/processed/tier2/validation_inputs --tune 0.3 --out data/processed/tier2/split_v1

Inputs:  --provisions, <inputs>/{calibration,controls_irrelevant,counterfactuals,counterfactuals_log,v5_sample}.csv
Outputs: <out>/{tune,test}/provisions.csv, <out>/{tune,test}/validation_inputs/*.csv, <out>/split.csv,
         <out>/split_summary.csv
Seed:    --seed (default 0)
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    """Draw the TUNE provisions per instrument and write every file split into tune/ and test/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisions", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--tune", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: not overwritten (choose a new folder)")

    read = lambda p: pd.read_csv(p, keep_default_na=False)  # noqa: E731
    prov = read(a.provisions)
    rng = np.random.default_rng(a.seed)
    tune_ids = set()
    for inst, g in prov.groupby("instrument_id", sort=True):
        ids = np.array(sorted(g.provision_id.unique()))
        n = int(round(a.tune * len(ids)))
        tune_ids |= set(rng.permutation(ids)[:n])

    base = lambda s: s.str.split("__").str[0]  # noqa: E731  counterfactual ids are <provision_id>__CFn
    files = {"provisions.csv": (prov, prov.provision_id)}
    for name in ("controls_irrelevant", "counterfactuals", "v5_sample"):
        df = read(a.inputs / f"{name}.csv")
        files[f"validation_inputs/{name}.csv"] = (df, base(df.provision_id))
    log = read(a.inputs / "counterfactuals_log.csv")
    files["validation_inputs/counterfactuals_log.csv"] = (log, log.provision_id)

    rows = []
    for side in ("tune", "test"):
        (a.out / side / "validation_inputs").mkdir(parents=True)
        shutil.copy(a.inputs / "calibration.csv", a.out / side / "validation_inputs/calibration.csv")
        for rel, (df, pid) in files.items():
            keep = pid.isin(tune_ids) if side == "tune" else ~pid.isin(tune_ids)
            df[keep].to_csv(a.out / side / rel, index=False)
            rows.append({"side": side, "file": rel, "rows": int(keep.sum()), "of": len(df)})
    pd.DataFrame({"provision_id": sorted(prov.provision_id.unique())}).assign(
        side=lambda d: np.where(d.provision_id.isin(tune_ids), "tune", "test")).to_csv(a.out / "split.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(a.out / "split_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
