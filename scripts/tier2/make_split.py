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


def parse_args() -> argparse.Namespace:
    """Read the command line; stop if --out already exists (results are never overwritten)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisions", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--tune", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: not overwritten (choose a new folder)")
    return a


def read(path: Path) -> pd.DataFrame:
    """Read a CSV with empty cells kept as "" (not NaN)."""
    return pd.read_csv(path, keep_default_na=False)


def draw_tune_ids(prov: pd.DataFrame, share: float, seed: int) -> set:
    """Per instrument (sorted), draw round(share x n) provision ids for TUNE; the rest is TEST."""
    rng = np.random.default_rng(seed)
    tune_ids = set()
    for _, g in prov.groupby("instrument_id", sort=True):
        ids = np.array(sorted(g.provision_id.unique()))
        n = int(round(share * len(ids)))
        tune_ids |= set(rng.permutation(ids)[:n])
    return tune_ids


def files_to_split(prov: pd.DataFrame, inputs: Path) -> dict:
    """Map each output file to (table, provision id of each row) used to put the row in tune or test."""
    files = {"provisions.csv": (prov, prov.provision_id)}
    for name in ("controls_irrelevant", "counterfactuals", "v5_sample"):
        df = read(inputs / f"{name}.csv")
        # counterfactual ids are <provision_id>__CFn: the row follows its original provision
        files[f"validation_inputs/{name}.csv"] = (df, df.provision_id.str.split("__").str[0])
    log = read(inputs / "counterfactuals_log.csv")
    files["validation_inputs/counterfactuals_log.csv"] = (log, log.provision_id)
    return files


def write_sides(files: dict, tune_ids: set, inputs: Path, out: Path) -> pd.DataFrame:
    """Write the tune/ and test/ copies of every file; return the row counts per side and file."""
    rows = []
    for side in ("tune", "test"):
        (out / side / "validation_inputs").mkdir(parents=True)
        shutil.copy(inputs / "calibration.csv", out / side / "validation_inputs/calibration.csv")
        for rel, (df, pid) in files.items():
            keep = pid.isin(tune_ids) if side == "tune" else ~pid.isin(tune_ids)
            df[keep].to_csv(out / side / rel, index=False)
            rows.append({"side": side, "file": rel, "rows": int(keep.sum()), "of": len(df)})
    return pd.DataFrame(rows)


def main() -> None:
    """Draw the TUNE provisions per instrument and write every file split into tune/ and test/."""
    a = parse_args()
    prov = read(a.provisions)
    tune_ids = draw_tune_ids(prov, a.tune, a.seed)
    summary = write_sides(files_to_split(prov, a.inputs), tune_ids, a.inputs, a.out)
    pd.DataFrame({"provision_id": sorted(prov.provision_id.unique())}).assign(
        side=lambda d: np.where(d.provision_id.isin(tune_ids), "tune", "test")).to_csv(a.out / "split.csv", index=False)
    summary.to_csv(a.out / "split_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
