"""Run src/tier2/validate.py for the six Tier 2 methods with one command (task A1).

    python scripts/tier2/run_validation_all.py [--out-name validation_report_v2] [--methods rules qwen ...]

For each method, validate.py gets the method's scores restricted to the TEST side of split_v1 (the scores files
hold all 1,320 rows; the protocol validates on the 908 test rows), its scores on the validation inputs
(`validation/`) and its V5 variants (`v5/<variant>/`, alphabetical order, as in the original runs).
Output: results/tier2/method_runs/<folder>/<out-name>/. An existing output folder is never touched: the script stops.
At the end, each new validation_summary.csv is compared with the existing validation_report/ one.
No model is run and no random choice is made (no seed needed).

Inputs:  results/tier2/method_runs/<folder>/ (scores_<name>.csv, validation/, v5/<variant>/scores_<name>.csv,
         validation_report/validation_summary.csv for the comparison), data/processed/tier2/split_v1/test/
         (provisions.csv, validation_inputs/)
Outputs: results/tier2/method_runs/<folder>/<out-name>/ (default <out-name> = validation_report_v2)
Seed:    not random
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results/tier2/method_runs"  # the method runs (scores as produced); final v3 scores: results/tier2/final/
TEST = REPO / "data/processed/tier2/split_v1/test"
KEY = ["provision_id", "dimension"]

# method -> (results folder, name used in the score files and in validate.py --method)
METHODS = {
    "rules": ("rules", "rules"),
    "qwen": ("qwen", "qwen"),
    "nli": ("nli", "nli"),
    "llama": ("llama_try5", "llama"),
    "mistral": ("mistral", "mistral"),
    "m3": ("ws_validation", "ws"),
}


def test_rows(scores: Path, out: Path) -> Path:
    """Write the rows of `scores` that are on the TEST side (same order as the scores file) to `out`."""
    keys = pd.read_csv(TEST / "provisions.csv", keep_default_na=False, usecols=KEY)
    df = pd.read_csv(scores, keep_default_na=False, dtype=str)
    kept = df.merge(keys.astype(str), on=KEY, how="inner")
    assert len(kept) == len(keys), f"{scores}: {len(kept)} test rows found, {len(keys)} expected"
    kept.to_csv(out, index=False)
    return out


def validate_one(method: str, out_name: str, tmp: Path) -> Path:
    """Call validate.py for one method; return its output folder."""
    folder, name = METHODS[method]
    base = RESULTS / folder
    out = base / out_name
    if out.exists():
        sys.exit(f"{out} exists: not overwritten (choose another --out-name)")
    # V5 variants are scored on 68 test rows only, so they are passed as they are
    reruns = sorted(base.glob(f"v5/*/scores_{name}.csv"))
    cmd = [sys.executable, str(REPO / "src/tier2/validate.py"), "--method", name,
           "--provisions", str(TEST / "provisions.csv"),
           "--scores", str(test_rows(base / f"scores_{name}.csv", tmp / f"{method}_test.csv")),
           "--inputs", str(TEST / "validation_inputs"), "--input-scores", str(base / "validation"),
           "--rerun-scores", *map(str, reruns), "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:                          # show why validate.py failed (its output is captured)
        sys.exit(r.stderr)
    return out


def compare(method: str, out: Path) -> dict:
    """Compare the new validation_summary.csv with the existing one; return passed / total and equality."""
    new = pd.read_csv(out / "validation_summary.csv", keep_default_na=False, dtype=str)
    old = pd.read_csv(RESULTS / METHODS[method][0] / "validation_report/validation_summary.csv",
                      keep_default_na=False, dtype=str)
    counted = new[new["pass"].isin(["True", "False"])]
    same = new.equals(old)
    if not same:
        diff = new.merge(old, how="outer", indicator=True).query("_merge != 'both'")
        print(f"\n{method}: summary differs from validation_report/\n{diff.to_string(index=False)}")
    return {"method": method, "passed": int((counted["pass"] == "True").sum()), "checks": len(counted),
            "identical_to_existing": same}


def main():
    """Validate the chosen methods, then print the method x checks-passed table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", default="validation_report_v2")
    ap.add_argument("--methods", nargs="*", default=list(METHODS), choices=list(METHODS))
    a = ap.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for m in a.methods:
            rows.append(compare(m, validate_one(m, a.out_name, Path(tmp))))
    t = pd.DataFrame(rows)
    t["passed / checks"] = t.passed.astype(str) + "/" + t.checks.astype(str)
    print(t[["method", "passed / checks", "identical_to_existing"]].to_string(index=False))


if __name__ == "__main__":
    main()
