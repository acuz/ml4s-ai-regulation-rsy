"""Shared steps for methods scored on CPU inside the repo (baselines A4, M1 ablation A5): write a method folder in
the layout of results/tier2/method_runs/<method>/, validate it on the TEST side of split_v1 and compute its index.

Used by scripts/tier2/baselines.py and scripts/tier2/provision_enforcement.py.

Layout of a method folder (same as results/tier2/method_runs/rules/):
    scores_<name>.csv                      all 1,320 provisions
    validation/scores_calibration.csv      calibration examples
    validation/scores_counterfactuals.csv  V7 edits
    validation/scores_controls_irrelevant.csv
    v5/rerun/scores_<name>.csv             second run on the V5 sample
    validation_report/                     validate.py output (TEST side)
    index/                                 index_and_stri.py output
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TREE = REPO / "data/processed/tier2"
PROVISIONS = TREE / "provisions_v3/provisions.csv"
TEST = TREE / "split_v1/test"
INPUTS = TEST / "validation_inputs"
STRI = REPO / "data/external/oecd_stri/oecd_digital_stri_2014_2025.csv"
KEY = ["provision_id", "dimension"]
# input file -> output file, relative to the method folder ({name} = method name)
FILES = {PROVISIONS: "scores_{name}.csv",
         INPUTS / "calibration.csv": "validation/scores_calibration.csv",
         INPUTS / "counterfactuals.csv": "validation/scores_counterfactuals.csv",
         INPUTS / "controls_irrelevant.csv": "validation/scores_controls_irrelevant.csv",
         INPUTS / "v5_sample.csv": "v5/rerun/scores_{name}.csv"}


def write_scores(folder: Path, name: str, score_file: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    """Score every input file with `score_file` (provisions frame -> scores frame) into a NEW method folder."""
    if folder.exists():
        sys.exit(f"{folder} exists: not overwritten (choose a new folder)")
    for src, rel in FILES.items():
        out = folder / rel.format(name=name)
        out.parent.mkdir(parents=True, exist_ok=True)
        score_file(pd.read_csv(src, keep_default_na=False)).to_csv(out, index=False)


def test_rows(scores: Path, out: Path) -> Path:
    """Rows of `scores` on the TEST side of split_v1 (the protocol validates on the 908 test rows)."""
    keys = pd.read_csv(TEST / "provisions.csv", keep_default_na=False, usecols=KEY).astype(str)
    kept = pd.read_csv(scores, keep_default_na=False, dtype=str).merge(keys, on=KEY, how="inner")
    assert len(kept) == len(keys), f"{scores}: {len(kept)} test rows, {len(keys)} expected"
    kept.to_csv(out, index=False)
    return out


def validate(folder: Path, name: str) -> pd.DataFrame:
    """Run src/tier2/validate.py on the method folder; return validation_summary.csv."""
    out = folder / "validation_report"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, str(REPO / "src/tier2/validate.py"), "--method", name, "--provisions",
               str(TEST / "provisions.csv"),
               "--scores", str(test_rows(folder / f"scores_{name}.csv", Path(tmp) / "test.csv")),
               "--inputs", str(INPUTS), "--input-scores", str(folder / "validation"),
               "--rerun-scores", *map(str, sorted(folder.glob(f"v5/*/scores_{name}.csv"))), "--out", str(out)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    return pd.read_csv(out / "validation_summary.csv", keep_default_na=False)


def index(folder: Path, name: str) -> pd.DataFrame:
    """Run scripts/tier2/index_and_stri.py on all 1,320 provisions (with the STRI); return index.csv."""
    out = folder / "index"
    cmd = [sys.executable, str(REPO / "scripts/tier2/index_and_stri.py"), "--scores", str(folder / f"scores_{name}.csv"),
           "--provisions", str(PROVISIONS), "--codebook", str(REPO / "docs/tier2/codebook.yaml"), "--out", str(out),
           "--method", name, "--stri", str(STRI), "--stri-country-col", "REF_AREA", "--stri-value-col", "OBS_VALUE",
           "--stri-year-col", "TIME_PERIOD", "--stri-filter", "MEASURE=STRI"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return pd.read_csv(out / "index.csv", index_col=0)


def passed(summary: pd.DataFrame) -> str:
    """'passed/total' over the checks that have a pass / fail (info rows excluded)."""
    p = summary["pass"].astype(str)
    counted = p.isin(["True", "False"])
    return f"{int((p[counted] == 'True').sum())}/{int(counted.sum())}"
