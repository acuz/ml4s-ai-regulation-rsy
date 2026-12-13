"""Rules v3: one try of M1 with a set of switches (src/tier2/m1_rules.py) on one side of split_v1.

Each try scores the side's provisions and validation inputs with M1(**switches), runs src/tier2/validate.py on
them and appends one summary line (checks passed, failed checks, V13 on the side's expert items, agreement with
Qwen on relevance) to tries.csv, so the tries can be compared.

    PYTHONPATH=src python scripts/tier2/rules_v3_try.py --name try1 --switches '{"law_level_enforcement": false}'
    PYTHONPATH=src python scripts/tier2/rules_v3_try.py --name final --side test --switches '<frozen v3 switches>'

Tuning happens on the TUNE side only (codebook changelog 2026-12-04): validation V1-V11 on tune, the expert's
items that are on the tune side (V13, 9 of 35) and, for information, agreement with Qwen. The TEST side is run
once, with the frozen switches (--side test also scores all 1,320 provisions into all/scores_rules.csv).
Output: <root>/<side>/<name>/ (scores, validation inputs, V5 rerun, validation_report/, snapshot of m1_rules.py,
codebook.yaml and the switches) and one line appended to <root>/<side>/tries.csv. Never overwrites a try.
Deterministic (no seed).

Inputs:  data/processed/tier2/split_v1/<side>/ (provisions.csv, validation_inputs/), split_v1/split.csv,
         data/processed/tier2/provisions_v3/provisions.csv (--side test),
         results/tier2/method_runs/qwen/scores_qwen.csv,
         results/tier2/final/v13_sample/ (expert sheet and key; V13 columns empty if absent)
Outputs: <root>/<side>/<name>/ and <root>/<side>/tries.csv (default <root> = data/processed/tier2/scores_rules_v3)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from tier2 import v13
from tier2.format_check import SCORE_COLUMNS
from tier2.instruments import CODEBOOK
from tier2.m1_rules import M1

REPO = Path(__file__).resolve().parents[2]
SPLIT = REPO / "data/processed/tier2/split_v1"
PROVISIONS = REPO / "data/processed/tier2/provisions_v3/provisions.csv"
QWEN = REPO / "results/tier2/method_runs/qwen/scores_qwen.csv"
INPUTS = ("calibration", "controls_irrelevant", "counterfactuals")


def score_file(m1: M1, src: Path, dst: Path) -> pd.DataFrame:
    """Score one provisions file with M1 and write it in the shared format."""
    prov = pd.read_csv(src, keep_default_na=False)
    df = pd.DataFrame([{"provision_id": r.provision_id, "dimension": r.dimension, "method": "rules",
                        **m1.score(r.text_en, r.dimension, r.instrument_id)} for r in prov.itertuples()])[SCORE_COLUMNS]
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    return df


def score_all(m1: M1, side: Path, out: Path, full: bool) -> None:
    """Provisions of the side, validation inputs, V5 rerun (deterministic method: same code twice)."""
    score_file(m1, side / "provisions.csv", out / "scores_rules.csv")
    for f in INPUTS:
        score_file(m1, side / f"validation_inputs/{f}.csv", out / f"validation/scores_{f}.csv")
    score_file(m1, side / "validation_inputs/v5_sample.csv", out / "v5/rerun/scores_rules.csv")
    if full:  # final run: the deliverable on all 1,320 provisions
        score_file(m1, PROVISIONS, out / "all/scores_rules.csv")


def validate(side: Path, out: Path) -> pd.DataFrame:
    """src/tier2/validate.py on the side; returns validation_summary.csv."""
    cmd = [sys.executable, str(REPO / "src/tier2/validate.py"), "--method", "rules",
           "--provisions", str(side / "provisions.csv"), "--scores", str(out / "scores_rules.csv"),
           "--inputs", str(side / "validation_inputs"), "--input-scores", str(out / "validation"),
           "--rerun-scores", str(out / "v5/rerun/scores_rules.csv"), "--out", str(out / "validation_report")]
    r = subprocess.run(cmd, capture_output=True, text=True)  # output not shown unless validate.py fails
    if r.returncode:
        sys.exit(r.stderr)
    return pd.read_csv(out / "validation_report/validation_summary.csv", keep_default_na=False)


V13_COLUMNS = ("n", "expert_yes", "method_yes", "agreement", "cohen_kappa", "strength_all_rows_exact",
               "breadth_all_rows_exact", "enforcement_all_rows_exact")


def expert_items(side_name: str, scores: pd.DataFrame) -> dict:
    """V13 on the expert's items of this side (provision in split.csv on that side); empty without the sheet."""
    d = v13.expert_sample()
    if d is None:
        return {f"V13 {k}": None for k in V13_COLUMNS}
    split = pd.read_csv(SPLIT / "split.csv")
    d = d[d.provision_id.map(dict(zip(split.provision_id, split.side))) == side_name]
    # stratum D controls (provision x another dimension) are scored in the controls file, not here
    pairs = set(zip(scores.provision_id, scores.dimension))
    d = d[[(p, dim) in pairs for p, dim in zip(d.provision_id, d.dimension)]]
    row = v13.method_row(v13.with_scores(d, scores.astype(str), "rules"), "rules")
    return {f"V13 {k}": row[k] for k in V13_COLUMNS}


def qwen_agreement(scores: pd.DataFrame) -> dict:
    """For information only: relevance agreement with Qwen (the best method on relevance in V13)."""
    q = pd.read_csv(QWEN, keep_default_na=False, dtype=str)
    m = scores.astype(str).merge(q, on=["provision_id", "dimension"], suffixes=("", "_q"))
    a, b = m.relevant.eq("True"), m.relevant_q.eq("True")
    return {"share relevant": round(a.mean(), 3), "qwen agreement": round((a == b).mean(), 3),
            "qwen kappa": round(cohen_kappa_score(a, b), 3)}


def summary_row(name: str, switches: dict, s: pd.DataFrame, extra: dict) -> dict:
    """One line of tries.csv: checks passed, failed checks, V13 and Qwen columns."""
    p = s["pass"].astype(str)
    failed = s[p == "False"].apply(lambda r: f"{r.check} {r.metric} = {r.value}", axis=1).tolist()
    return {"try": name, "switches": json.dumps(switches, sort_keys=True),
            "checks passed": f"{(p == 'True').sum()}/{p.isin(['True', 'False']).sum()}",
            "failed": " | ".join(failed), **extra}


def main():
    """Run one try and append its line to tries.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--switches", default="{}", help="JSON dict of M1 keyword arguments")
    ap.add_argument("--side", choices=["tune", "test"], default="tune")
    ap.add_argument("--root", type=Path, default=REPO / "data/processed/tier2/scores_rules_v3")
    a = ap.parse_args()
    switches, side, out = json.loads(a.switches), SPLIT / a.side, a.root / a.side / a.name
    if out.exists():
        sys.exit(f"{out} exists: not overwritten (choose a new try name)")
    (out / "snapshot").mkdir(parents=True)
    for p in (REPO / "src/tier2/m1_rules.py", CODEBOOK):
        shutil.copy(p, out / "snapshot" / Path(p).name)
    (out / "snapshot/switches.json").write_text(json.dumps(switches, indent=2) + "\n")
    score_all(M1(**switches), side, out, full=a.side == "test")
    s = validate(side, out)
    scores = pd.read_csv(out / "scores_rules.csv", keep_default_na=False)
    row = summary_row(a.name, switches, s, {**expert_items(a.side, scores), **qwen_agreement(scores)})
    tries = a.root / a.side / "tries.csv"
    pd.concat([pd.read_csv(tries), pd.DataFrame([row])] if tries.exists() else [pd.DataFrame([row])]).to_csv(
        tries, index=False)
    print("\n".join(f"{k}: {v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
