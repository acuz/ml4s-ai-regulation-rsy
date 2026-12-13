"""Compare rerun score tables (or any table keyed by provision_id x dimension) with the committed ones.

Used by scripts/kuma/check_all.sbatch for the runs that collect_b.py does not cover (Qwen, Mistral, M3, the
rebuilt provisions). For each pair: rows present in both, rows that differ on any compared column, and per column
the number of rows that differ (numbers within 1e-9 are equal). For a validation summary: the checks passed in
each, and the checks whose pass / fail changed.

    python scripts/kuma/compare_scores.py --out <file.csv> \
        --pair qwen <rerun scores.csv> results/tier2/final/scores/qwen/scores_qwen.csv \
        --report qwen <rerun validation_summary.csv> results/tier2/final/scores/qwen/validation_report/validation_summary.csv
A missing rerun file is reported as NOT FOUND (its job failed or did not run), not as an error.

Inputs:  the rerun and committed files given with --pair and --report
Outputs: --out (one row per pair: status, rows differing, columns differing; one line each on stdout)
Seed:    not random
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["provision_id", "dimension"]
SKIP = {"notes", "confidence"}   # free text and model self-report: listed in the per-column counts, not decisive
NOISE = 1e-3   # numeric columns that differ by less than this everywhere (GPU float noise): "same except float noise"


def differing(a: pd.Series, b: pd.Series) -> np.ndarray:
    """True where two aligned columns differ (numbers within 1e-9 are equal; empty = empty)."""
    x, y = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    if x.notna().all() and y.notna().all():
        return ~np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=0, atol=1e-9)
    return (a.astype(str).str.strip() != b.astype(str).str.strip()).to_numpy()


def max_gap(a: pd.Series, b: pd.Series) -> float | None:
    """Largest absolute difference of two aligned numeric columns; None if a column is not numeric."""
    x, y = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    if not (x.notna().all() and y.notna().all()):
        return None
    return float(np.abs(x.to_numpy(float) - y.to_numpy(float)).max()) if len(x) else 0.0


def compare_table(name: str, rerun: Path, committed: Path) -> dict:
    """Compare a rerun table with the committed one on provision_id x dimension; return one row of the --out file.

    status: "same", "DIFF", "same except float noise" (every numeric gap < NOISE) or "NOT FOUND"."""
    row = {"name": name, "kind": "table", "rerun": str(rerun), "committed": str(committed)}
    if not rerun.exists():
        return {**row, "status": "NOT FOUND"}
    r = pd.read_csv(rerun, keep_default_na=False, dtype=str)
    c = pd.read_csv(committed, keep_default_na=False, dtype=str)
    key = [k for k in KEY if k in r.columns and k in c.columns]
    cols = [x for x in c.columns if x in r.columns and x not in key]
    m = c.merge(r, on=key, how="outer", suffixes=("_c", "_r"), indicator=True)
    both = m[m["_merge"] == "both"]
    per_col = {x: int(differing(both[f"{x}_c"], both[f"{x}_r"]).sum()) for x in cols}
    decisive = [x for x in cols if x not in SKIP]
    any_diff = np.zeros(len(both), dtype=bool)
    for x in decisive:
        any_diff |= differing(both[f"{x}_c"], both[f"{x}_r"])
    n = int(any_diff.sum())
    only = int((m["_merge"] != "both").sum())
    status = "same" if n == 0 and only == 0 else "DIFF"
    detail = "; ".join(f"{x} {v}" for x, v in per_col.items() if v)
    gaps = {x: max_gap(both[f"{x}_c"], both[f"{x}_r"]) for x in decisive if per_col[x]}
    if status == "DIFF" and only == 0 and gaps and all(g is not None and g < NOISE for g in gaps.values()):
        status = "same except float noise"
        detail = "; ".join(f"{x} {per_col[x]} rows, max |diff| {g:.1e}" for x, g in gaps.items())
    return {**row, "status": status, "rows": len(c), "rows_in_both": len(both), "rows_differing": n,
            "rows_in_one_only": only, "columns_differing": detail}


def compare_report(name: str, rerun: Path, committed: Path) -> dict:
    """Compare two validation summaries check by check; return one row of the --out file.

    status: "same verdicts", "VERDICTS DIFFER" (a pass / fail changed) or "NOT FOUND"."""
    row = {"name": name, "kind": "validation summary", "rerun": str(rerun), "committed": str(committed)}
    if not rerun.exists():
        return {**row, "status": "NOT FOUND"}
    r = pd.read_csv(rerun, keep_default_na=False, dtype=str)
    c = pd.read_csv(committed, keep_default_na=False, dtype=str)
    count = lambda s: f"{(s['pass'] == 'True').sum()}/{s['pass'].isin(['True', 'False']).sum()}"  # noqa: E731
    for s in (r, c):   # "share right (all tested edits, n=140)" and "(..., n=145)" are the same check
        s["key"] = s.metric.str.replace(r"n=\d+", "n=?", regex=True)
    m = c.merge(r, on=["check", "key"], how="outer", suffixes=("_c", "_r"))
    m["metric"] = m.metric_c.fillna(m.metric_r)
    changed = m[(m.pass_c != m.pass_r) & (m.pass_c.isin(["True", "False"]) | m.pass_r.isin(["True", "False"]))]
    verdicts = "; ".join(f"{x.check} {x.metric[:50]}: {x.pass_c} -> {x.pass_r}" for x in changed.itertuples())
    return {**row, "status": "same verdicts" if changed.empty else "VERDICTS DIFFER",
            "checks_passed": f"rerun {count(r)} | committed {count(c)}", "columns_differing": verdicts}


def main() -> None:
    """Compare every --pair and --report, write the --out CSV and print one line per comparison."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=3, action="append", default=[], metavar=("NAME", "RERUN", "COMMITTED"))
    ap.add_argument("--report", nargs=3, action="append", default=[], metavar=("NAME", "RERUN", "COMMITTED"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [compare_table(n, Path(r), Path(c)) for n, r, c in a.pair]
    rows += [compare_report(n, Path(r), Path(c)) for n, r, c in a.report]
    fields = ["name", "kind", "status", "rows", "rows_in_both", "rows_differing", "rows_in_one_only", "checks_passed",
              "columns_differing", "rerun", "committed"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for x in rows:
        extra = x.get("checks_passed") or (f"{x.get('rows_differing')} of {x.get('rows')} rows differ"
                                           if "rows" in x else "")
        print(f"{x['name']:10} {x['kind']:18} {x['status']:16} {extra}  {x.get('columns_differing', '')}"[:240])


if __name__ == "__main__":
    main()
