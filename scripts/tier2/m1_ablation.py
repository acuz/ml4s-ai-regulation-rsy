"""Ablation of M1 (task A5, "Removed" table as in Project 1): switch off one rule of M1 at a time.

For each variant the script rescores provisions + validation inputs, validates on the TEST side and computes
the index. First checks that M1 with its default switches reproduces results/tier2/method_runs/rules/ exactly
(all score files). The table then gives, per variant, the main check values, the checks passed, the Spearman
correlation of its index with the full M1 index, and what changes when the rule is removed.
Variants: full M1, no relevance gate, no false cues, breadth from any sentence, no law-level enforcement,
mean over sentences (instead of max).

    PYTHONPATH=src python scripts/tier2/m1_ablation.py [--out results/tier2/supplementary/rules_ablation]

Output: <out>/<variant>/ (method folder, see src/tier2/check_runner.py) and <out>/m1_ablation.csv.
Deterministic (no random choice, no seed needed).

Inputs:  data/processed/tier2/provisions_v3/provisions.csv, data/processed/tier2/split_v1/test/validation_inputs/,
         results/tier2/method_runs/rules/ (frozen M1 scores, for the reproduction check)
Outputs: <out>/<variant>/ for each variant, <out>/m1_ablation.csv
         (default <out> = results/tier2/supplementary/rules_ablation)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from tier2 import check_runner as C
from tier2.format_check import SCORE_COLUMNS
from tier2.m1_rules import M1

RULES = C.REPO / "results/tier2/method_runs/rules"
VARIANTS = {"full M1": {}, "no relevance gate": {"relevance_gate": False}, "no false cues": {"false_cues": False},
            "breadth from any sentence": {"breadth_on_duty_sentence": False},
            "no law-level enforcement": {"law_level_enforcement": False}, "mean over sentences": {"aggregation": "mean"}}


def scorer(m1: M1):
    """Provisions frame -> shared-format scores of this M1 variant."""
    def score_file(prov: pd.DataFrame) -> pd.DataFrame:
        """Score every row of `prov` with this M1 variant and return the scores in the shared format."""
        rows = [{"provision_id": r.provision_id, "dimension": r.dimension, "method": "rules",
                 **m1.score(r.text_en, r.dimension, r.instrument_id)} for r in prov.itertuples()]
        return pd.DataFrame(rows)[SCORE_COLUMNS]
    return score_file


def check_default_reproduces(folder: Path) -> None:
    """Every score file of the default variant must equal the frozen rules output; stop otherwise."""
    for rel in C.FILES.values():
        rel = rel.format(name="rules")
        new = pd.read_csv(folder / rel, keep_default_na=False, dtype=str)
        old = pd.read_csv(RULES / rel, keep_default_na=False, dtype=str)
        same = new.equals(old)
        print(f"default M1 vs results/tier2/method_runs/rules/{rel}: {'identical' if same else 'DIFFERENT'}")
        if not same:
            diff = new.compare(old) if new.shape == old.shape else f"shapes {new.shape} vs {old.shape}"
            sys.exit(f"default M1 does not reproduce {rel}:\n{diff}")


def metric(s: pd.DataFrame, check: str, starts: str) -> float:
    """Value of the first summary row of `check` whose metric starts with `starts`."""
    row = s[(s.check == check) & s.metric.str.startswith(starts)]
    return float(row.value.iloc[0])


def summarise(name: str, s: pd.DataFrame, idx: pd.DataFrame, full_idx: pd.DataFrame) -> dict:
    """One row of the ablation table from validation_summary.csv and index.csv."""
    ranked = [j for j in full_idx.index if j != "Italy+EU"]  # International kept: it is an index value too
    rho = spearmanr(full_idx.loc[ranked, "index"], idx.loc[ranked, "index"]).statistic
    v11 = s[(s.check == "V11") & (s.threshold != "info")].value.astype(float)
    return {"variant": name, "V2 no valid evidence": metric(s, "V2", "share"), "V3 of 24": metric(s, "V3", "axis"),
            "V7 right": metric(s, "V7", "share right"), "V7 only right axis": metric(s, "V7", "specificity"),
            "V8 score": metric(s, "V8", "share of pairs respected (score"),
            "V9 AISR": metric(s, "V9", "AI Safety"), "V9 off-topic": metric(s, "V9", "irrelevant"),
            "V11 max share": round(v11.max(), 4), "checks passed": C.passed(s),
            "index rho vs full": round(float(rho), 3)}


def removed(row: dict, full: dict) -> str:
    """What changes when the rule is removed (non-zero differences vs full M1)."""
    out = []
    for k, v in row.items():
        if k in ("variant", "checks passed", "index rho vs full") or v == full[k]:
            continue
        out.append(f"{k} {v - full[k]:+.3g}")
    n, f = (int(x.split("/")[0]) for x in (row["checks passed"], full["checks passed"]))
    if n != f:
        out.append(f"checks {n - f:+d}")
    return "; ".join(out) or "no change"


def main():
    """Run the variants, write m1_ablation.csv and print it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=C.REPO / "results/tier2/supplementary/rules_ablation")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (choose another --out)")
    rows, full_idx = [], None
    for name, switches in VARIANTS.items():
        folder = a.out / name.replace(" ", "_").replace("-", "_")
        C.write_scores(folder, "rules", scorer(M1(**switches)))
        if not switches:
            check_default_reproduces(folder)
        s, idx = C.validate(folder, "rules"), C.index(folder, "rules")
        full_idx = idx if full_idx is None else full_idx
        rows.append(summarise(name, s, idx, full_idx))
    for r in rows:
        r["removed (change vs full M1)"] = removed(r, rows[0])
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "m1_ablation.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
