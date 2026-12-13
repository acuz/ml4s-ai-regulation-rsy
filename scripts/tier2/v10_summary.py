"""V10 original vs translation on the SAME content, same subsets for every method (task A6).

    PYTHONPATH=src python scripts/tier2/v10_summary.py [--out results/tier2/final/v10]

For qwen, nli, llama (try5), mistral: scores on text_original (scores_<m>_original.csv) vs scores on the English
translation of the same segments (scores_<m>_v10_segments.csv, built from make_v10_segments.py). Ordinal
Krippendorff alpha per axis with tier2.validate.alpha (as V5), threshold 0.67; on the TEST side of split_v1
(main result) and on all 275 non-English rows (appendix), overall and per language. Per language also the
agreement rate (share of rows with the same score): for Chinese, alpha is not informative because the sentence
splitter does not split on 。 (facts.md section h), so the agreement rate is the number to read.
Checks first that alpha on the 275 rows equals each method's validation_report/v10_summary.csv.
Deterministic (no seed). Output: v10_summary.csv, v10_per_language.csv. Refuses an existing --out.

Inputs:  results/tier2/method_runs/{qwen,nli,llama_try5,mistral}/scores_<m>_original.csv and
         scores_<m>_v10_segments.csv, their validation_report/v10_summary.csv (consistency check),
         data/processed/tier2/split_v1/test/provisions.csv, data/processed/tier2/provisions_v3/provisions.csv (language)
Outputs: <out>/v10_summary.csv, <out>/v10_per_language.csv (default <out> = results/tier2/final/v10)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from tier2.validate import alpha

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results/tier2/method_runs"  # the method runs (scores as produced); final v3 scores: results/tier2/final/
TEST = REPO / "data/processed/tier2/split_v1/test/provisions.csv"
PROVISIONS = REPO / "data/processed/tier2/provisions_v3/provisions.csv"
KEY = ["provision_id", "dimension"]
AXES = ("strength", "breadth", "enforcement")
METHODS = {"qwen": ("qwen", "qwen"), "nli": ("nli", "nli"), "llama": ("llama_try5", "llama"),
           "mistral": ("mistral", "mistral")}


def pairs(method: str) -> pd.DataFrame:
    """Original vs English-segment scores of one method, one row per provision x dimension, with side and language."""
    folder, name = METHODS[method]
    o = pd.read_csv(RESULTS / folder / f"scores_{name}_original.csv", keep_default_na=False)
    e = pd.read_csv(RESULTS / folder / f"scores_{name}_v10_segments.csv", keep_default_na=False)
    m = o.merge(e, on=KEY, suffixes=("_orig", "_en"))
    assert len(m) == len(o) == 275, (method, len(o), len(m))
    test = set(map(tuple, pd.read_csv(TEST, keep_default_na=False)[KEY].to_numpy()))
    lang = pd.read_csv(PROVISIONS, keep_default_na=False).set_index(KEY).language
    m["side"] = ["test" if k in test else "tune" for k in zip(m.provision_id, m.dimension)]
    m["language"] = [lang[k] for k in zip(m.provision_id, m.dimension)]
    return m


def stats(m: pd.DataFrame) -> dict:
    """n, alpha per axis, agreement rate per axis, same relevance judgement."""
    r = {"n": len(m)}
    for ax in AXES:
        a, b = m[f"{ax}_orig"].astype(int).to_numpy(), m[f"{ax}_en"].astype(int).to_numpy()
        r[f"alpha_{ax}"] = round(alpha(a, b), 4)
        r[f"agreement_{ax}"] = round(float((a == b).mean()), 4)
    same = m.relevant_orig.astype(str).str.lower() == m.relevant_en.astype(str).str.lower()
    r["same_relevance"] = round(float(same.mean()), 4)
    return r


def check_existing(method: str, all_rows: dict) -> None:
    """Alpha on the 275 rows must equal the method's existing v10_summary.csv; stop if it differs."""
    s = pd.read_csv(RESULTS / METHODS[method][0] / "validation_report/v10_summary.csv", keep_default_na=False)
    for ax in AXES:
        old = float(s[s.metric.str.startswith(f"alpha {ax}")].value.iloc[0])
        ok = abs(old - all_rows[f"alpha_{ax}"]) < 5e-5
        print(f"{method} {ax}: all 275 rows alpha {all_rows[f'alpha_{ax}']} vs v10_summary.csv {old}: "
              f"{'same' if ok else 'DIFFERENT'}")
        if not ok:
            sys.exit(f"{method}: V10 alpha differs from validation_report/v10_summary.csv")


def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary (method x subset) and per-language table (method x subset x language)."""
    summary, per_lang = [], []
    for method in METHODS:
        m = pairs(method)
        for subset, sub in (("test", m[m.side == "test"]), ("all 275", m)):
            r = stats(sub)
            if subset == "all 275":
                check_existing(method, r)
            summary.append({"method": method, "subset": subset, **r,
                            **{f"pass_{ax}": r[f"alpha_{ax}"] >= 0.67 for ax in AXES}})
            for lang, g in sub.groupby("language"):
                per_lang.append({"method": method, "subset": subset, "language": lang, **stats(g),
                                 "note": "alpha not informative (splitter, facts.md h): read agreement"
                                 if lang == "zh" else ""})
    return pd.DataFrame(summary), pd.DataFrame(per_lang)


def main():
    """Write the two tables and print them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/tier2/final/v10")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (choose another --out)")
    summary, per_lang = tables()
    a.out.mkdir(parents=True)
    summary.to_csv(a.out / "v10_summary.csv", index=False)
    per_lang.to_csv(a.out / "v10_per_language.csv", index=False)
    with pd.option_context("display.width", 250):
        print(summary.to_string(index=False))
        print(per_lang[per_lang.subset == "test"].drop(columns="note").to_string(index=False))


if __name__ == "__main__":
    main()
