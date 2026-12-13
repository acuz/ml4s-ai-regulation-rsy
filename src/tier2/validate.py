"""Run the validation protocol (docs/tier2/validation_protocol.tex) on ONE method: V1, V2, V3, V5, V7, V8, V9, V11.

Method-agnostic: it only reads score files in the shared format. V6, V10, V12 compare methods or the index and
are computed elsewhere. Thresholds are the ones fixed in the protocol.

    python src/tier2/validate.py --method rules \
        --provisions .../provisions_v3/provisions.csv --scores .../scores_rules.csv \
        --inputs .../validation_inputs/ --input-scores .../validation_rules/ [--rerun-scores second_run.csv] \
        --out .../validation_rules/
--input-scores folder holds the method's scores on the validation inputs:
    scores_calibration.csv, scores_counterfactuals.csv, scores_controls_irrelevant.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tier2.counterfactuals import AXES, TRANSFORMS
from tier2.format_check import METHODS, normalise
from tier2.instruments import load_codebook


AXIS_SCORES = ("strength", "breadth", "enforcement", "enforcement_text")
EVIDENCE_OF = {"strength": "evidence_strength", "breadth": "evidence_breadth", "enforcement_text": "evidence_enforcement"}

# V8 known orderings, fixed in the protocol: (first, second, dimension or None = every dimension, axis or None)
NO_LIABILITY = ["EU_HLEG_2019", "EU_ALTAI_2020", "US_NIST_RMF_2023", "US_NIST_GAI_2024", "INT_OECD_2024",
                "INT_G7_CODE_2023", "INT_G7_PRINC_2023", "INT_BLETCHLEY_2023", "INT_SEOUL_2024", "INT_UN_78265",
                "INT_AISR_2025", "INT_AISR_2026", "CN_GENAI_2023", "CN_LABEL_2025", "JP_AIPROMO_2025"]
ORDERINGS = ([("EU_AIACT_2024", "EU_HLEG_2019", d) for d in ("D04", "D01", "D11")]
             + [("EU_AIACT_2024", "US_NIST_RMF_2023", d) for d in ("D07", "D11")]
             + [("EU_PLD_2024", t, "D08") for t in NO_LIABILITY]
             + [("CN_LABEL_2025", "CN_GENAI_2023", "D05"), ("EU_GDPR_2016", "INT_OECD_2024", "D03")])
CONTROL_TEXTS = ["INT_AISR_2025", "INT_AISR_2026"]


def read(path: Path) -> pd.DataFrame:
    """Read a scores file: `relevant` as bool, axis scores as numbers (NaN if not a number, so V1 flags them)."""
    df = pd.read_csv(path, keep_default_na=False)
    df["relevant"] = df.relevant.astype(str).str.lower() == "true"
    for a in AXIS_SCORES:
        df[a] = pd.to_numeric(df[a], errors="coerce")
    return df


# ---------------------------------------------------------------- V1, V2
def v1_valid(df: pd.DataFrame, keys: set | None) -> pd.Series:
    """Return True for each row in the valid format: levels 0-3, known method, source and confidence, all axes 0
    when not relevant, and (if `keys` is given) a provision x dimension pair that exists in the provisions."""
    ok = pd.Series(True, index=df.index)
    for a in AXIS_SCORES:
        ok &= df[a].isin([0, 1, 2, 3])
    ok &= df.method.isin(METHODS) & df.enforcement_source.isin(["text", "law"])
    ok &= df.confidence.isin(["high", "medium", "low"])
    ok &= df.relevant | ((df.strength == 0) & (df.breadth == 0) & (df.enforcement == 0))
    if keys is not None:
        ok &= pd.MultiIndex.from_arrays([df.provision_id, df.dimension]).isin(list(keys))
    return ok


def v2_evidence(df: pd.DataFrame, texts: dict) -> pd.DataFrame:
    """One row per score > 0 (strength, breadth, enforcement_text): is its evidence valid?"""
    rows = []
    for r in df.itertuples():
        text = normalise(texts.get(r.provision_id, ""))
        for axis, col in EVIDENCE_OF.items():
            if getattr(r, axis) > 0:
                ev = str(getattr(r, col))
                ok = bool(ev.strip()) and normalise(ev) in text and len(ev.split()) <= 40
                rows.append({"provision_id": r.provision_id, "dimension": r.dimension, "axis": axis, "valid": ok})
    return pd.DataFrame(rows, columns=["provision_id", "dimension", "axis", "valid"])


def zero_invalid(df: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Protocol: a score without valid evidence is set to 0 for all later checks."""
    df = df.copy()
    bad = ev[~ev.valid]
    for axis, g in bad.groupby("axis"):
        idx = df.set_index(["provision_id", "dimension"]).index.isin(list(zip(g.provision_id, g.dimension)))
        df.loc[idx, axis] = 0
        if axis == "enforcement_text":  # the final enforcement can only come from the law-level rule
            df.loc[idx & (df.enforcement_source == "text"), "enforcement"] = 0
    return df


# ---------------------------------------------------------------- V3
def v3_calibration(cal_scores: pd.DataFrame, cb: dict) -> tuple[int, pd.DataFrame]:
    """Compare the scores of the codebook calibration examples with their gold levels.

    Returns the number of axis scores that agree and one row per example x axis. The gold enforcement is
    compared with enforcement_text (the text level, before the law-level backstop)."""
    rows = []
    for i, ex in enumerate(cb["examples_calibration"]):
        got = cal_scores[cal_scores.provision_id == f"CAL_p{i + 1:04d}"].iloc[0]
        for axis, col in (("strength", "strength"), ("breadth", "breadth"), ("enforcement", "enforcement_text")):
            rows.append({"example": i + 1, "dimension": ex["dimension"], "axis": axis,
                         "gold": ex["gold"][axis], "got": int(got[col]), "agree": int(got[col]) == ex["gold"][axis]})
    d = pd.DataFrame(rows)
    return int(d.agree.sum()), d


# ---------------------------------------------------------------- V5
def alpha(a: np.ndarray, b: np.ndarray) -> float:
    """Return Krippendorff's ordinal alpha between two runs (1.0 if identical: alpha is undefined then)."""
    if np.array_equal(a, b):
        return 1.0
    import krippendorff
    return float(krippendorff.alpha(reliability_data=np.vstack([a, b]).astype(float), level_of_measurement="ordinal"))


# ---------------------------------------------------------------- V7
def v7_counterfactuals(log: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Return one row per counterfactual edit: score before and after, and whether the change is as expected.

    status "floor/ceiling": the original level leaves no room for the expected change. "wrong": the score
    moved in the opposite direction. "specific": the other axes did not change."""
    b = before.set_index(["provision_id", "dimension"])
    a = after.assign(provision_id=after.provision_id.str.replace(r"__CF\d+$", "", regex=True),
                     cf_id=after.provision_id.str.extract(r"__(CF\d+)$")[0]).set_index(["cf_id", "provision_id", "dimension"])
    rows = []
    for r in log.itertuples():
        _, axis, expect, apart = TRANSFORMS[r.cf_id]
        x0, x1 = b.loc[(r.provision_id, r.dimension)], a.loc[(r.cf_id, r.provision_id, r.dimension)]
        v0, v1 = int(x0[axis]), int(x1[axis])
        others = [o for o in AXES if o != axis]
        status = ("not relevant before" if not x0.relevant else "floor/ceiling" if apart(v0) else "tested")
        right = expect(v0, v1)
        # edits that should raise the level (CF9 sets enforcement to 1, so it raises it only from 0)
        target_up = r.cf_id in ("CF3", "CF7") or (r.cf_id == "CF9" and v0 < 1)
        wrong = (v1 < v0) if target_up else (v1 > v0)
        rows.append({"cf_id": r.cf_id, "axis": axis, "provision_id": r.provision_id, "dimension": r.dimension,
                     "status": status, "before": v0, "after": v1, "right": right, "unchanged": v1 == v0,
                     "wrong": wrong, "delta": v1 - v0,
                     "specific": all(int(x0[o]) == int(x1[o]) for o in others)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- V8
def aggregate(df: pd.DataFrame, instrument_of: dict, general: dict | None = None) -> pd.DataFrame:
    """Codebook aggregation: instrument x dimension, max over relevant provisions per axis; score = sum / 9.
    With `general` (instrument -> general_enforcement), the law-level backstop is applied here, at aggregation
    (codebook enforcement.law_level_backstop): a cell with strength >= 2 gets at least the law's level. Methods
    that already apply it per provision get the same table (max of max)."""
    d = df[df.relevant].assign(instrument_id=lambda x: x.provision_id.map(instrument_of))
    agg = d.groupby(["instrument_id", "dimension"])[["strength", "breadth", "enforcement"]].max()
    if general:
        law = agg.index.get_level_values("instrument_id").map(lambda i: general.get(i, 0)).to_numpy()
        agg["enforcement"] = np.where(agg.strength >= 2, np.maximum(agg.enforcement, law), agg.enforcement)
    agg["score"] = agg.sum(1) / 9
    return agg


def v8_orderings(agg: pd.DataFrame, dims: list[str]) -> pd.DataFrame:
    """Return one row per expected ordering and level (score or axis): is first >= second?

    Adds Korea >= Japan on enforcement for each dimension where both laws have relevant provisions."""
    get = lambda i, d, c: float(agg[c].get((i, d), 0.0))  # noqa: E731  no relevant provision -> 0
    rows = []
    for first, second, dim in ORDERINGS:
        for c in ("score", "strength", "breadth", "enforcement"):
            rows.append({"first": first, "second": second, "dimension": dim, "level": c,
                         "first_value": get(first, dim, c), "second_value": get(second, dim, c),
                         "respected": get(first, dim, c) >= get(second, dim, c)})
    for dim in dims:  # Korea >= Japan on enforcement, where both have relevant provisions
        if ("KR_AIBASIC_2026", dim) in agg.index and ("JP_AIPROMO_2025", dim) in agg.index:
            k, j = get("KR_AIBASIC_2026", dim, "enforcement"), get("JP_AIPROMO_2025", dim, "enforcement")
            rows.append({"first": "KR_AIBASIC_2026", "second": "JP_AIPROMO_2025", "dimension": dim,
                         "level": "enforcement", "first_value": k, "second_value": j, "respected": k >= j})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
class Report:
    """Rows of validation_summary.csv, in the order the checks add them."""

    def __init__(self, method: str):
        """Start an empty report for `method`."""
        self.method, self.rows = method, []

    def add(self, check, metric, value, threshold, passed):
        """Append one result row; passed is None for an information row without a threshold."""
        self.rows.append({"method": self.method, "check": check, "metric": metric, "value": value,
                          "threshold": threshold, "pass": passed})


def check_v1(S: pd.DataFrame, prov: pd.DataFrame, rep: Report) -> pd.DataFrame:
    """V1 format: every row valid, no provision x dimension missing. Returns the valid rows."""
    valid = v1_valid(S, set(zip(prov.provision_id, prov.dimension)))
    missing = len(set(zip(prov.provision_id, prov.dimension)) - set(zip(S.provision_id, S.dimension)))
    rep.add("V1", "share of valid rows", round(valid.mean(), 4), "100 %", bool(valid.all()) and missing == 0)
    rep.add("V1", "provision x dimension rows missing", missing, "0", missing == 0)
    return S[valid]


def check_v2(S: pd.DataFrame, texts: dict, out: Path, rep: Report) -> pd.DataFrame:
    """V2 evidence: scores > 0 need a substring of the provision. Returns S with invalid axes set to 0."""
    ev = v2_evidence(S, texts)
    ev.to_csv(out / "v2_evidence.csv", index=False)
    fail = 1 - ev.valid.mean() if len(ev) else 0.0
    rep.add("V2", "share of scores > 0 without valid evidence", round(fail, 4), "< 5 %", fail < 0.05)
    return zero_invalid(S, ev)


def check_v3(input_scores: Path, cb: dict, out: Path, rep: Report) -> None:
    """V3 calibration: the codebook's worked examples."""
    cal = read(input_scores / "scores_calibration.csv")
    n_ok, d3 = v3_calibration(cal, cb)
    d3.to_csv(out / "v3_calibration.csv", index=False)
    rep.add("V3", "axis scores equal to the worked examples (of 24)", n_ok, ">= 20", n_ok >= 20)


def check_v5(S: pd.DataFrame, rerun_scores: list[Path], rep: Report) -> None:
    """V5 stability: Krippendorff alpha per axis against each rerun or variant."""
    if not rerun_scores:
        rep.add("V5", "alpha (no rerun given)", "", ">= 0.80", None)
        return
    for p in rerun_scores:
        R = read(p).set_index(["provision_id", "dimension"])
        base = S.set_index(["provision_id", "dimension"])
        common = base.index.intersection(R.index)
        for axis in ("strength", "breadth", "enforcement"):
            a = alpha(base.loc[common, axis].to_numpy(), R.loc[common, axis].to_numpy())
            rep.add("V5", f"alpha {axis} vs {p.parent.name}/{p.name}", round(a, 4), ">= 0.80", a >= 0.80)


def check_v7(S: pd.DataFrame, inputs: Path, input_scores: Path, out: Path, rep: Report) -> pd.DataFrame:
    """V7 counterfactual edits (V2 rule applied to the counterfactual scores too). Returns the table per edit."""
    log = pd.read_csv(inputs / "counterfactuals_log.csv", keep_default_na=False)
    cf_prov = pd.read_csv(inputs / "counterfactuals.csv", keep_default_na=False)
    CF = read(input_scores / "scores_counterfactuals.csv")
    CF = zero_invalid(CF, v2_evidence(CF, dict(zip(cf_prov.provision_id, cf_prov.text_en))))
    d7 = v7_counterfactuals(log, S, CF)
    d7.to_csv(out / "v7_counterfactuals.csv", index=False)
    t = d7[d7.status == "tested"]
    per_cf = d7.groupby("cf_id").apply(lambda g: pd.Series({
        "edited": len(g), "not_relevant_before": int((g.status == "not relevant before").sum()),
        "floor_ceiling": int((g.status == "floor/ceiling").sum()), "tested": int((g.status == "tested").sum()),
        "right": g[g.status == "tested"].right.mean(), "unchanged": g[g.status == "tested"].unchanged.mean(),
        "wrong": g[g.status == "tested"].wrong.mean(), "mean_delta": g[g.status == "tested"].delta.mean(),
        "specificity": g[g.status == "tested"].specific.mean()}), include_groups=False).round(3)
    per_cf.to_csv(out / "v7_per_transform.csv")
    r_all, s_all = (t.right.mean(), t.specific.mean()) if len(t) else (np.nan, np.nan)
    rep.add("V7", f"share right (all tested edits, n={len(t)})", round(r_all, 4), ">= 80 %", r_all >= 0.8)
    rep.add("V7", f"specificity (all tested edits, n={len(t)})", round(s_all, 4), ">= 80 %", s_all >= 0.8)
    return per_cf


def check_v8(S: pd.DataFrame, instrument_of: dict, cb: dict, out: Path, rep: Report) -> None:
    """V8 expected orderings of the aggregated scores (law level applied at aggregation)."""
    agg = aggregate(S, instrument_of, {i["id"]: int(i["general_enforcement"]) for i in cb["instruments"]})
    agg.to_csv(out / "v8_aggregated.csv")
    d8 = v8_orderings(agg, [d["id"] for d in cb["dimensions"]])
    d8.to_csv(out / "v8_orderings.csv", index=False)
    for lvl, g in d8.groupby("level"):
        rep.add("V8", f"share of pairs respected ({lvl}, n={len(g)})", round(g.respected.mean(), 4), ">= 80 %",
                g.respected.mean() >= 0.8)


def check_v9(S: pd.DataFrame, instrument_of: dict, input_scores: Path, rep: Report) -> None:
    """V9 controls: non-binding reports stay weak, irrelevant provisions are judged not relevant."""
    ctrl = S[S.provision_id.map(instrument_of).isin(CONTROL_TEXTS)]
    share = (ctrl.strength <= 1).mean()
    rep.add("V9", f"AI Safety Reports: share strength <= 1 (n={len(ctrl)})", round(share, 4), ">= 90 %", share >= 0.9)
    irr = read(input_scores / "scores_controls_irrelevant.csv")
    share = (~irr.relevant).mean()
    rep.add("V9", f"irrelevant provisions judged not relevant (n={len(irr)})", round(share, 4), ">= 90 %", share >= 0.9)


def check_v11(S: pd.DataFrame, rep: Report) -> None:
    """V11 no collapse: no level holds more than 80 % of the rows on an axis."""
    for axis in ("strength", "breadth", "enforcement"):
        top = S[axis].value_counts(normalize=True)
        rep.add("V11", f"most frequent {axis} level (all rows) = {int(top.index[0])}", round(top.iloc[0], 4),
                "<= 80 %", top.iloc[0] <= 0.8)
        topr = S[S.relevant][axis].value_counts(normalize=True)
        rep.add("V11", f"most frequent {axis} level (relevant rows, info) = {int(topr.index[0])}",
                round(topr.iloc[0], 4), "info", None)


def main():
    """Parse the arguments, run the checks in protocol order and write validation_summary.csv (never overwritten)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--provisions", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True, help="folder of make_validation_inputs.py")
    ap.add_argument("--input-scores", type=Path, required=True, help="method scores on the validation inputs")
    ap.add_argument("--rerun-scores", type=Path, nargs="*", default=[], help="V5 variants (same provisions)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    summary_path = args.out / "validation_summary.csv"
    if summary_path.exists():
        sys.exit(f"{summary_path} exists: not overwritten (choose a new folder)")
    args.out.mkdir(parents=True, exist_ok=True)

    cb = load_codebook()
    prov = pd.read_csv(args.provisions, keep_default_na=False)
    texts = dict(zip(prov.provision_id, prov.text_en))
    instrument_of = dict(zip(prov.provision_id, prov.instrument_id))
    rep = Report(args.method)

    S = check_v1(read(args.scores), prov, rep)
    S = check_v2(S, texts, args.out, rep)
    check_v3(args.input_scores, cb, args.out, rep)
    check_v5(S, args.rerun_scores, rep)
    per_cf = check_v7(S, args.inputs, args.input_scores, args.out, rep)
    check_v8(S, instrument_of, cb, args.out, rep)
    check_v9(S, instrument_of, args.input_scores, rep)
    check_v11(S, rep)

    out = pd.DataFrame(rep.rows)
    out.to_csv(summary_path, index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(out[["check", "metric", "value", "threshold", "pass"]].to_string(index=False))
        print("\nV7 per transformation:\n" + per_cf.to_string())
    print(f"-> {args.out}")

if __name__ == "__main__":
    main()
