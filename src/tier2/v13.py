"""V13 expert spot-check: compare the expert's answers on the 35-item sample with method scores.

Used by scripts/tier2/v13_compare.py (the six frozen methods) and scripts/tier2/v13_variants.py (variants).
Conventions (fixed before looking at the method scores): expert relevance yes / no against each method's
`relevant`; on the axes, a row judged not relevant has 0 on every axis (as V1); items 12 and 13 are left out of
the axis comparisons (inconsistent answers); LLM majority = value given by at least 2 of qwen, llama, mistral.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "results/tier2/final/v13_sample"
METHODS = ["rules", "nli", "qwen", "llama", "mistral", "m3"]
LLMS = ["qwen", "llama", "mistral"]
AXES = ["strength", "breadth", "enforcement"]
EXCLUDED_FROM_AXES = {12: "expert 'no' but scores given", 13: "expert 'yes' but no scores"}
SHEET_COLUMNS = {"relevant (yes/no)": "expert_relevant", "strength 0-3": "expert_strength",
                 "breadth 0-3": "expert_breadth", "enforcement 0-3": "expert_enforcement", "comment": "expert_comment"}
# key columns that hold law text: never written to the outputs
TEXT_COLUMNS = ["rules_evidence_strength", "text_original"]


def load(sheet: Path, key: Path) -> pd.DataFrame:
    """One row per item: the key (ids, stratum, method scores) and the expert's answers."""
    s = pd.read_excel(sheet, sheet_name="Provisions").rename(columns=SHEET_COLUMNS)
    k = pd.read_csv(key).drop(columns=TEXT_COLUMNS, errors="ignore")   # law text: never needed, may be absent
    d = k.merge(s[["item", *SHEET_COLUMNS.values()]], on="item", validate="one_to_one")
    assert len(d) == len(k) == len(s), "sheet and key do not have the same items"
    d["expert_relevant"] = d.expert_relevant.astype(str).str.strip().str.lower().map({"yes": True, "no": False})
    assert d.expert_relevant.notna().all(), "an expert relevance answer is not yes / no"
    d["axes_used"] = ~d.item.isin(EXCLUDED_FROM_AXES)
    d["excluded_reason"] = d.item.map(EXCLUDED_FROM_AXES).fillna("")
    for ax in AXES:  # V1 convention: not relevant -> 0 (only where the axes are used)
        d[f"expert_{ax}"] = np.where(d.expert_relevant, d[f"expert_{ax}"], 0).astype(float)
        d.loc[~d.axes_used, f"expert_{ax}"] = np.nan
    return d


def expert_sample() -> pd.DataFrame | None:
    """The 35 expert items with the LLM majority, or None when the sheet or its key is not here (both are in
    results/tier2/final/v13_sample/; the key is rebuilt by scripts/tier2/make_v13_key.py): callers then leave their V13
    columns empty and compute everything else."""
    sheet, key = SAMPLE / "v13_sheet_v2_codified.xlsx", SAMPLE / "v13_key.csv"
    if not (sheet.exists() and key.exists()):
        print(f"V13 skipped: {sheet.relative_to(REPO)} or its key is not here")
        return None
    return llm_majority(load(sheet, key))


def llm_majority(d: pd.DataFrame) -> pd.DataFrame:
    """Majority of the three LLMs per axis (value given by at least 2 of them), NaN when they all differ."""
    for ax in AXES:
        v = d[[f"{m}_{ax}" for m in LLMS]].to_numpy()
        d[f"majority_{ax}"] = [next((x for x in row if (row == x).sum() >= 2), np.nan) for row in v]
    return d


def axis_stats(diff: pd.Series) -> dict:
    """n, exact agreement, agreement within one level, mean signed difference (method - expert)."""
    diff = diff.dropna()
    if diff.empty:
        return {"n": 0, "exact": np.nan, "within_1": np.nan, "mean_diff": np.nan}
    return {"n": len(diff), "exact": (diff == 0).mean(), "within_1": (diff.abs() <= 1).mean(),
            "mean_diff": diff.mean()}


def relevance_row(d: pd.DataFrame, m: str) -> dict:
    """Agreement of one method with the expert on relevance."""
    e, r = d.expert_relevant, d[f"{m}_relevant"].astype(bool)
    kappa = cohen_kappa_score(e, r) if e.nunique() > 1 and r.nunique() > 1 else np.nan
    return {"method": m, "n": len(d), "expert_yes": int(e.sum()), "method_yes": int(r.sum()),
            "agreement": (e == r).mean(), "cohen_kappa": kappa,
            "precision": (e & r).sum() / r.sum() if r.sum() else np.nan,
            "recall": (e & r).sum() / e.sum() if e.sum() else np.nan}


def method_row(d: pd.DataFrame, m: str) -> dict:
    """Relevance, then each axis on (a) rows both judge relevant and (b) all rows (0 if not relevant)."""
    row = relevance_row(d, m)
    used = d[d.axes_used]
    both = used[used.expert_relevant & used[f"{m}_relevant"].astype(bool)]
    for ax in AXES:
        for view, sub in (("both_relevant", both), ("all_rows", used)):
            st = axis_stats(sub[f"{m}_{ax}"] - sub[f"expert_{ax}"])
            row.update({f"{ax}_{view}_{k}": v for k, v in st.items()})
    return row


def agreement(d: pd.DataFrame) -> pd.DataFrame:
    """method_row for each of the six methods."""
    return pd.DataFrame([method_row(d, m) for m in METHODS])


def with_scores(d: pd.DataFrame, scores: pd.DataFrame, m: str) -> pd.DataFrame:
    """Replace the `m` columns of the item table by the scores of another file (looked up by provision x dimension)."""
    s = scores[["provision_id", "dimension", "relevant", *AXES]].copy()
    s["relevant"] = s.relevant.astype(str).str.strip().str.lower().eq("true")
    s = s.rename(columns={c: f"{m}_{c}" for c in ["relevant", *AXES]})
    out = d.drop(columns=[c for c in s.columns if c.startswith(f"{m}_")], errors="ignore")
    out = out.merge(s.astype({f"{m}_{a}": int for a in AXES}), on=["provision_id", "dimension"], how="left",
                    validate="one_to_one")
    assert out[f"{m}_relevant"].notna().all(), f"{m}: an item has no score"
    return out


def by_stratum(d: pd.DataFrame) -> pd.DataFrame:
    """Per stratum x method: expert relevance, method relevance, agreement, exact match on each axis (all rows)."""
    rows = []
    for stratum, sub in d.groupby("stratum"):
        for m in METHODS:
            rows.append(stratum_row(stratum, sub, m))
    return pd.DataFrame(rows)


def stratum_row(stratum: str, sub: pd.DataFrame, m: str) -> dict:
    """One stratum x method row of by_stratum."""
    row = {"stratum": stratum, "method": m, "n": len(sub), "expert_yes": int(sub.expert_relevant.sum()),
           "method_yes": int(sub[f"{m}_relevant"].sum()),
           "relevance_agreement": (sub.expert_relevant == sub[f"{m}_relevant"]).mean()}
    used = sub[sub.axes_used]
    for ax in AXES:
        row[f"{ax}_exact"] = axis_stats(used[f"{m}_{ax}"] - used[f"expert_{ax}"])["exact"]
    return row


def disagreement_axis(d: pd.DataFrame) -> pd.DataFrame:
    """Stratum E: on the axis where the rules and the LLM majority differ by >= 2, who is closer to the expert."""
    e = d[(d.stratum == "E_disagreement") & d.axes_used].copy()
    rows = []
    for _, r in e.iterrows():
        axes = ["breadth"] if r.e_gap_axis == "breadth" else ["strength", "enforcement"]
        for ax in axes:
            if pd.isna(r[f"majority_{ax}"]) or abs(r[f"rules_{ax}"] - r[f"majority_{ax}"]) < 2:
                continue  # only the axis with the gap that put the row in the stratum
            gap_rules, gap_llm = abs(r[f"rules_{ax}"] - r[f"expert_{ax}"]), abs(r[f"majority_{ax}"] - r[f"expert_{ax}"])
            rows.append({"item": r["item"], "axis": ax, "expert": r[f"expert_{ax}"], "rules": r[f"rules_{ax}"],
                         "llm_majority": r[f"majority_{ax}"], "closer": "rules" if gap_rules < gap_llm else
                         "llm_majority" if gap_llm < gap_rules else "tie"})
    return pd.DataFrame(rows)


def items_table(d: pd.DataFrame) -> pd.DataFrame:
    """Item-level table without any law text: ids, stratum, expert answers, method scores, LLM majority."""
    first = ["item", "provision_id", "instrument_id", "jurisdiction", "dimension", "stratum", "e_gap_axis",
             "language", "axes_used", "excluded_reason", "expert_relevant", *[f"expert_{a}" for a in AXES],
             "expert_comment"]
    return d[first + [c for c in d.columns if c not in first and c != "source_file"]]
