"""V7 counts per edit (task A2; facts.md section j, Angelo's request): rows and words edited, and how scores moved.

For each method and each counterfactual edit CF1-CF9: how many rows and words were edited, how many rows were
tested, and how the scores moved (on the target axis, on the other axes, and as before -> after transitions).
The words replaced are recounted on the text before the edit with the patterns of src/tier2/counterfactuals.py
and checked against n_replaced of the log.

    PYTHONPATH=src python scripts/tier2/v7_counts.py [--out results/tier2/supplementary/v7_counts] [--methods ...]

Inputs (TEST side of split_v1):
- data/processed/tier2/split_v1/test/validation_inputs/counterfactuals_log.csv: one row per edited
  provision x dimension, built by scripts/tier2/make_validation_inputs.py with src/tier2/counterfactuals.py;
- results/tier2/method_runs/<folder>/validation_report/v7_counterfactuals.csv and v7_per_transform.csv (validate.py);
- results/tier2/method_runs/<folder>/validation/scores_counterfactuals.csv vs the method's scores file (other axes).
Output: <out>/v7_counts_<method>.csv. Refuses an existing --out. No model, no random choice (no seed).
Every row is checked against v7_per_transform.csv (column matches_v7_per_transform).

Inputs:  the files listed above (methods: rules, qwen, nli, llama_try5, mistral, m3 = ws_validation)
Outputs: <out>/v7_counts_<method>.csv (default <out> = results/tier2/supplementary/v7_counts)
Seed:    not random
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from tier2.counterfactuals import AXES, TRANSFORMS

REPO = Path(__file__).resolve().parents[2]
LOG = REPO / "data/processed/tier2/split_v1/test/validation_inputs/counterfactuals_log.csv"
RESULTS = REPO / "results/tier2/method_runs"  # the method runs (scores as produced); final v3 scores: results/tier2/final/
# method -> (results folder, scores file name inside it)
METHODS = {
    "rules": ("rules", "scores_rules.csv"),
    "qwen": ("qwen", "scores_qwen.csv"),
    "nli": ("nli", "scores_nli.csv"),
    "llama_try5": ("llama_try5", "scores_llama.csv"),
    "mistral": ("mistral", "scores_mistral.csv"),
    "m3": ("ws_validation", "scores_ws.csv"),
}
DEFAULT = ["rules", "qwen", "nli", "llama_try5", "mistral", "m3"]
EDIT = {"CF1": "shall / must -> should", "CF2": "shall / must -> may (shall not -> may choose not to)",
        "CF3": "should -> shall", "CF4": "deadline or number removed",
        "CF5": "', where appropriate,' after the 1st modal",
        "CF6": "'AI systems' -> 'AI systems used in healthcare'", "CF7": "'high-risk AI systems' -> 'AI systems'",
        "CF8": "fine / penalty sentence(s) deleted", "CF9": "fine sentence(s) -> 'The authority may request information.'"}


def count(pattern: str, text: str, flags=re.I) -> int:
    """Number of matches of `pattern` in `text`."""
    return len(re.findall(pattern, text, flags))


def words_replaced(cf_id: str, text: str, n_replaced) -> dict:
    """Words the edit replaced, counted on the text BEFORE the edit with the patterns of counterfactuals.py."""
    if cf_id == "CF1":
        return {"shall": count(r"\bshall\b", text), "must": count(r"\bmust\b", text)}
    if cf_id == "CF2":  # "shall not" is edited differently from "shall", so it is counted apart
        c = {"shall not": count(r"\bshall not\b", text), "must not": count(r"\bmust not\b", text)}
        return c | {"shall": count(r"\bshall\b", text) - c["shall not"],
                    "must": count(r"\bmust\b", text) - c["must not"]}
    if cf_id == "CF3":
        return {"should": count(r"\bshould\b", text)}
    if cf_id == "CF4":
        return {"deadline or number": int(n_replaced)}
    if cf_id == "CF5":  # one insertion after the first modal that is not a negation
        m = re.search(r"\b(shall|must)\b(?! not)", text, re.I)
        return {f"after {m.group(1).lower()}": 1} if m else {}
    if cf_id == "CF6":  # case-sensitive, as the edit itself
        return {"AI system(s)": count(r"\bAI systems?\b(?! used in healthcare)", text, 0)}
    if cf_id == "CF7":
        return {"high-risk AI system(s)": count(r"\bhigh[- ]risk (AI systems?)\b", text)}
    return {"fine sentence(s)": int(n_replaced)}  # CF8, CF9: whole sentences


def read_log() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The counterfactual log and one column per kind of word replaced (checked against n_replaced)."""
    log = pd.read_csv(LOG, keep_default_na=False)
    words = pd.DataFrame([words_replaced(r.cf_id, r.text_before, r.n_replaced) for r in log.itertuples()])
    words = words.fillna(0).astype(int)
    words.index = log.index
    log["w_total"] = words.sum(axis=1)
    assert (log.w_total == log.n_replaced.astype(int)).all(), "word counts differ from n_replaced"
    return log, words


def other_axes_deltas(folder: Path, scores_name: str, v7: pd.DataFrame) -> dict | None:
    """(row of v7, axis) -> score after - score before, on every axis; None if the method has no validation/."""
    cf_file = folder / "validation/scores_counterfactuals.csv"
    if not cf_file.exists():
        return None
    before = pd.read_csv(folder / scores_name, keep_default_na=False).set_index(["provision_id", "dimension"])
    after = pd.read_csv(cf_file, keep_default_na=False)
    after["cf_id"] = after.provision_id.str.extract(r"__(CF\d+)$")[0]
    after["provision_id"] = after.provision_id.str.replace(r"__CF\d+$", "", regex=True)
    after = after.set_index(["cf_id", "provision_id", "dimension"])
    # look up all v7 rows at once: the scores before and after the edit, in v7's row order
    x0 = before.loc[pd.MultiIndex.from_frame(v7[["provision_id", "dimension"]])]
    x1 = after.loc[pd.MultiIndex.from_frame(v7[["cf_id", "provision_id", "dimension"]])]
    deltas = {}
    for ax in AXES:
        d = x1[ax].astype(int).to_numpy() - x0[ax].astype(int).to_numpy()
        deltas.update({(i, ax): int(x) for i, x in zip(v7.index, d)})
    return deltas


def edit_counts(cf: str, g: pd.DataFrame, lg: pd.DataFrame, words: pd.DataFrame) -> dict:
    """What was edited for one CF: rows, provisions, words replaced (only the kinds that occur)."""
    r = {"cf_id": cf, "edit": EDIT[cf], "target_axis": TRANSFORMS[cf][1], "rows_edited": len(g),
         "provisions_edited": lg.provision_id.nunique(), "words_replaced_total": int(lg.w_total.sum())}
    for k in words.columns:
        s = int(words.loc[lg.index, k].sum())
        if s:
            r[f"words_{k}"] = s
    return r


def score_moves(g: pd.DataFrame) -> dict:
    """Exclusions and, over the TESTED rows, means and shares of the target-axis move."""
    t = g[g.status == "tested"]
    stat = lambda s: round(s.mean(), 3) if len(t) else None  # noqa: E731  no tested row -> empty cell
    return {"not_relevant_before": int((g.status == "not relevant before").sum()),
            "floor_ceiling": int((g.status == "floor/ceiling").sum()), "tested": len(t),
            "mean_before": stat(t.before), "mean_after": stat(t.after), "mean_delta": stat(t.delta),
            "share_right": stat(t.right), "share_unchanged": stat(t.unchanged), "share_wrong": stat(t.wrong),
            "specificity": stat(t.specific)}


def other_axes(t: pd.DataFrame, axis: str, deltas: dict) -> dict:
    """On the tested rows, how many moved up / down on the axes the edit should NOT change."""
    r = {}
    for ax in AXES:
        if ax == axis:
            continue
        d = pd.Series([deltas[(i, ax)] for i in t.index], dtype=float)
        r[f"other_{ax}_up"] = int((d > 0).sum())
        r[f"other_{ax}_down"] = int((d < 0).sum())
        r[f"other_{ax}_mean_delta"] = round(d.mean(), 3) if len(d) else None
    return r


def transitions(t: pd.DataFrame) -> dict:
    """T<before><after>: number of tested rows that went from `before` to `after` on the target axis."""
    return {f"T{x}{y}": int(((t.before == x) & (t.after == y)).sum()) for x in range(4) for y in range(4)}


def matches(r: dict, p: pd.Series) -> bool:
    """True if shares, tested and excluded counts equal the row of v7_per_transform.csv (written to 3 decimals)."""
    shares = (("right", "share_right"), ("unchanged", "share_unchanged"), ("wrong", "share_wrong"),
              ("specificity", "specificity"))
    return (all(abs(float(p[k1]) - (r[k2] or 0)) < 0.0015 for k1, k2 in shares)
            and int(float(p.tested)) == r["tested"]
            and int(float(p.not_relevant_before)) == r["not_relevant_before"]
            and int(float(p.floor_ceiling)) == r["floor_ceiling"])


def method_table(method: str, log: pd.DataFrame, words: pd.DataFrame) -> pd.DataFrame:
    """One row per CF for one method."""
    folder, scores_name = METHODS[method]
    folder = RESULTS / folder
    v7 = pd.read_csv(folder / "validation_report/v7_counterfactuals.csv", keep_default_na=False)
    per_cf = pd.read_csv(folder / "validation_report/v7_per_transform.csv", keep_default_na=False)
    for c in ("right", "unchanged", "wrong", "specific"):
        v7[c] = v7[c].astype(str) == "True"
    assert len(v7) == len(log), (method, len(v7), len(log))
    deltas = other_axes_deltas(folder, scores_name, v7)
    rows = []
    for cf in sorted(v7.cf_id.unique(), key=lambda s: int(s[2:])):
        g, lg = v7[v7.cf_id == cf], log[log.cf_id == cf]
        t = g[g.status == "tested"]
        r = {"method": method} | edit_counts(cf, g, lg, words) | score_moves(g)
        if deltas is not None:
            r |= other_axes(t, TRANSFORMS[cf][1], deltas)
        r |= transitions(t)
        r["matches_v7_per_transform"] = matches(r, per_cf[per_cf.cf_id == cf].iloc[0])
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    """Write v7_counts_<method>.csv for each method and print the check against v7_per_transform.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/tier2/supplementary/v7_counts")
    ap.add_argument("--methods", nargs="*", default=DEFAULT, choices=list(METHODS))
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (choose another --out)")
    log, words = read_log()
    tables = {m: method_table(m, log, words) for m in a.methods}
    a.out.mkdir(parents=True)
    for m, df in tables.items():
        df.to_csv(a.out / f"v7_counts_{m}.csv", index=False)
    ok = {m: (int(df.matches_v7_per_transform.sum()), len(df)) for m, df in tables.items()}
    for m, (n, tot) in ok.items():
        print(f"{m}: {n}/{tot} edits match v7_per_transform.csv")
    print(f"total: {sum(n for n, _ in ok.values())}/{sum(t for _, t in ok.values())} -> {a.out}")


if __name__ == "__main__":
    main()
