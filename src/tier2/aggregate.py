"""Tier 2: aggregate a method's provision scores into the index per jurisdiction, and compare the methods.

Written by person C. Covers the aggregation into the index per jurisdiction, index sensitivity (V12), agreement
between methods (V6, Krippendorff ordinal alpha) and the list of large disagreements. Follows the codebook
(aggregation) and the validation protocol (V6, V12). Method-agnostic: reads score files in the shared format
(format_check.SCORE_COLUMNS), so it works for rules, nli, qwen, llama, mistral and ws.

Aggregation (codebook):
  instrument x dimension   max per axis over the relevant provisions (0 if none)
  score                    (strength + breadth + enforcement) / 9
  jurisdiction x dimension max over its instruments of score x binding weight
                           (binding 1, proposal 0.5, soft 0.5, not normative 0)
  index                    mean over the 11 dimensions; Italy is reported national-only and Italy+EU
V12 variants: strength x2, mean over provisions, soft weight 0.25 / 1, Italy with EU (pass if Spearman >= 0.8).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

LLMS = ["qwen", "llama", "mistral"]


def read(path) -> pd.DataFrame:
    """Read a CSV file with empty cells kept as "" (not NaN)."""
    return pd.read_csv(path, keep_default_na=False)


def as_bool(s: pd.Series) -> pd.Series:
    """Return True where the value is True or the text "true" (any case), False elsewhere."""
    return s.astype(str).str.lower().eq("true")


def aligned(prov: pd.DataFrame, scores: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Every method's scores in the row order of provisions.csv (one row per provision x dimension)."""
    keys = prov[["provision_id", "dimension"]]
    out = {}
    for m, df in scores.items():
        a = keys.merge(df, on=["provision_id", "dimension"], how="left", validate="one_to_one")
        assert a.method.ne("").all() and a.method.notna().all(), f"{m}: rows missing"
        for c in ("strength", "breadth", "enforcement", "enforcement_text"):
            a[c] = a[c].astype(int)
        a["relevant"] = as_bool(a.relevant)
        out[m] = a
    return out


# ----------------------------------------------------------------------------------------- aggregation
BINDING_WEIGHT = {"binding": 1.0, "proposal": 0.5, "soft": 0.5, "not normative": 0.0}
RANKED = ["EU", "US", "US-Texas", "Brazil", "Italy", "China", "Japan", "Korea"]


def instrument_scores(df: pd.DataFrame, prov: pd.DataFrame, dims: list[str], over: str = "max") -> pd.DataFrame:
    """Instrument x dimension: max (or mean) per axis over relevant provisions; 0 if none relevant."""
    d = df.merge(prov[["provision_id", "dimension", "instrument_id"]], on=["provision_id", "dimension"])
    rel = d[as_bool(d.relevant)]
    agg = rel.groupby(["instrument_id", "dimension"]).agg(
        strength=("strength", over), breadth=("breadth", over), enforcement=("enforcement", over),
        n_provisions=("provision_id", "size"), mean_strength=("strength", "mean"))
    full = pd.MultiIndex.from_product([sorted(prov.instrument_id.unique()), dims], names=["instrument_id", "dimension"])
    return agg.reindex(full).fillna({"strength": 0, "breadth": 0, "enforcement": 0, "n_provisions": 0}).reset_index()


def jurisdiction_scores(inst: pd.DataFrame, instruments: dict, w_axes=(1, 1, 1), soft_weight: float = 0.5,
                        italy_with_eu: bool = False) -> pd.DataFrame:
    """Return the jurisdiction x dimension table: the best weighted instrument score and that instrument's row.

    w_axes: weights of (strength, breadth, enforcement) in the score. soft_weight: weight of soft and proposal
    instruments. italy_with_eu: the EU instruments also count for Italy."""
    ws, wb, we = w_axes
    t = inst.copy()
    # codebook law_level_backstop, applied at aggregation (changelog 2026-12-11): a cell with a binding duty
    # (strength >= 2) gets at least the instrument's general enforcement. Identical for scores that already
    # applied it per provision (max of max), as in scripts/tier2/index_and_stri.py.
    law = t.instrument_id.map(lambda i: int(instruments[i]["general_enforcement"]))
    t["enforcement"] = np.where(t.strength >= 2, np.maximum(t.enforcement, law), t.enforcement)
    t["score"] = (ws * t.strength + wb * t.breadth + we * t.enforcement) / (3 * (ws + wb + we))
    weight = {**BINDING_WEIGHT, "soft": soft_weight, "proposal": soft_weight}  # proposals follow the soft weight
    t["jurisdiction"] = t.instrument_id.map(lambda i: instruments[i]["jurisdiction"])
    t["weight"] = t.instrument_id.map(lambda i: weight[instruments[i]["binding"]])
    t["weighted"] = t.score * t.weight
    if italy_with_eu:
        t = pd.concat([t, t[t.jurisdiction == "EU"].assign(jurisdiction="Italy")])
    # ties (same weighted score) go to the first instrument id, so that the per-axis columns are reproducible
    best = (t.sort_values(["weighted", "instrument_id"], ascending=[False, True], kind="mergesort")
            .groupby(["jurisdiction", "dimension"]).head(1))
    return best.rename(columns={"weighted": "score_weighted"}).sort_values(["jurisdiction", "dimension"])


def results_table(df, prov, instruments, dims, method) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the jurisdiction x dimension results (Italy national-only and Italy+EU) and the index per jurisdiction.

    The index is the mean score over the dimensions; only the 8 jurisdictions of RANKED get a rank."""
    inst = instrument_scores(df, prov, dims)
    j = jurisdiction_scores(inst, instruments)
    j_it = jurisdiction_scores(inst, instruments, italy_with_eu=True)
    j_it = j_it[j_it.jurisdiction == "Italy"].assign(jurisdiction="Italy+EU")
    res = pd.concat([j, j_it])
    res = res.assign(method=method, score=res.score_weighted.round(3))[
        ["jurisdiction", "dimension", "strength", "breadth", "enforcement", "score", "n_provisions", "instrument_id", "method"]]
    index = res.groupby("jurisdiction").agg(index=("score", "mean"), strength=("strength", "mean"),
                                             breadth=("breadth", "mean"), enforcement=("enforcement", "mean")).round(3)
    index["rank"] = index.loc[index.index.isin(RANKED), "index"].rank(ascending=False, method="min")
    return res, index.sort_values("index", ascending=False).assign(method=method)


def v12_sensitivity(df, prov, instruments, dims, method) -> pd.DataFrame:
    """Ranking of the 8 jurisdictions under the alternative choices of the protocol vs the main ranking."""
    from scipy.stats import spearmanr

    def ranking(inst, **kw):
        """Return the mean weighted score of each RANKED jurisdiction under the choices `kw`."""
        j = jurisdiction_scores(inst, instruments, **kw)
        return j[j.jurisdiction.isin(RANKED)].groupby("jurisdiction").score_weighted.mean().reindex(RANKED)

    inst_max, inst_mean = instrument_scores(df, prov, dims), instrument_scores(df, prov, dims, over="mean")
    main = ranking(inst_max)
    variants = {"strength x2": ranking(inst_max, w_axes=(2, 1, 1)), "mean over provisions": ranking(inst_mean),
                "soft weight 0.25": ranking(inst_max, soft_weight=0.25), "soft weight 1": ranking(inst_max, soft_weight=1.0),
                "Italy with EU": ranking(inst_max, italy_with_eu=True)}
    rows = []
    r0 = main.rank(ascending=False, method="min")
    for name, v in variants.items():
        rho = spearmanr(main, v).statistic
        moved = (v.rank(ascending=False, method="min") - r0).abs()
        rows.append({"method": method, "variant": name, "spearman_rho": round(float(rho), 3), "pass (>=0.8)": rho >= 0.8,
                     "moved_more_than_2": ", ".join(moved[moved > 2].index)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- agreement (V6)
def alpha_ordinal(M: np.ndarray) -> float:
    """Return Krippendorff's ordinal alpha of a methods x rows matrix (NaN if every value is the same)."""
    import krippendorff
    M = M.astype(float)
    if np.nanstd(M) == 0:
        return np.nan
    return float(krippendorff.alpha(reliability_data=M, level_of_measurement="ordinal"))


def agreement(S: dict[str, pd.DataFrame], rows: np.ndarray, label: str) -> pd.DataFrame:
    """Krippendorff ordinal alpha per axis: all methods, the LLMs, and every pair."""
    out = []
    methods = list(S)
    groups = {"all methods": methods, "LLMs": [m for m in LLMS if m in S]}
    groups.update({f"{a} vs {b}": [a, b] for a, b in itertools.combinations(methods, 2)})
    for axis in ("strength", "breadth", "enforcement"):
        for g, ms in groups.items():
            if len(ms) < 2:
                continue
            M = np.vstack([S[m][axis].to_numpy()[rows] for m in ms])
            a = alpha_ordinal(M)
            out.append({"rows": label, "axis": axis, "group": g, "n_methods": len(ms), "alpha": round(a, 3),
                        "pass (>=0.67)": a >= 0.67 if a == a else False})
    return pd.DataFrame(out)


def disagreements(S: dict[str, pd.DataFrame], prov: pd.DataFrame, gap: int = 2) -> pd.DataFrame:
    """List the rows and axes where the highest and lowest method scores differ by at least `gap` levels."""
    rows = []
    for axis in ("strength", "breadth", "enforcement"):
        M = pd.DataFrame({m: S[m][axis].to_numpy() for m in S})
        spread = M.max(1) - M.min(1)
        for i in np.where(spread >= gap)[0]:
            rows.append({"provision_id": prov.provision_id.iloc[i], "dimension": prov.dimension.iloc[i], "axis": axis,
                         "spread": int(spread.iloc[i]), **{m: int(M[m].iloc[i]) for m in S},
                         "text_en": prov.text_en.iloc[i][:300]})
    return pd.DataFrame(rows)
