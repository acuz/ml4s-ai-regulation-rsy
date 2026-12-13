"""Tier 2, M3: weak supervision, which turns the other methods' scores and the codebook lexicons into labels.

Codebook section: labeling_functions. No human label is used.

  labeling functions  LF_rules, LF_nli (abstain when their confidence is low), LF_llm_majority (>= 2 LLMs agree),
                      lexicon LFs: LF_prohibition -> strength 3, LF_soft -> 1, LF_definition -> 0,
                      LF_highrisk -> breadth 2, LF_fine -> enforcement 3
  label model         Snorkel LabelModel per target (relevant, strength, breadth, enforcement_text);
                      majority vote if Snorkel is not installed
  ws scores           = label-model output (v2). A logistic regression on provision embeddings (bge-m3) +
                      dimension one-hot is trained on 80 % of each instrument's provisions; it only fills rows
                      where every LF abstains and is reported on the 20 % held out (end_vs_label.csv)
  enforcement         law-level backstop of the codebook after the text level
  evidence            borrowed from the first method (llama, qwen, mistral, rules, nli) whose evidence is a
                      substring of the provision and that gave the same level (if none, from the first method
                      with a valid evidence and any level > 0, marked "~" in the notes)

Outputs (in the folder given to run_m3): scores_ws.csv, votes_<target>.csv, lf_summary.csv, end_vs_label.csv.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from tier2.aggregate import LLMS
from tier2.format_check import SCORE_COLUMNS
from tier2.scoring_version import law_level_per_provision

EVIDENCE_ORDER = ["llama", "qwen", "mistral", "rules", "nli"]     # where M3 borrows a cited sentence from
EVIDENCE_OF = {"strength": "evidence_strength", "breadth": "evidence_breadth", "enforcement_text": "evidence_enforcement"}
LABEL_AXES = ["strength", "breadth", "enforcement_text"]          # M3 learns the text level; law backstop after
ABSTAIN = -1


# ----------------------------------------------------------------------------------------- M3: votes
def term_regex(terms: list[str]) -> re.Pattern:
    """Return a whole-word regex that matches any of `terms`, lowercased (to use on lowercased text).

    Longer terms come first, so that a multi-word term wins over a shorter term it contains."""
    return re.compile(r"\b(?:" + "|".join(re.escape(t.lower()) for t in sorted(terms, key=len, reverse=True)) + r")\b")


def lf_votes(prov: pd.DataFrame, S: dict[str, pd.DataFrame], lexicons: dict) -> tuple[dict, pd.DataFrame]:
    """Labeling functions of the codebook. Returns {axis: DataFrame of votes (one column per LF)} and the
    relevance votes. A vote is a level 0-3 (relevance 0/1) or -1 = abstain."""
    text = prov.text_en.str.lower()
    has = lambda key: text.str.contains(term_regex(lexicons[key]))  # noqa: E731
    prohibition, soft, strong = has("modal_prohibition"), has("modal_soft"), has("modal_strong")
    fine, category = has("enforcement_fine"), has("scope_category")
    definition = prov.text_en.str.match(r"""^\W*(?:\(?\d+\)?\.?\s*)?['‘"“][^'’"”]{1,80}['’"”]\s+(?:means|shall mean)\b""")
    llms = [m for m in LLMS if m in S]

    def method_vote(m: str, col: str) -> pd.Series:
        """Return the votes of method `m` on column `col`, or ABSTAIN where its confidence is low."""
        v = S[m][col].astype(int) if col != "relevant" else S[m][col].astype(int)
        return v.where(S[m].confidence.ne("low"), ABSTAIN)      # rules and NLI abstain when unsure

    def majority(col: str) -> pd.Series:                         # at least 2 LLMs give the same value
        """Return the value given by at least 2 of the LLMs on column `col`, or ABSTAIN if they all differ."""
        vals = pd.concat([S[m][col].astype(int) for m in llms], axis=1).to_numpy()
        out = []
        for row in vals:
            v, c = np.unique(row, return_counts=True)
            out.append(int(v[c.argmax()]) if c.max() >= 2 else ABSTAIN)
        return pd.Series(out, index=prov.index)

    votes = {}
    for axis in LABEL_AXES:
        V = pd.DataFrame(index=prov.index)
        if "rules" in S:
            V["LF_rules"] = method_vote("rules", axis)
        if "nli" in S:
            V["LF_nli"] = method_vote("nli", axis)
        if len(llms) >= 2:
            V["LF_llm_majority"] = majority(axis)
        if axis == "strength":
            V["LF_prohibition"] = np.where(prohibition, 3, ABSTAIN)
            V["LF_soft"] = np.where(soft & ~strong & ~prohibition, 1, ABSTAIN)
            V["LF_definition"] = np.where(definition, 0, ABSTAIN)
        if axis == "breadth":
            V["LF_highrisk"] = np.where(category, 2, ABSTAIN)
        if axis == "enforcement_text":
            V["LF_fine"] = np.where(fine, 3, ABSTAIN)
        votes[axis] = V.astype(int)
    R = pd.DataFrame(index=prov.index)
    for m in ("rules", "nli"):
        if m in S:
            R[f"LF_{m}"] = method_vote(m, "relevant")
    if len(llms) >= 2:
        R["LF_llm_majority"] = majority("relevant")
    return votes, R.astype(int)


def lf_summary(V: pd.DataFrame, label: np.ndarray, axis: str) -> pd.DataFrame:
    """Coverage, overlap and conflict of each LF (as Snorkel's LFAnalysis) and its agreement with the label."""
    L = V.to_numpy()
    voted = L != ABSTAIN
    rows = []
    for j, name in enumerate(V.columns):
        cov = voted[:, j]
        others = np.delete(voted, j, axis=1)
        other_vals = np.delete(L, j, axis=1)
        overlap = cov & others.any(axis=1)
        conflict = cov & ((other_vals != L[:, [j]]) & others).any(axis=1)
        lab = cov & (label != ABSTAIN)
        rows.append({"axis": axis, "lf": name, "coverage": cov.mean(), "overlap": overlap.mean(),
                     "conflict": conflict.mean(),
                     "agrees_with_label": (L[lab, j] == label[lab]).mean() if lab.any() else np.nan,
                     "votes": int(cov.sum())})
    return pd.DataFrame(rows).round(3)


def label_model(V: pd.DataFrame, cardinality: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, str]:
    """Snorkel LabelModel; majority vote if Snorkel is not installed or fails (codebook).
    Returns labels (-1 if every LF abstains), class probabilities and the model used."""
    L = V.to_numpy()
    try:
        from snorkel.labeling.model import LabelModel
        lm = LabelModel(cardinality=cardinality, verbose=False)
        lm.fit(L, n_epochs=500, seed=seed, log_freq=500, progress_bar=False)
        proba = lm.predict_proba(L)
        lab = proba.argmax(1)
        used = "snorkel"
    except Exception as e:                                       # noqa: BLE001
        print(f"  Snorkel unavailable ({type(e).__name__}: {e}); majority vote instead")
        proba = np.zeros((len(L), cardinality))
        for k in range(cardinality):
            proba[:, k] = (L == k).sum(1)
        tot = proba.sum(1, keepdims=True)
        proba = np.divide(proba, tot, out=np.full_like(proba, 1 / cardinality), where=tot > 0)
        lab = proba.argmax(1)
        used = "majority"
    lab = np.where((L != ABSTAIN).any(1), lab, ABSTAIN)
    return lab, proba, used


# ----------------------------------------------------------------------------------------- M3: end model
def heldout_split(prov: pd.DataFrame, share: float = 0.2, seed: int = 0) -> np.ndarray:
    """True for held-out rows: 20 % of each instrument's provisions (all dimensions of a provision together)."""
    rng = np.random.default_rng(seed)
    held = set()
    for _, g in prov.groupby("instrument_id", sort=True):
        ids = np.array(sorted(g.provision_id.unique()))
        held |= set(rng.permutation(ids)[:int(round(share * len(ids)))])
    return prov.provision_id.isin(held).to_numpy()


def features(emb: np.ndarray, prov: pd.DataFrame) -> np.ndarray:
    """Provision embedding + one-hot of the dimension (relevance and levels depend on the dimension asked)."""
    dims = pd.get_dummies(prov.dimension).to_numpy(float)
    return np.hstack([emb, dims])


def fit_end_model(X, y, train, seed=0):
    """Fit the end model (balanced logistic regression) on the training rows that have a label; return it."""
    from sklearn.linear_model import LogisticRegression
    ok = train & (y != ABSTAIN)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", random_state=seed)
    clf.fit(X[ok], y[ok])
    return clf


def end_vs_label(name, clf, X, y, held) -> dict:
    """Compare the end model with the label-model labels on the held-out rows; return one row of end_vs_label.csv.

    Rows where every LF abstains have no label and are left out. Kappa is NaN if only one class is present."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    ok = held & (y != ABSTAIN)
    p = clf.predict(X[ok])
    kappa = cohen_kappa_score(y[ok], p, weights="quadratic") if len(set(y[ok])) > 1 else np.nan
    return {"target": name, "heldout_rows": int(ok.sum()), "accuracy": round(accuracy_score(y[ok], p), 3),
            "quadratic_kappa": round(float(kappa), 3), "label_classes": {int(k): int(v) for k, v in zip(*np.unique(y[ok], return_counts=True))}}


def valid(evidence: str, text: str) -> bool:
    """Evidence rule of the codebook: a substring of the provision (whitespace, quotes, case normalised)."""
    norm = lambda t: " ".join(str(t).translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})).split()).casefold()  # noqa: E731
    return bool(evidence) and norm(evidence) in norm(text)


def run_m3(prov: pd.DataFrame, S: dict[str, pd.DataFrame], emb: np.ndarray, lexicons: dict,
           general: dict, out: Path, source: str = "label") -> pd.DataFrame:
    """Run M3 end to end, write its output files to `out` and return scores_ws.csv as a DataFrame.

    source="label": ws = Snorkel label-model output; the end model only fills rows where every LF
    abstains and is reported as a diagnostic (end_vs_label.csv). source="end": ws = end-model prediction (v1)."""
    out.mkdir(parents=True, exist_ok=True)
    votes, R = lf_votes(prov, S, lexicons)
    held = heldout_split(prov)
    X = features(emb, prov)
    summaries, reports, pred, conf_p = [], [], {}, {}
    for axis, V, k in [("relevant", R, 2)] + [(a, v, 4) for a, v in votes.items()]:
        lab, proba, used = label_model(V, k)
        summaries.append(lf_summary(V, lab, axis))
        clf = fit_end_model(X, lab, ~held)
        reports.append({**end_vs_label(axis, clf, X, lab, held), "label_model": used, "ws_source": source,
                        "abstain_rows": int((lab == ABSTAIN).sum())})
        if source == "label":
            end_p = clf.predict_proba(X)
            p = np.where(lab != ABSTAIN, lab, clf.classes_[end_p.argmax(1)])
            c = np.where(lab != ABSTAIN, proba.max(1), end_p.max(1))
        else:
            p, c = clf.predict(X), clf.predict_proba(X).max(1)
        pred[axis] = p.astype(bool) if axis == "relevant" else p.astype(int)
        conf_p[axis] = c
        pd.DataFrame(V).assign(label=lab, provision_id=prov.provision_id, dimension=prov.dimension) \
            .to_csv(out / f"votes_{axis}.csv", index=False)
    pd.concat(summaries).to_csv(out / "lf_summary.csv", index=False)
    pd.DataFrame(reports).to_csv(out / "end_vs_label.csv", index=False)

    rows = []
    for i, r in enumerate(prov.itertuples()):
        rel = bool(pred["relevant"][i])
        lv = {a: int(pred[a][i]) if rel else 0 for a in LABEL_AXES}
        e, src = lv["enforcement_text"], "text"
        g = general.get(r.instrument_id, 0)
        if law_level_per_provision() and lv["strength"] >= 2 and e < g:   # law_level_backstop (v2; v3: aggregation)
            e, src = g, "law"
        ev, from_ = {}, []
        for a, col in EVIDENCE_OF.items():
            ev[col] = ""
            if lv[a] > 0:
                for m in [m for m in EVIDENCE_ORDER if m in S]:
                    s = S[m].iloc[i]
                    if s[a] == lv[a] and valid(s[col], r.text_en):
                        ev[col] = s[col]; from_.append(f"{a[:1]}:{m}"); break
                else:
                    for m in [m for m in EVIDENCE_ORDER if m in S]:
                        s = S[m].iloc[i]
                        if s[a] > 0 and valid(s[col], r.text_en):
                            ev[col] = s[col]; from_.append(f"{a[:1]}:{m}~"); break
        p = min(conf_p[k][i] for k in ["relevant"] + LABEL_AXES)
        rows.append({"provision_id": r.provision_id, "dimension": r.dimension, "method": "ws", "relevant": rel,
                     "strength": lv["strength"], "breadth": lv["breadth"], "enforcement": e,
                     "enforcement_text": lv["enforcement_text"], "enforcement_source": src, **ev,
                     "confidence": "high" if p >= 0.8 else "medium" if p >= 0.5 else "low",
                     "notes": f"heldout={bool(held[i])}; evidence " + (",".join(from_) or "none")})
    ws = pd.DataFrame(rows)[SCORE_COLUMNS]
    ws.to_csv(out / "scores_ws.csv", index=False)
    return ws
