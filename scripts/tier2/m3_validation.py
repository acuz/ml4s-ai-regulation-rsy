"""M3 (weak supervision) on the validation inputs, so that validate.py can check it like the other methods.

The label model is fitted ONCE on the 1,320 provisions (as in m3_ws.run_m3), then applied unchanged to the
methods' scores on the validation inputs (calibration, irrelevant controls, counterfactuals) and on the V5
variants. Only methods that have scores on the validation inputs can be labeling functions, so the M3 checked
here uses those methods (listed in the output folder name and in m3_validation_info.csv).

Differences with results/tier2/method_runs/ws/ (documented in m3_validation_info.csv):
  * labeling functions: only the methods with validation-input scores (plus the lexicon LFs);
  * rows where every LF abstains get level 0 / not relevant (no embeddings for the validation inputs,
    so the bge-m3 classifier that fills them in run_m3 is not used).
V5 variants: each labeling-function method takes its own V5 variant scores (rerun, paraphrase, reverse_fewshot);
rules and NLI are deterministic, so a variant they do not have (rerun, reverse_fewshot) uses their main scores.
V10 is not computed (the rules score English only).

    python scripts/tier2/m3_validation.py \
        --provisions .../provisions_v3/provisions.csv --test-provisions .../split_v1/test/provisions.csv \
        --inputs .../split_v1/test/validation_inputs --out results/tier2/method_runs/ws_validation
Then: python src/tier2/validate.py --method ws --provisions <test provisions> --scores <out>/scores_ws.csv \
        --inputs <inputs> --input-scores <out>/validation --rerun-scores <out>/v5/*/scores_ws.csv \
        --out <out>/validation_report
Refuses to overwrite an existing output folder.

Inputs:  --provisions (all 1,320 provisions), --test-provisions (TEST side keys), --inputs (validation inputs:
         calibration, controls_irrelevant, counterfactuals, v5_sample), the method runs in results/tier2/method_runs/
         (main scores, validation/ and v5/<variant>/ scores of rules, nli, qwen, llama_try5, mistral),
         docs/tier2/codebook.yaml (lexicons, general enforcement)
Outputs: <out>/scores_ws.csv (TEST rows), <out>/scores_ws_all.csv (all provisions),
         <out>/validation/scores_<set>.csv, <out>/v5/<variant>/scores_ws.csv, <out>/m3_validation_info.csv
Seed:    0 (Snorkel label model fit)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tier2.aggregate import aligned, read
from tier2.format_check import SCORE_COLUMNS, check_scores
from tier2.instruments import load_codebook
from tier2.m3_ws import ABSTAIN, EVIDENCE_OF, EVIDENCE_ORDER, LABEL_AXES, lf_votes, valid
from tier2.scoring_version import law_level_per_provision

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results/tier2/method_runs"  # the method runs (scores as produced); final v3 scores: results/tier2/final/
MAIN = {"rules": "rules/scores_rules.csv", "nli": "nli/scores_nli.csv", "qwen": "qwen/scores_qwen.csv",
        "llama": "llama_try5/scores_llama.csv", "mistral": "mistral/scores_mistral.csv"}
FOLDER = {"rules": "rules", "nli": "nli", "qwen": "qwen", "llama": "llama_try5", "mistral": "mistral"}
SETS = ("calibration", "controls_irrelevant", "counterfactuals")
VARIANTS = ("rerun", "paraphrase", "reverse_fewshot")
DETERMINISTIC = ("rules", "nli")      # identical on a rerun; no few-shot examples to reverse


class MajorityVote:
    """Codebook fallback when Snorkel cannot be fitted (it needs >= 3 labeling functions): share of the votes
    for each level; a tie goes to the lower level (argmax takes the first)."""
    def __init__(self, cardinality: int):
        """Store the number of levels (2 for relevance, 4 for an axis)."""
        self.k = cardinality

    def predict_proba(self, L: np.ndarray) -> np.ndarray:
        """Return the share of votes for each level per row (uniform when every LF abstains)."""
        P = np.stack([(L == j).sum(1) for j in range(self.k)], 1).astype(float)
        tot = P.sum(1, keepdims=True)
        return np.divide(P, tot, out=np.full_like(P, 1 / self.k), where=tot > 0)


def fit_label_models(L_by_target: dict[str, np.ndarray], seed: int = 0) -> tuple[dict, dict]:
    """Fit one label model per target (relevant, each axis); return the models and which kind was used.

    Snorkel needs at least 3 labeling functions; with fewer the target falls back to a majority vote.
    """
    from snorkel.labeling.model import LabelModel
    models, used = {}, {}
    for target, L in L_by_target.items():
        k = 2 if target == "relevant" else 4
        if L.shape[1] >= 3:
            lm = LabelModel(cardinality=k, verbose=False)
            lm.fit(L, n_epochs=500, seed=seed, log_freq=500, progress_bar=False)
            models[target], used[target] = lm, "snorkel"
        else:
            models[target], used[target] = MajorityVote(k), f"majority vote ({L.shape[1]} LFs)"
    return models, used


def votes_matrix(prov: pd.DataFrame, S: dict, lexicons: dict, columns: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    """Return the LF vote matrices of new rows, with exactly the LF columns used to fit the label models."""
    votes, R = lf_votes(prov, S, lexicons)
    out = {"relevant": R, **votes}
    return {t: out[t].reindex(columns=columns[t], fill_value=ABSTAIN) for t in out}   # same LF columns as the fit


def predict(models: dict, V: dict[str, pd.DataFrame]) -> tuple[dict, dict, dict]:
    """Apply the fitted label models; return predicted levels, their probability and the count of all-abstain rows."""
    pred, conf, abstained = {}, {}, {}
    for t, lm in models.items():
        L = V[t].to_numpy()
        proba = lm.predict_proba(L)
        none = ~(L != ABSTAIN).any(1)
        lab = np.where(none, 0, proba.argmax(1))                 # every LF abstains -> 0 / not relevant
        pred[t] = lab.astype(bool) if t == "relevant" else lab.astype(int)
        conf[t] = np.where(none, 0.0, proba.max(1))
        abstained[t] = int(none.sum())
    return pred, conf, abstained


def ws_rows(prov: pd.DataFrame, S: dict, pred: dict, conf: dict, general: dict) -> pd.DataFrame:
    """Same row construction as m3_ws.run_m3: text levels, law backstop, evidence borrowed from a method."""
    rows = []
    for i, r in enumerate(prov.itertuples()):
        rel = bool(pred["relevant"][i])
        lv = {a: int(pred[a][i]) if rel else 0 for a in LABEL_AXES}
        e, src = lv["enforcement_text"], "text"
        g = general.get(r.instrument_id, 0)
        if law_level_per_provision() and lv["strength"] >= 2 and e < g:   # v2; v3: at aggregation
            e, src = g, "law"
        ev, from_ = {}, []
        for a, col in EVIDENCE_OF.items():
            ev[col] = ""
            if lv[a] > 0:
                for exact in (True, False):
                    for m in [m for m in EVIDENCE_ORDER if m in S]:
                        s = S[m].iloc[i]
                        if (s[a] == lv[a] if exact else s[a] > 0) and valid(s[col], r.text_en):
                            ev[col] = s[col]; from_.append(f"{a[:1]}:{m}{'' if exact else '~'}"); break
                    if ev[col]:
                        break
        p = min(conf[k][i] for k in ["relevant"] + LABEL_AXES)
        rows.append({"provision_id": r.provision_id, "dimension": r.dimension, "method": "ws", "relevant": rel,
                     "strength": lv["strength"], "breadth": lv["breadth"], "enforcement": e,
                     "enforcement_text": lv["enforcement_text"], "enforcement_source": src, **ev,
                     "confidence": "high" if p >= 0.8 else "medium" if p >= 0.5 else "low",
                     "notes": "m3 validation; evidence " + (",".join(from_) or "none")})
    return pd.DataFrame(rows)[SCORE_COLUMNS]


def main():
    """Fit the label models on all provisions, then write M3 scores for the provisions, validation inputs and V5."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisions", type=Path, required=True)
    ap.add_argument("--test-provisions", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (choose a new folder)")

    cb = load_codebook()
    general = {i["id"]: int(i["general_enforcement"]) for i in cb["instruments"]}
    methods = [m for m in MAIN if all((RESULTS / FOLDER[m] / "validation" / f"scores_{s}.csv").exists() for s in SETS)]
    print("labeling-function methods (with validation-input scores):", methods)

    prov = read(a.provisions)
    S = aligned(prov, {m: read(RESULTS / MAIN[m]) for m in methods})
    votes, R = lf_votes(prov, S, cb["lexicons"])
    V_main = {"relevant": R, **votes}
    columns = {t: list(v.columns) for t, v in V_main.items()}
    models, used = fit_label_models({t: v.to_numpy() for t, v in V_main.items()})

    a.out.mkdir(parents=True)
    info = [("methods", ", ".join(methods)),
            ("label model (fitted on the 1,320 provisions)", "; ".join(f"{t}: {u}" for t, u in used.items()))]

    pred, conf, ab = predict(models, V_main)
    ws = ws_rows(prov, S, pred, conf, general)
    test_keys = read(a.test_provisions)[["provision_id", "dimension"]]
    ws.merge(test_keys).to_csv(a.out / "scores_ws.csv", index=False)
    ws.to_csv(a.out / "scores_ws_all.csv", index=False)
    info.append(("main rows where every LF abstains (set to 0)", str(ab)))

    (a.out / "validation").mkdir()
    for s in SETS:
        inp = read(a.inputs / f"{s}.csv")
        Sx = aligned(inp, {m: read(RESULTS / FOLDER[m] / "validation" / f"scores_{s}.csv") for m in methods})
        p, c, abx = predict(models, votes_matrix(inp, Sx, cb["lexicons"], columns))
        df = ws_rows(inp, Sx, p, c, general)
        problems = check_scores(df, inp)
        df.to_csv(a.out / "validation" / f"scores_{s}.csv", index=False)
        info.append((f"{s}: rows / abstain-all / format", f"{len(df)} / {abx} / {problems or 'OK'}"))

    sample = read(a.inputs / "v5_sample.csv")
    for v in VARIANTS:
        src = {}
        for m in methods:
            f = RESULTS / FOLDER[m] / "v5" / v / f"scores_{m}.csv"
            if not f.exists() and m in DETERMINISTIC:
                f = RESULTS / MAIN[m]                       # no prompt: a variant without a file = same scores
            if not f.exists():
                break   # a method lacks this variant: skip it (the for-else below then does not run)
            src[m] = read(f)
        else:
            Sv = aligned(sample, src)
            p, c, _ = predict(models, votes_matrix(sample, Sv, cb["lexicons"], columns))
            (a.out / "v5" / v).mkdir(parents=True)
            ws_rows(sample, Sv, p, c, general).to_csv(a.out / "v5" / v / "scores_ws.csv", index=False)
            info.append((f"V5 {v}", "written"))
            continue
        info.append((f"V5 {v}", f"skipped: {m} has no {v} scores"))

    pd.DataFrame(info, columns=["item", "value"]).to_csv(a.out / "m3_validation_info.csv", index=False)
    print(pd.DataFrame(info, columns=["item", "value"]).to_string(index=False))


if __name__ == "__main__":
    main()
