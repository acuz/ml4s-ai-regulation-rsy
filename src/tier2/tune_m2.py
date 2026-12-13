"""Tune M2 on the dev sample and the calibration examples - script version of notebook sections 5.1-5.6.

Writes CSV tables to --out-dir and prints a summary with the recommended FROZEN settings:
  sanity_<model>.csv     model check on textbook NLI pairs (+ the 'shall' diagnostic)
  grid_v1.csv            v1 (codebook level hypotheses): V3 /24 per model x prob_mode x rule x relevance threshold
  grid_v2.csv            v2 (cues): V3 /24 + real 'tune' /27 per model x prob_mode x cue threshold x relevance threshold
  detail_v2_best.csv     the 8 codebook + 9 real 'tune' examples, cue by cue, for the best v2 combination
  tuning_dev.csv         best v2 model/mode on the dev sample: relevance share, agreement with M1 (approx.), distribution
Never uses the counterfactuals, the AI Safety Reports (V9) or the real 'test' examples (held out).

  python tune_m2.py --dev ../../data/processed/tier2/dev_sample.csv --out-dir ../../data/processed/tier2/tuning
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from tier2 import common, fake_models, m2_nli
from tier2.common import AXES, load_codebook, read_provisions

MODELS = {"multi": m2_nli.DEFAULT_MODEL, "en_large": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"}
MODES = ["entail3", "entail_contra"]
CUE_TS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def load_model(name: str, out: Path, tag: str):
    """Load NLI model `name`, trying the slow tokenizer first, then the fast one; return the first that passes sanity().

    Each sanity table is written to `out` (sanity_<tag>[_fast].csv). Raises RuntimeError if both fail."""
    for fast in (False, True):
        m = m2_nli.NLIModel(name, batch_size=64, use_fast=fast)
        s = m.sanity()
        s.to_csv(out / f"sanity_{tag}{'_fast' if fast else ''}.csv", index=False)
        print(f"[{tag}] tokenizer {'fast' if fast else 'slow'}: general pairs ok = {s.attrs['works']}, "
              f"'shall' read as obligation = {bool(s[s.kind == 'legal'].ok.iloc[0])}")
        if s.attrs["works"]:
            return m
        del m
    raise RuntimeError(f"{name} fails the sanity check with both tokenizers")


def score(levels: dict, gold: pd.DataFrame, pid: str) -> int:
    """Return how many of the three axes (0-3) of `levels` equal the gold levels of example `pid`."""
    return sum(int(levels[a]) == int(gold.at[pid, a]) for a in AXES)


def main():
    """Run the v1 and v2 grids on the calibration examples, apply the best v2 setting to the dev sample, write the tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cb = load_codebook()
    calib = common.calibration_provisions(cb)
    g_cb = common.calibration_gold(cb).set_index("provision_id")
    tune = common.calibration_provisions(cb, "real_tune")
    g_tu = common.calibration_gold(cb, "real_tune").set_index("provision_id")
    dev = read_provisions(args.dev)

    rows1, rows2, probs_v2, loaded = [], [], {}, {}
    for tag in args.models:
        model = load_model(MODELS[tag], out, tag)
        loaded[tag] = model
        for mode in MODES:
            # v1: codebook level hypotheses
            sc1 = m2_nli.M2Scorer(cb, model, prob_mode=mode)
            p1 = {r.provision_id: sc1.probabilities(r.text_en, r.dimension) for r in calib.itertuples()}
            for rule in ["argmax", "cascade", "expected"]:
                for thr in [0.3, 0.5, 0.7]:
                    rows1.append({"model": tag, "prob_mode": mode, "rule": rule, "rel_threshold": thr,
                                  "V3_24": sum(score(m2_nli.levels_from_probs(p, rule, 0.5, thr), g_cb, pid)
                                               for pid, p in p1.items())})
            # v2: cues
            sc2 = m2_nli.make_scorer(cb, model, "cues", prob_mode=mode)
            pc = {r.provision_id: sc2.probabilities(r.text_en, r.dimension) for r in calib.itertuples()}
            pt = {r.provision_id: sc2.probabilities(r.text_en, r.dimension) for r in tune.itertuples()}
            probs_v2[(tag, mode)] = (pc, pt)
            for t in CUE_TS:
                for thr in [0.0, 0.3, 0.5]:
                    a = sum(score(m2_nli.cue_levels(p, t, thr), g_cb, pid) for pid, p in pc.items())
                    b = sum(score(m2_nli.cue_levels(p, t, thr), g_tu, pid) for pid, p in pt.items())
                    rows2.append({"model": tag, "prob_mode": mode, "cue_threshold": t, "rel_threshold": thr,
                                  "V3_24": a, "real_tune_27": b, "total_51": a + b})
    g1, g2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
    g1.to_csv(out / "grid_v1.csv", index=False)
    g2.to_csv(out / "grid_v2.csv", index=False)
    best1 = g1.sort_values("V3_24", ascending=False).iloc[0]
    best = g2.sort_values(["total_51", "real_tune_27"], ascending=False).iloc[0]

    # detail of the best v2 combination
    pc, pt = probs_v2[(best.model, best.prob_mode)]
    rows = []
    for gold, probs in [(g_cb, pc), (g_tu, pt)]:
        for pid, p in probs.items():
            lv = m2_nli.cue_levels(p, best.cue_threshold, best.rel_threshold)
            rows.append({"provision_id": pid, **{a: f"{lv[a]}/{int(gold.at[pid, a])}" for a in AXES},
                         **{c: round(p[f"p_{c}"], 2) for c in m2_nli.CUE_NAMES}, "p_relevant": round(p["p_relevant"], 2)})
    pd.DataFrame(rows).to_csv(out / "detail_v2_best.csv", index=False)

    # dev sample with the best model / mode (AISR excluded: V9 control)
    model = loaded[best.model]
    sc = m2_nli.make_scorer(cb, model, "cues", prob_mode=best.prob_mode)
    keep = ~dev.instrument_id.astype(str).str.startswith("INT_AISR").values
    P = [sc.probabilities(str(r.text_en), r.dimension) for r in dev.itertuples()]
    m1 = pd.DataFrame([fake_models.rule_levels(str(t), cb) for t in dev.text_en])
    rows = []
    for t in CUE_TS:
        for thr in [0.0, 0.3, 0.5]:
            lv = pd.DataFrame([m2_nli.cue_levels(p, t, thr) for p in P])
            rel = lv.relevant.values & keep
            rows.append({"cue_threshold": t, "rel_threshold": thr, "share_relevant": lv.relevant[keep].mean(),
                         "agree_strength_M1": (lv.strength.values[keep] == m1.strength.values[keep]).mean(),
                         "agree_enforcement_M1": (lv.enforcement.values[keep] == m1.enforcement.values[keep]).mean(),
                         "max_share_one_strength_level": lv.loc[rel, "strength"].value_counts(normalize=True).max()
                         if rel.any() else np.nan})
    pd.DataFrame(rows).round(3).to_csv(out / "tuning_dev.csv", index=False)
    del loaded
    gc.collect()

    print("\n=== v1 (codebook hypotheses), best:", dict(best1))
    print("=== v2 (cues), best:", dict(best))
    print(g2.pivot_table(index=["model", "prob_mode", "rel_threshold"], columns="cue_threshold", values="total_51").to_string())
    print(f"\nSuggested FROZEN (check tuning_dev.csv first):\n  HYP=cues MODEL={MODELS[best.model]} PROB_MODE={best.prob_mode} "
          f"CUE_T={best.cue_threshold} REL_T={best.rel_threshold}")
    print(f"tables in {out}")


if __name__ == "__main__":
    main()
