"""Compare the Tier 1 approaches of a corpus variant with the same metrics, and estimate paid-API costs.

    python src/evaluate.py --variant core [--lobo]

  stability      mean ARI between seeds (dimensions rebuilt on different 80% subsamples)
  source_purity  mean share of the dominant source in a dimension (1 = dimensions are documents, not issues)
  multi_bloc     share of dimensions present (>= 3 paragraphs) in at least 3 of the 5 jurisdiction blocs
  normative      share of dimensions whose paragraphs are mostly normative (scorable in Tier 2)
  largest        share of paragraphs in the largest dimension
  --lobo         leave one bloc out (A, B, C): ARI between dimensions built with and without that bloc
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import approaches as ap_
from approaches import RUNS, T1, load

PRICES = {"Claude Haiku 5.5": (0.10, 0.50), "Claude Sonnet 5.5": (2, 10), "Claude Opus 5.5": (4, 20)}  # $/M tokens, Nov 2026


def metrics(units: pd.DataFrame, dims: np.ndarray) -> dict:
    g = units.assign(dim=dims).groupby("dim")
    size = g.size()
    purity = (g.source.agg(lambda s: s.value_counts(normalize=True).iloc[0]) * size).sum() / size.sum()
    blocs = g.bloc.agg(lambda s: (s.value_counts() >= 3).sum())
    return {"dims": len(size), "source_purity": purity, "multi_bloc": (blocs >= 3).mean(),
            "normative": (g.normative.mean() > 0.5).mean(), "largest": size.max() / size.sum()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="core")
    ap.add_argument("--lobo", action="store_true")
    args = ap.parse_args()
    units, emb = load(args.variant)
    runs = {d.name: {s.name: pd.read_csv(s / "labels.csv").dim.values for s in sorted(d.glob("seed*"))}
            for d in sorted((RUNS / args.variant).iterdir()) if not d.name.startswith("_")}

    rows = []
    for name, seeds in runs.items():
        pairs = list(itertools.combinations(seeds.values(), 2))
        rows.append({"approach": name, "seeds": len(seeds),
                     "stability": np.mean([adjusted_rand_score(a, b) for a, b in pairs]) if pairs else np.nan,
                     **metrics(units, seeds["seed0"])})
    table = pd.DataFrame(rows).set_index("approach").round(2)
    print(f"{args.variant}: {len(units)} paragraphs\n\n{table.to_string()}")

    names = list(runs)
    nmi = pd.DataFrame([[normalized_mutual_info_score(runs[a]["seed0"], runs[b]["seed0"]) for b in names]
                        for a in names], names, names).round(2)
    print(f"\nNMI between approaches (seed 0):\n{nmi.to_string()}")

    out = T1 / f"eval_{args.variant}"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "summary.csv")
    nmi.to_csv(out / "nmi.csv")

    # LLM taxonomy vs the same question without documents: is the taxonomy driven by the texts?
    for name in [n for n in names if n.startswith("E_")]:
        ctrl = []
        for s, dims in runs[name].items():
            control = json.loads((RUNS / args.variant / name / s / "meta.json").read_text())["control"]
            if control.get("dimensions"):
                ctrl.append(normalized_mutual_info_score(dims, ap_.assign(emb, control, "mps")))
        own = [normalized_mutual_info_score(a, b) for a, b in itertools.combinations(runs[name].values(), 2)]
        print(f"\n{name}: NMI between seeds {np.mean(own):.2f} vs NMI with no-document control {np.mean(ctrl):.2f}")

    if args.lobo:
        fns = {"A": ap_.approach_A, "B": ap_.approach_B, "C": ap_.approach_C}
        lobo = pd.DataFrame({a: {b: adjusted_rand_score(runs[a]["seed0"][keep], fn(units[keep].reset_index(drop=True), emb[keep], 0)[0])
                                 for b in units.bloc.unique() if (keep := (units.bloc != b).values) is not None}
                             for a, fn in fns.items() if a in runs}).T.round(2)
        print(f"\nLeave one bloc out (ARI with the full corpus):\n{lobo.to_string()}")
        lobo.to_csv(out / "lobo.csv")

    # Cost: tokens actually used by Qwen, priced at Claude rates (tokenizers differ by roughly +-20%)
    for log in (RUNS / args.variant).glob("_cache_*/tokens.jsonl"):
        t = pd.read_json(log, lines=True)
        steps = t.groupby(t.step.str[0]).agg(calls=("in", "size"), tok_in=("in", "sum"), tok_out=("out", "sum"), hours=("s", "sum"))
        steps["hours"] /= 3600
        for model, (pi, po) in PRICES.items():
            steps[f"$ {model}"] = (steps.tok_in * pi + steps.tok_out * po) / 1e6
        print(f"\nCompute per approach ({log.parent.name}, all seeds so far):\n{steps.round(2).to_string()}")
        steps.to_csv(out / f"cost_{log.parent.name}.csv")


if __name__ == "__main__":
    main()
