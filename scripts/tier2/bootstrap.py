"""C2. Bootstrap 95 % confidence intervals (1,000 draws, seed 0) for the Tier 2 checks and the index.

Checks (TEST side of split_v1, same rows as validate.py), for the six methods and the three trivial baselines:
  V7  share right and specificity, over the tested edits        (validation_report/v7_counterfactuals.csv)
  V8  share of known orderings respected, score level           (validation_report/v8_orderings.csv)
  V9  AI Safety Reports with strength <= 1, over their TEST rows (scores after the V2 rule, as in validate.py)
  V9  off-topic controls judged not relevant                    (validation/scores_controls_irrelevant.csv)
The units of each check (edits, pairs, rows) are resampled with replacement; the point value is checked equal to
validation_summary.csv before any draw.

Index (six methods, all 1,320 provisions): within every instrument x dimension cell, its 5 retrieved provisions
are resampled with replacement, then the index is recomputed exactly as scripts/tier2/index_and_stri.py
(max over relevant provisions per axis, law-level enforcement at aggregation, binding weight, max over the
jurisdiction's texts, mean over the 11 dimensions). This measures how much the index depends on which provisions
were retrieved. The point value is checked equal to index_and_stri.compute_index before any draw. A bootstrap of a
maximum is biased downwards (a draw can leave out the strongest provision), so the interval can lie below the index:
read it as the spread of the index when part of the retrieved provisions is missing, not as an unbiased CI.

Index, second interval (columns dim_*): the index is a mean over the 11 dimensions, so the 11 per-dimension scores
of each jurisdiction are resampled with replacement (the same draw for every jurisdiction, so ranks can be compared)
and the mean recomputed: a standard percentile 95 % CI of a mean, centred on the index, which measures how much the
index depends on the set of dimensions. Its own generator (seed [seed, 1]), so the columns above are unchanged.

Score sets: --set final (default) = results/tier2/final/scores/<method>/ (codebook changelog 2026-12-11,
rules v3); --set frozen = the frozen scores of 7 December (rules v2, validation_report_v2).

    PYTHONPATH=src python scripts/tier2/bootstrap.py [--set final] [--draws 1000] [--seed 0] \
        [--out results/tier2/final/bootstrap]
Output: checks_ci.csv, index_ci.csv, index_bootstrap.png, command.json. Refuses to overwrite.

Inputs:  per method, scores_<name>.csv, validation/scores_controls_irrelevant.csv and the validation report
         (validation_summary.csv, v7_counterfactuals.csv, v8_orderings.csv) of the chosen set; the same files of
         results/tier2/final/baseline_<name>/ for the three baselines (in both sets);
         data/processed/tier2/split_v1/test/provisions.csv, data/processed/tier2/provisions_v3/provisions.csv,
         docs/tier2/codebook.yaml, scripts/tier2/index_and_stri.py (loaded as a module)
Outputs: <out>/checks_ci.csv, <out>/index_ci.csv, <out>/index_bootstrap.png, <out>/command.json
         (default <out> = results/tier2/final/bootstrap)
Seed:    --seed (default 0); one generator is used first for the checks, then for the provision bootstrap of the
         index; a second generator, seed [seed, 1], for the dimension bootstrap
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tier2.validate import CONTROL_TEXTS, read, v2_evidence, zero_invalid

REPO = Path(__file__).resolve().parents[2]

RESULTS = REPO / "results/tier2"
FINAL, RUNS = RESULTS / "final", RESULTS / "method_runs"   # final v3 results; method runs (frozen scores)
TEST = REPO / "data/processed/tier2/split_v1/test"
PROV = REPO / "data/processed/tier2/provisions_v3/provisions.csv"
CODEBOOK = REPO / "docs/tier2/codebook.yaml"
KEY = ["provision_id", "dimension"]
DIMS = [f"D{i:02d}" for i in range(1, 12)]
AXES = ["strength", "breadth", "enforcement"]
NAME = {"rules": "rules", "nli": "nli", "qwen": "qwen", "llama": "llama", "mistral": "mistral", "m3": "ws"}
SETS = {  # method -> (folder with scores_<name>.csv and validation/, validation report folder)
    "final": {m: (FINAL / "scores" / m, "validation_report") for m in NAME},
    "frozen": {"rules": (RUNS / "rules", "validation_report_v2"), "nli": (RUNS / "nli", "validation_report_v2"),
               "qwen": (RUNS / "qwen", "validation_report_v2"),
               "llama": (RUNS / "llama_try5", "validation_report_v2"),
               "mistral": (RUNS / "mistral", "validation_report_v2"),
               "m3": (RUNS / "ws", None)},   # m3: index from ws/, checks from ws_validation/ (below)
}
BASELINES = {"constant": "constant", "bm25_rank": "bm25_rank", "random": "random"}


def ci(values: np.ndarray) -> tuple[float, float]:
    """Return the 2.5 % and 97.5 % percentiles of the bootstrap values (95 % percentile interval)."""
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def boot_share(x: np.ndarray, rng: np.random.Generator, draws: int) -> np.ndarray:
    """Share of True in x, recomputed on `draws` resamples of the units."""
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    return x[idx].mean(1)


def summary_value(report: Path, check: str, starts: str) -> float:
    """Return the value of `check` in validation_summary.csv whose metric starts with `starts` (NaN if absent)."""
    s = pd.read_csv(report / "validation_summary.csv", keep_default_na=False)
    row = s[(s.check == check) & s.metric.str.startswith(starts)]
    return float(row.value.iloc[0]) if len(row) else np.nan


# ---------------------------------------------------------------- checks
def check_units(folder: Path, name: str, report: Path, val_folder: Path) -> dict[str, np.ndarray]:
    """Per-unit outcomes of V7, V8, V9 (True = the unit passes), on the same rows as validate.py."""
    d7 = pd.read_csv(report / "v7_counterfactuals.csv", keep_default_na=False)
    t = d7[d7.status == "tested"]
    d8 = pd.read_csv(report / "v8_orderings.csv", keep_default_na=False)
    prov = pd.read_csv(TEST / "provisions.csv", keep_default_na=False)
    S = read(folder / f"scores_{name}.csv").merge(prov[KEY], on=KEY)
    S = zero_invalid(S, v2_evidence(S, dict(zip(prov.provision_id, prov.text_en))))
    ctrl = S[S.provision_id.map(dict(zip(prov.provision_id, prov.instrument_id))).isin(CONTROL_TEXTS)]
    irr = read(val_folder / "scores_controls_irrelevant.csv")
    as_bool = lambda s: s.astype(str).str.lower().isin(["true", "1"]).to_numpy()
    return {"V7 share right": as_bool(t.right), "V7 specificity": as_bool(t.specific),
            "V8 orderings respected (score)": as_bool(d8[d8.level == "score"].respected),
            "V9 AI Safety Reports strength <= 1": (ctrl.strength <= 1).to_numpy(),
            "V9 off-topic judged not relevant": ~irr.relevant.to_numpy()}


SUMMARY_KEY = {"V7 share right": ("V7", "share right"), "V7 specificity": ("V7", "specificity"),
               "V8 orderings respected (score)": ("V8", "share of pairs respected (score"),
               "V9 AI Safety Reports strength <= 1": ("V9", "AI Safety Reports"),
               "V9 off-topic judged not relevant": ("V9", "irrelevant provisions")}
THRESHOLD = {"V7": 0.8, "V8": 0.8, "V9": 0.9}


def checks_table(set_name: str, rng: np.random.Generator, draws: int) -> pd.DataFrame:
    """Bootstrap the V7, V8 and V9 shares of every method and baseline; return one row per method x check.

    Each point value is first asserted equal to the one in validation_summary.csv, so the units are the right ones.
    """
    rows = []
    sources = {}
    for m, (folder, rep) in SETS[set_name].items():
        if m == "m3" and set_name == "frozen":
            sources[m] = (RUNS / "ws_validation", "ws", RUNS / "ws_validation/validation_report_v2")
        else:
            sources[m] = (folder, NAME[m], folder / rep)
    for b, n in BASELINES.items():          # one set of baselines (final): there are no frozen baselines
        sources[f"baseline_{b}"] = (FINAL / f"baseline_{b}", n, FINAL / f"baseline_{b}/validation_report")
    for m, (folder, name, report) in sources.items():
        units = check_units(folder, name, report, folder / "validation")
        for check, x in units.items():
            point = float(np.mean(x)) if len(x) else np.nan
            ref = summary_value(report, *SUMMARY_KEY[check])
            if len(x) and not np.isnan(ref):
                assert abs(round(point, 4) - ref) < 1e-4, f"{m} {check}: {point:.4f} vs summary {ref}"
            lo, hi = ci(boot_share(x, rng, draws)) if len(x) else (np.nan, np.nan)
            thr = THRESHOLD[check[:2]]
            rows.append({"method": m, "check": check, "n": len(x), "value": round(point, 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4), "threshold": thr,
                         "pass": point >= thr if len(x) else None,
                         "ci_contains_threshold": (lo <= thr <= hi) if len(x) else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- index
def index_module():
    """Load scripts/tier2/index_and_stri.py as a module (it is a script, not part of the tier2 package)."""
    spec = importlib.util.spec_from_file_location("index_and_stri", REPO / "scripts/tier2/index_and_stri.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class IndexArrays:
    """The scores of one method as arrays (cell x 5 provisions), and the index computed from resampled cells."""

    def __init__(self, scores: pd.DataFrame, prov: pd.DataFrame, cb: dict):
        """Store relevance and axis levels as (cell, provision) arrays, and each cell's law level, weight and place."""
        inst = {i["id"]: i for i in cb["instruments"]}
        bw = cb["aggregation"]["binding_weight"]
        s = scores.merge(prov[["provision_id", "instrument_id"]].drop_duplicates(), on="provision_id")
        s["rel"] = s.relevant.astype(str).str.lower().isin(["true", "1", "yes"])
        self.cells = sorted(inst)
        cells = [(i, d) for i in self.cells for d in DIMS]
        g = {k: v for k, v in s.groupby(["instrument_id", "dimension"])}
        n = max(len(v) for v in g.values())
        assert all(len(g[c]) == n for c in cells if c in g), "every instrument x dimension needs the same count"
        self.rel = np.zeros((len(cells), n), bool)
        self.ax = np.zeros((3, len(cells), n), int)
        for k, c in enumerate(cells):
            if c in g:
                v = g[c]
                self.rel[k] = v.rel.to_numpy()
                for a, axis in enumerate(AXES):
                    self.ax[a, k] = v[axis].to_numpy()
        self.n = n
        self.law = np.array([int(inst[i]["general_enforcement"]) for i, _ in cells])
        self.w = np.array([bw[inst[i]["binding"]] for i, _ in cells])
        self.jur = np.array([inst[i]["jurisdiction"] for i, _ in cells])
        self.dim = np.array([d for _, d in cells])
        self.groups = {j: self.jur == j for j in sorted(set(self.jur))}  # boolean cell masks per jurisdiction
        self.groups["Italy+EU"] = np.isin(self.jur, ["Italy", "EU"])

    def index(self, pick: np.ndarray) -> dict[str, np.ndarray]:
        """pick: (draws, cells, n) provision positions inside each cell -> index per jurisdiction (draws,)."""
        return {j: v.mean(1) for j, v in self.per_dimension(pick).items()}

    def per_dimension(self, pick: np.ndarray) -> dict[str, np.ndarray]:
        """pick: (draws, cells, n) -> score per jurisdiction and dimension (draws, 11), before the mean."""
        cell = np.arange(len(self.law))[None, :, None]
        rel = self.rel[cell, pick]
        mx = [np.where(rel, self.ax[a][cell, pick], 0).max(2) for a in range(3)]   # (draws, cells)
        s, b, e = mx
        e = np.where(s >= 2, np.maximum(e, self.law[None]), e)                      # law level at aggregation
        weighted = (s + b + e) / 9 * self.w[None]
        out = {}
        for j, mask in self.groups.items():
            out[j] = np.stack([weighted[:, mask & (self.dim == d)].max(1) for d in DIMS], 1)
        return out


def index_table(set_name: str, rng: np.random.Generator, draws: int, cb: dict,
                rng_dims: np.random.Generator) -> pd.DataFrame:
    """Bootstrap the index of every method by resampling the provisions of each cell; return one row per jurisdiction.

    Also gives each jurisdiction's rank and a 95 % interval of its rank ("International" and "Italy+EU" are not ranked).
    """
    prov = pd.read_csv(PROV, keep_default_na=False)
    mod = index_module()
    rows = []
    for m, (folder, _) in SETS[set_name].items():
        scores = pd.read_csv(folder / f"scores_{NAME[m]}.csv", keep_default_na=False)
        arr = IndexArrays(scores, prov, cb)
        ident = np.broadcast_to(np.arange(arr.n), (1, len(arr.law), arr.n))
        dims = {j: v[0] for j, v in arr.per_dimension(ident).items()}          # (11,) per jurisdiction
        point = {j: float(v.mean()) for j, v in dims.items()}
        ref = mod.compute_index(scores, prov, cb, m)[2]["index"]
        for j, v in point.items():
            assert abs(v - ref[j]) < 1e-9, f"{m} {j}: {v} vs index_and_stri {ref[j]}"
        pick = rng.integers(0, arr.n, size=(draws, len(arr.law), arr.n))
        boot = arr.index(pick)
        ranked = [j for j in point if j not in ("International", "Italy+EU")]
        ranks = pd.DataFrame({j: boot[j] for j in ranked}).rank(axis=1, ascending=False, method="min")
        pick_d = rng_dims.integers(0, len(DIMS), size=(draws, len(DIMS)))     # same dimensions for every jurisdiction
        boot_d = {j: v[pick_d].mean(1) for j, v in dims.items()}
        ranks_d = pd.DataFrame({j: boot_d[j] for j in ranked}).rank(axis=1, ascending=False, method="min")
        for j, v in point.items():
            lo, hi = ci(boot[j])
            r = ranks[j] if j in ranks else None
            dlo, dhi = ci(boot_d[j])
            rd = ranks_d[j] if j in ranks_d else None
            rows.append({"method": m, "jurisdiction": j, "index": round(v, 4), "ci_low": round(lo, 4),
                         "ci_high": round(hi, 4), "boot_mean": round(float(boot[j].mean()), 4),
                         "rank": int(pd.Series(point)[ranked].rank(ascending=False, method="min")[j])
                         if j in ranked else None,
                         "rank_ci_low": int(np.percentile(r, 2.5)) if r is not None else None,
                         "rank_ci_high": int(np.percentile(r, 97.5)) if r is not None else None,
                         "dim_ci_low": round(dlo, 4), "dim_ci_high": round(dhi, 4),
                         "dim_rank_ci_low": int(np.percentile(rd, 2.5)) if rd is not None else None,
                         "dim_rank_ci_high": int(np.percentile(rd, 97.5)) if rd is not None else None})
    return pd.DataFrame(rows)


def plot(idx: pd.DataFrame, out: Path) -> None:
    """Draw the M1 index with its bootstrap interval and the other methods as points; save index_bootstrap.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = idx[(idx.method == "rules") & (idx.jurisdiction != "Italy+EU")].sort_values("index")
    order = list(base.jurisdiction)
    y = {j: k for k, j in enumerate(order)}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    marks = {"nli": "s", "qwen": "^", "llama": "v", "mistral": "D", "m3": "P"}
    for m, mk in marks.items():
        d = idx[(idx.method == m) & idx.jurisdiction.isin(order)]
        ax.scatter(d["index"], [y[j] + 0.18 for j in d.jurisdiction], marker=mk, s=22, alpha=0.75, label=m,
                   zorder=2)
    yy = [y[j] for j in order]
    ax.hlines(yy, base.dim_ci_low, base.dim_ci_high, color="0.6", lw=6, alpha=0.6, zorder=2,
              label="rules (M1), 95 % CI over dimensions")
    # the provision bootstrap is biased downwards (max), so its interval can end at the point: drawn thin, below
    ax.hlines([v - 0.18 for v in yy], base.ci_low, base.ci_high, color="black", lw=1.2, zorder=3,
              label="rules (M1), provisions resampled")
    ax.scatter(base["index"], yy, color="black", s=30, zorder=4, label="rules (M1), index")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{j} (ref.)" if j == "International" else j for j in order])
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Index (0-1)")
    ax.set_title("Index per jurisdiction: M1 with bootstrap 95 % intervals, other methods as points", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "index_bootstrap.png", dpi=200)


def main():
    """Parse the arguments, compute both bootstrap tables and write them with the figure and command.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="final")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=FINAL / "bootstrap")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (choose another --out)")
    cb = yaml.safe_load(CODEBOOK.read_text())
    rng = np.random.default_rng(a.seed)
    checks = checks_table(a.set, rng, a.draws)
    idx = index_table(a.set, rng, a.draws, cb, np.random.default_rng([a.seed, 1]))
    a.out.mkdir(parents=True)
    checks.to_csv(a.out / "checks_ci.csv", index=False)
    idx.to_csv(a.out / "index_ci.csv", index=False)
    plot(idx, a.out)
    (a.out / "command.json").write_text(json.dumps({
        "command": "PYTHONPATH=src python scripts/tier2/bootstrap.py " + " ".join(sys.argv[1:]),
        "set": a.set, "draws": a.draws, "seed": a.seed}, indent=1))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(checks.to_string(index=False))
        print(idx[idx.method == "rules"].to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
