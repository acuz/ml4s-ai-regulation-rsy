"""Rebuild the r1 labels of the final Tier 1 run (labels.npy, one per seed) from the repository, without any LLM call.

In round r1 (src/tier1/crr.py), once the LLM has written the dimensions, every unit gets the dimension of its nearest
sub-dimension: labels = argmax(emb @ sub_emb.T), with emb the mpnet embeddings of the units and sub_emb those of
"<dimension label>: <sub-dimension label>: <sub-dimension definition>" for the dimensions that were kept. Both inputs
are in the repository (corpus.csv, rounds/<cfg>/r1/seed*/dimensions.json) or recomputable (the embeddings), so the
labels can be rebuilt. The original files were not committed (*.npy is ignored).

Two checks, written to results/tier1/m3/labels_rebuild.csv:
  - per seed and dimension, the number of units must equal n_units, recorded in dimensions.json when the run was made;
  - seed 0: every unit's label must equal the one in data/processed/tier2/dev_sample_v2/tier1_silver_labels.csv,
    written from the original labels.npy by scripts/tier2/make_dev_sample.py (dimensions in codebook order).
Labels are written as the index of the dimension in dimensions.json (0-10), as read by scripts/tier1/dimensions_table.py
(A10) and make_dev_sample.py. An existing labels.npy is never overwritten.

    python scripts/tier1/rebuild_labels.py [--run data/processed/m3/laws_nohead] [--cfg mpnet_kmeans_k12] \\
        [--emb <emb_mpnet.npy>] [--device cuda] [--check-only]
Embeddings: --emb, else <run>/emb_mpnet.npy, else data/processed/tier1/rebuild/laws/emb_mpnet.npy (scripts/kuma/
b_tier1.sbatch; same corpus, checked), else computed with all-mpnet-base-v2 (src/tier1/crr.py encode).

Inputs:  <run>/corpus.csv, <run>/rounds/<cfg>/r1/seed{0,1,2}/dimensions.json, the unit embeddings (see above),
         docs/tier2/codebook.yaml, data/processed/tier2/dev_sample_v2/tier1_silver_labels.csv
Outputs: <run>/rounds/<cfg>/r1/seed<s>/labels.npy (only if missing and the checks of that seed pass),
         results/tier1/m3/labels_rebuild.csv (--report); nothing with --check-only
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import provide_memory_pressure   # scripts/tier1/common.py: src/data.py calls a macOS tool before a model loads

REPO = Path(__file__).resolve().parents[2]
SILVER = REPO / "data/processed/tier2/dev_sample_v2/tier1_silver_labels.csv"
REBUILT_EMB = REPO / "data/processed/tier1/rebuild/laws/emb_mpnet.npy"
SEEDS = (0, 1, 2)


def sub_texts(dims: list[dict]) -> tuple[list[int], list[str]]:
    """(dimension index, text) of every sub-dimension, as in src/tier1/crr.py round r1 (a dimension without
    sub-dimensions stands for itself)."""
    pairs = [(i, f"{d.get('label')}: {s.get('label', '')}: {s.get('definition', '')}")
             for i, d in enumerate(dims) for s in (d.get("subdimensions") or [d]) if isinstance(s, dict)]
    return [i for i, _ in pairs], [t for _, t in pairs]


def unit_embeddings(run: Path, emb_path: Path | None, device: str) -> tuple[np.ndarray, str]:
    """Return the mpnet embeddings of the run's units and where they came from (first file found, else computed)."""
    corpus = pd.read_csv(run / "corpus.csv")
    for p in (emb_path, run / "emb_mpnet.npy", REBUILT_EMB):
        if p is not None and p.exists():
            emb = np.load(p)
            assert len(emb) == len(corpus), f"{p}: {len(emb)} rows, corpus {len(corpus)} units"
            return emb, str(p)
    from tier1 import crr
    return crr.encode("mpnet", corpus.text.tolist(), device=device), "computed (all-mpnet-base-v2)"


def silver_seed0(run: Path, dims: list[dict], labels: np.ndarray) -> tuple[int, int]:
    """(units compared, units that differ) between the rebuilt seed-0 labels and tier1_silver_labels.csv."""
    import yaml
    cb = yaml.safe_load((REPO / "docs/tier2/codebook.yaml").read_text(encoding="utf-8"))
    code = {d["label"].lower(): d["id"] for d in cb["dimensions"]}
    ids = np.array([code.get(d["label"].lower(), "") for d in dims])
    corpus = pd.read_csv(run / "corpus.csv")
    rebuilt = pd.Series(ids[labels], index=corpus.unit_id)
    silver = pd.read_csv(SILVER).set_index("unit_id").dimension
    common = rebuilt.index.intersection(silver.index)
    return len(common), int((rebuilt[common] != silver[common]).sum())


def main() -> int:
    """Rebuild and check the labels of each seed, write them and the report; return 0 if every check is equal."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=REPO / "data/processed/m3/laws_nohead")
    ap.add_argument("--cfg", default="mpnet_kmeans_k12")
    ap.add_argument("--emb", type=Path, help="mpnet embeddings of corpus.csv (.npy)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--report", type=Path, default=REPO / "results/tier1/m3/labels_rebuild.csv")
    ap.add_argument("--check-only", action="store_true", help="compare, write nothing")
    a = ap.parse_args()
    provide_memory_pressure()

    emb, emb_source = unit_embeddings(a.run, a.emb, a.device)
    from tier1 import crr
    rows, ok = [], True
    for seed in SEEDS:
        folder = a.run / "rounds" / a.cfg / "r1" / f"seed{seed}"
        dims = json.loads((folder / "dimensions.json").read_text(encoding="utf-8"))
        owner, texts = sub_texts(dims)
        sub_emb = crr.encode("mpnet", texts, "query", device=a.device)
        labels = np.array(owner)[(emb @ sub_emb.T).argmax(1)]
        for i, d in enumerate(dims):
            n = int((labels == i).sum())
            rows.append({"seed": seed, "dimension": d["label"], "check": "units per dimension",
                         "recorded": int(d["n_units"]), "rebuilt": n, "equal": n == int(d["n_units"])})
        if seed == 0:
            n, diff = silver_seed0(a.run, dims, labels)
            rows.append({"seed": 0, "dimension": "all", "check": "units with the label of tier1_silver_labels.csv",
                         "recorded": n, "rebuilt": n - diff, "equal": diff == 0})
        seed_ok = all(r["equal"] for r in rows if r["seed"] == seed)
        ok &= seed_ok
        print(f"seed {seed}: {len(dims)} dimensions, {'all checks equal' if seed_ok else 'CHECKS DIFFER'}")
        target = folder / "labels.npy"
        if not a.check_only and seed_ok:
            if target.exists():
                print(f"  {target} exists: not overwritten")
            else:
                np.save(target, labels)
                print(f"  -> {target}")
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    print(f"embeddings: {emb_source}")
    if not a.check_only:
        if a.report.exists():
            print(f"{a.report} exists: not overwritten")
        else:
            a.report.parent.mkdir(parents=True, exist_ok=True)
            report.to_csv(a.report, index=False, lineterminator="\n")
            print(f"report -> {a.report}")
    if not ok:
        print("some checks differ: labels of the seeds concerned NOT written (read the table above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
