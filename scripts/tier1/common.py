"""Shared helpers for the Tier 1 result scripts of part B (corpus, clustering, choice of k, baselines).

Imported by the scripts of scripts/tier1/; not run on its own. It holds the "never overwrite" rules, the run
sidecar (command, seed, git commit), small statistics helpers and the grid matching rule of crr.validate.

The scripts only READ the Tier 1 code in src/ (crr.py, approaches.py, data.py): no method is changed.
Every script writes into a folder given on the command line and never overwrites a file that exists
(use --force to allow it explicitly).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEED = 0


def provide_memory_pressure() -> None:
    """Put a stand-in for the macOS tool `memory_pressure` on PATH when it is missing (Linux: Kuma, Colab).

    src/data.py check_resources() calls it before loading a model; the Tier 1 notebook does the same, so the Tier 1
    code is not edited. Call it in main() of a script that loads a model through src/ (build_runs, baselines).
    """
    if shutil.which("memory_pressure") is not None:
        return
    shim = Path(os.environ.get("TMPDIR", "/tmp")) / f"mp_shim_{os.getuid() if hasattr(os, 'getuid') else 0}"
    shim.mkdir(parents=True, exist_ok=True)
    (shim / "memory_pressure").write_text('#!/bin/sh\necho "System-wide memory free percentage: 50%"\n')
    (shim / "memory_pressure").chmod(0o755)
    os.environ["PATH"] = f"{shim}{os.pathsep}{os.environ['PATH']}"


def out_file(path: Path, force: bool = False) -> Path:
    """Refuse to overwrite an existing result (plan rule: always write to a new place)."""
    path = Path(path)
    if path.exists() and not force:
        raise SystemExit(f"{path} exists: not overwritten (choose a new --out folder or pass --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def tracked_in_git(path: Path) -> bool:
    """True if `path` is a file committed in this repository (`git ls-files`). False without git (copied folder)."""
    import subprocess
    try:
        rel = Path(path).resolve().relative_to(ROOT)
        r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(rel)],
                           capture_output=True, text=True)
    except (OSError, ValueError):
        return False
    return r.returncode == 0


def may_rebuild(path: Path, force: bool = False) -> bool:
    """Rule for the rebuilt Tier 1 inputs (corpus, embeddings, clusters under data/processed/tier1/rebuild/):
    - missing file                -> built;
    - existing file NOT in git    -> rebuilt (a local copy: the code in the repo is the reference);
    - existing file in git        -> kept, unless --force (a committed input is never replaced by accident)."""
    path = Path(path)
    if not path.exists() or not tracked_in_git(path):
        return True
    if force:
        print(f"rebuilt {path} (in git, --force given)")
        return True
    print(f"kept {path} (in git; pass --force to rebuild it)")
    return False


def write_run_info(target: Path, argv: list[str], extra: dict | None = None):
    """Sidecar <target>.command.json (or <folder>/command.json): exact command, seed and git commit.
    A sidecar that already exists is kept and a numbered one is written next to it."""
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    info = {"command": "python " + " ".join(argv), "seed": SEED, "git_commit": commit, **(extra or {})}
    target = Path(target)
    p = target / "command.json" if target.is_dir() else target.with_name(target.stem + ".command.json")
    i = 1
    while p.exists():
        p = p.with_name(p.name.replace(".json", "").rstrip("0123456789_") + f"_{i}.json")
        i += 1
    p.write_text(json.dumps(info, indent=1))


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks of `chunk` bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def pairwise_ari(labels: list[np.ndarray]) -> list[float]:
    """Return the adjusted Rand index of every pair of label vectors."""
    from sklearn.metrics import adjusted_rand_score
    return [float(adjusted_rand_score(a, b)) for a, b in itertools.combinations(labels, 2)]


def mean_std(xs) -> tuple[float, float, float, float]:
    """Return (mean, sample std, min, max) of `xs`; std is 0 for one value and all are NaN for none."""
    xs = np.asarray(list(xs), dtype=float)
    if xs.size == 0:
        return (np.nan,) * 4
    return float(xs.mean()), float(xs.std(ddof=1)) if xs.size > 1 else 0.0, float(xs.min()), float(xs.max())


def purity(units: pd.DataFrame, labels: np.ndarray, col: str = "source") -> float:
    """Same definition as src/tier1/crr.py: size-weighted share of the dominant `col` value in each group."""
    keep = labels >= 0
    g = units[keep].assign(dim=labels[keep]).groupby("dim")[col]
    return float((g.agg(lambda s: s.value_counts(normalize=True).iloc[0]) * g.size()).sum() / keep.sum())


# ---------------------------------------------------------------- grid matching (same rule as crr.validate)
def grid_scores(texts: list[str], encode_fn) -> list[dict]:
    """Recall / precision of a list of dimension descriptions against the validation grid, at levels 11 / 18 / 23
    and thresholds 0.4 / 0.5 / 0.6, with the matching rule of src/tier1/crr.py (each dimension -> its single best
    grid item, kept if cosine >= threshold)."""
    from tier1 import crr
    leaves = [x for l in crr.GRID.values() for x in l]
    grid = {"11": [f"{g}: {', '.join(l)}" for g, l in crr.GRID.items()], "18": crr.GRID_18, "23": leaves}
    rows = []
    e = encode_fn(texts) if texts else None
    for level, items in grid.items():
        ge = encode_fn(items)
        for t in crr.THRESHOLDS:
            if e is None:
                rows.append({"level": level, "threshold": t, "dims": 0, "recall": 0.0, "precision": np.nan})
                continue
            sim = ge @ e.T
            best, best_sim = sim.argmax(0), sim.max(0)
            att = best_sim >= t
            rows.append({"level": level, "threshold": t, "dims": len(texts),
                         "recall": len(set(best[att])) / len(items), "precision": float(att.mean())})
    return rows
