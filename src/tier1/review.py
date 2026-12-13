"""The Review step of CRR, as code: turn the reviewers' decisions on the consensus (rc) dimensions into the reviewed list.

Human review of the rc round as code (task A8): apply the decisions of docs/tier1/crr_review_decisions.yaml to the rc
dimensions and write the reviewed list. Same logic as notebooks/tier1.ipynb (Section 5).

    PYTHONPATH=src python -m tier1.review [--out results/tier1/m3/review/reviewed.json]

The review is not rerun by a model: the decisions (and the reviewers' wording of each output dimension) are in
the YAML. What the code guarantees is that the list is the mechanical result of those decisions on the saved rc
outputs: every rc dimension has exactly one decision, every action is allowed and consistent, an ADD cites at
least one consensus rule, and the validation grid is never read. No random choice (no seed).
"""
from __future__ import annotations

import argparse
import builtins
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
RC = REPO / "data/processed/m3/laws_nohead/rounds/mpnet_kmeans_k12/rc"
DECISIONS = REPO / "docs/tier1/crr_review_decisions.yaml"
REFERENCE = REPO / "data/reviewed/reviewed_noheadings.json"
OUT = REPO / "results/tier1/m3/review/reviewed.json"
ACTIONS = {"KEEP", "RENAME", "MERGE", "SPLIT", "DELETE", "ADD"}
# The grid lives in src/tier1/crr.py (GRID) and in the validation outputs; reading either would leak it.
GRID_MARKERS = ("crr.py", "validation_", "dimensions_tree", "matching_rule", "validate_grid")


@contextmanager
def no_grid_read(opened: list):
    """Record every file opened inside the block and fail if one of them can hold the validation grid."""
    real_open = builtins.open

    def watched(file, *args, **kwargs):
        """Log the path, refuse grid files, then call the real `open`."""
        opened.append(str(file))
        assert not any(m in str(file) for m in GRID_MARKERS), f"grid file opened during the review: {file}"
        return real_open(file, *args, **kwargs)

    builtins.open = watched  # only catches builtins.open (pathlib's read_text goes through io.open)
    try:
        yield opened
    finally:
        builtins.open = real_open
    assert "tier1.crr" not in sys.modules, "src/tier1/crr.py (which holds the grid) was imported during the review"


def rc_dimensions(rc: Path = RC) -> list[dict]:
    """The rc dimensions of the three seeds, each with the ids of its consensus rules."""
    with open(rc / "consensus_rules.json") as f:
        rule_id = {r["label"]: i for i, r in enumerate(json.load(f))}
    dims = []
    for seed_dir in sorted(rc.glob("seed*")):
        with open(seed_dir / "dimensions.json") as f:
            for d in json.load(f):
                dims.append({"seed": int(seed_dir.name[4:]), "rc_label": d["label"],
                             "rules": [rule_id[r] for r in d.get("rules", [])]})
    return dims


def load_decisions(path: Path = DECISIONS) -> dict:
    """The YAML of decisions (targets with their wording, one decision per rc dimension)."""
    with open(path) as f:
        return yaml.safe_load(f)


def check_decisions(dims: list[dict], y: dict, n_rules: int) -> None:
    """Every rc dimension has exactly one decision, and every decision is consistent with the allowed actions."""
    key = lambda x: (x["seed"], x["rc_label"])  # noqa: E731
    have = [key(d) for d in y["decisions"]]
    missing = {key(d) for d in dims} - set(have)
    extra = set(have) - {key(d) for d in dims}
    dup = {k for k in have if have.count(k) > 1}
    assert not missing and not extra and not dup, f"missing {missing}; no such rc dimension {extra}; twice {dup}"
    labels = {t["label"] for t in y["targets"]}
    rules_of = {key(d): set(d["rules"]) for d in dims}
    for d in y["decisions"]:
        a, where = d["action"], f"{key(d)}"
        assert a in ACTIONS, f"{where}: unknown action {a}"
        assert (a == "DELETE") == (not d["targets"]), f"{where}: DELETE has no target, other actions have one"
        assert set(d["targets"]) <= labels, f"{where}: target not in the target list"
        assert all(0 <= r < n_rules for r in d["rules"]), f"{where}: rule id out of range"
        if a == "ADD":  # an ADD may only come from consensus rules (md: allowed actions)
            assert d["rules"], f"{where}: an ADD must cite at least one consensus rule"
        elif a != "DELETE":  # the cited rules must be this rc dimension's own rules
            assert set(d["rules"]) <= rules_of[key(d)], f"{where}: rules {d['rules']} not in this rc dimension"


def apply_decisions(y: dict) -> list[dict]:
    """Output dimensions = the targets reached by at least one decision, in the target order."""
    reached = {t for d in y["decisions"] for t in d["targets"]}
    reached |= {d["merged_part_into"]["target"] for d in y["decisions"] if "merged_part_into" in d}
    unreached = [t["label"] for t in y["targets"] if t["label"] not in reached]
    assert not unreached, f"targets no decision leads to: {unreached}"
    return [{"label": t["label"], "definition": t["definition"], "subdimensions": t["subdimensions"]}
            for t in y["targets"]]


def compare(out: list[dict], reference: list[dict]) -> list[str]:
    """Differences in labels, definitions and sub-dimensions with the reference list (empty = identical)."""
    diffs = [f"{len(out)} dimensions vs {len(reference)} in the reference"] if len(out) != len(reference) else []
    for i, (a, b) in enumerate(zip(out, reference)):
        for k in ("label", "definition", "subdimensions"):
            if a.get(k) != b.get(k):
                diffs.append(f"dimension {i + 1} {k}: {a.get(k)!r} vs {b.get(k)!r}")
    return diffs


def review(rc: Path = RC, decisions: Path = DECISIONS) -> tuple[list[dict], list[str]]:
    """Run the whole review under the no-grid guard; return the reviewed list and the files it opened."""
    with no_grid_read([]) as opened:
        dims, y = rc_dimensions(rc), load_decisions(decisions)
        with open(rc / "consensus_rules.json") as f:
            n_rules = len(json.load(f))
        check_decisions(dims, y, n_rules)
        out = apply_decisions(y)
    return out, opened


def main():
    """Write reviewed.json (refuses to overwrite) and print the comparison with the reference list."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten")
    out, opened = review()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    with open(REFERENCE) as f:
        diffs = compare(out, json.load(f))
    print(f"{len(out)} dimensions -> {a.out}; files read: {len(opened)}, none holds the grid")
    print("identical to data/reviewed/reviewed_noheadings.json" if not diffs else "\n".join(diffs))


if __name__ == "__main__":
    main()
