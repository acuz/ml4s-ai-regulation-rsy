"""Format check of the shared Tier 2 files (00_common_base): run it before sharing any output.

    python src/tier2/format_check.py provisions data/processed/tier2/provisions_v3/provisions.csv
    python src/tier2/format_check.py scores scores_rules.csv --provisions .../provisions.csv
Exit code 1 and a list of problems if the file does not pass.

This is a file-level check (exact column order, id formats, evidence substrings); common.check_scores is the
row-level V1 check used inside the methods. SCORE_COLUMNS, METHODS and normalise() defined here are also imported
by other modules (m3_ws.py, llm_scoring.py, validate.py).
"""
from __future__ import annotations

import argparse
import re
import sys

import pandas as pd

PROVISION_COLUMNS = ["provision_id", "instrument_id", "jurisdiction", "dimension", "rank", "text_en",
                     "text_original", "language", "score_bm25", "score_dense", "score_hybrid"]
SCORE_COLUMNS = ["provision_id", "dimension", "method", "relevant", "strength", "breadth", "enforcement",
                 "enforcement_text", "enforcement_source", "evidence_strength", "evidence_breadth",
                 "evidence_enforcement", "confidence", "notes"]
METHODS = {"rules", "nli", "ws", "qwen", "llama", "mistral",
           # trivial baselines (scripts/tier2/baselines.py, task A4): only to show what the checks reject
           "constant", "bm25_rank", "random"}
DIM = re.compile(r"D(0[1-9]|1[01])")
PID = re.compile(r"[A-Z0-9_]+_p\d{4}")
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalise(text: str) -> str:
    """Whitespace, quotes and case normalised (codebook evidence rule; case added 2026-12-03, see changelog)."""
    return " ".join(str(text).translate(QUOTES).split()).casefold()


def check_provisions(df: pd.DataFrame, k: int = 5) -> list[str]:
    """Return the list of problems of a provisions table (empty list = it passes).

    Checks the columns, id formats, duplicates, empty texts, missing originals of translated rows, at most `k`
    rows per instrument x dimension, and ranks 1..n inside each instrument x dimension."""
    p = []
    if list(df.columns) != PROVISION_COLUMNS:
        return [f"columns {list(df.columns)} != {PROVISION_COLUMNS}"]
    if not df.provision_id.str.fullmatch(PID).all():
        p.append("bad provision_id format")
    if not df.dimension.str.fullmatch(DIM).all():
        p.append("bad dimension id")
    if df.duplicated(["provision_id", "dimension"]).any():
        p.append("duplicate provision x dimension rows")
    if not df.apply(lambda r: r.provision_id.startswith(r.instrument_id + "_p"), axis=1).all():
        p.append("provision_id does not start with its instrument_id")
    if (df.text_en.str.strip() == "").any():
        p.append("empty text_en")
    other = df[df.language != "en"]
    if (other.text_original.str.strip() == "").any():
        p.append("non-English provision without text_original")
    sizes = df.groupby(["instrument_id", "dimension"]).size()
    if (sizes > k).any():
        p.append(f"more than {k} rows for some instrument x dimension")
    if df["rank"].notna().all():
        ranks = df.groupby(["instrument_id", "dimension"])["rank"].apply(lambda r: sorted(r) == list(range(1, len(r) + 1)))
        if not ranks.all():
            p.append("ranks are not 1..n inside some instrument x dimension")
    return p


def check_scores(df: pd.DataFrame, prov: pd.DataFrame | None = None) -> list[str]:
    """Return the list of problems of a scores table (empty list = it passes).

    With `prov`, also checks that the rows match the provisions and that every score > 0 has an evidence
    substring of the provision text (for enforcement, the provision-level score enforcement_text is used)."""
    p = []
    if list(df.columns) != SCORE_COLUMNS:
        return [f"columns {list(df.columns)} != {SCORE_COLUMNS}"]
    if df.duplicated(["provision_id", "dimension"]).any():
        p.append("duplicate provision x dimension rows")
    if not set(df.method) <= METHODS or df.method.nunique() != 1:
        p.append(f"method must be one of {sorted(METHODS)}, one per file")
    for axis in ("strength", "breadth", "enforcement", "enforcement_text"):
        v = pd.to_numeric(df[axis], errors="coerce")
        if v.isna().any() or not v.isin([0, 1, 2, 3]).all() or not (v == v.round()).all():
            p.append(f"{axis} not an integer 0-3")
    if not df.relevant.astype(str).str.lower().isin(["true", "false"]).all():
        p.append("relevant not boolean")
    if not df.enforcement_source.isin(["text", "law"]).all():
        p.append("enforcement_source not text|law")
    if not df.confidence.isin(["high", "medium", "low"]).all():
        p.append("confidence not high|medium|low")
    if prov is not None:
        keys = set(zip(prov.provision_id, prov.dimension))
        got = set(zip(df.provision_id, df.dimension))
        if got != keys:
            p.append(f"rows differ from provisions: {len(keys - got)} missing, {len(got - keys)} extra")
        text = dict(zip(prov.provision_id, prov.text_en))
        for axis in ("strength", "breadth", "enforcement"):
            col = f"evidence_{axis}"
            score = df["enforcement_text" if axis == "enforcement" else axis].astype(int)
            ev = df[col].fillna("").astype(str)
            bad = [(pid, e) for pid, e, s in zip(df.provision_id, ev, score)
                   if s > 0 and (not e.strip() or normalise(e) not in normalise(text.get(pid, "")))]
            if bad:
                p.append(f"{col}: {len(bad)} scores > 0 without an evidence substring (e.g. {bad[0][0]})")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["provisions", "scores"])
    ap.add_argument("file")
    ap.add_argument("--provisions", help="provisions.csv the scores refer to")
    a = ap.parse_args()
    df = pd.read_csv(a.file, keep_default_na=False, na_values=[""])
    df = df.fillna({c: "" for c in df.columns if df[c].dtype == object})
    if a.kind == "provisions":
        problems = check_provisions(df)
    else:
        prov = pd.read_csv(a.provisions, keep_default_na=False) if a.provisions else None
        problems = check_scores(df, prov)
    print("\n".join(f"FAIL: {x}" for x in problems) or f"OK: {a.file} ({len(df)} rows)")
    sys.exit(1 if problems else 0)
