"""Shared helpers for Tier 2: codebook access, file formats, evidence rules and resumable CSV writing.

All methods and validate.py use these helpers, so that every method follows the same rules.
What lives here, and why it is shared:
  * load_codebook / dimension_info  -> every method reads the same frozen codebook.
  * SCORE_COLUMNS / PROVISION_COLUMNS -> the common file formats (00_common_base).
  * normalize / evidence_ok          -> ONE definition of "the evidence is in the text" (V2).
  * split_sentences / clip_words      -> evidence spans that are exact substrings, <= 40 words.
  * apply_backstop                    -> ONE implementation of the "penalties in another article" rule (D8).
  * check_scores                      -> the V1 format check, run before sharing any scores file.
  * ResumableCSV                      -> append row by row, skip pairs already done (Colab disconnections).
  * calibration_provisions            -> the 8 codebook examples as a provisions file (V3, D14).
    (The `check_scores` here is the V1 check on a scores frame; format_check.py has a separate file-level check.)

Random seed 0 everywhere.
"""
from __future__ import annotations

import csv
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

from tier2.scoring_version import law_level_per_provision

HERE = Path(__file__).resolve().parent
# The frozen codebook (the source of truth, see CLAUDE.md). Until 11 Dec this pointed to a copy next to this file,
# which was never in git and was an older draft; the final runs always passed --codebook docs/tier2/codebook.yaml.
DEFAULT_CODEBOOK = HERE.parents[1] / "docs" / "tier2" / "codebook.yaml"
SEED = 0

AXES = ("strength", "breadth", "enforcement")
LEVELS = (0, 1, 2, 3)
METHODS = ("rules", "nli", "ws", "qwen", "llama", "mistral")
CONFIDENCE = ("high", "medium", "low")
MAX_EVIDENCE_WORDS = 40

PROVISION_COLUMNS = [
    "provision_id", "instrument_id", "jurisdiction", "dimension", "rank",
    "text_en", "text_original", "language", "score_bm25", "score_dense", "score_hybrid",
]
SCORE_COLUMNS = [
    "provision_id", "dimension", "method", "relevant",
    "strength", "breadth", "enforcement", "enforcement_text", "enforcement_source",
    "evidence_strength", "evidence_breadth", "evidence_enforcement",
    "confidence", "notes",
]


# --------------------------------------------------------------------------- codebook
def load_codebook(path: str | os.PathLike | None = None) -> dict:
    """Load the codebook YAML (default: docs/tier2/codebook.yaml) and return it as a dict."""
    with open(path or DEFAULT_CODEBOOK, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dimension_info(cb: dict, dim_id: str) -> dict:
    """Return the codebook entry of dimension `dim_id` (e.g. "D08"); raise KeyError if it does not exist."""
    for d in cb["dimensions"]:
        if d["id"] == dim_id:
            return d
    raise KeyError(f"unknown dimension {dim_id}")


def instruments(cb: dict) -> pd.DataFrame:
    """Return the codebook instruments as a DataFrame indexed by instrument id."""
    return pd.DataFrame(cb["instruments"]).set_index("id")


def level_hypotheses(cb: dict) -> dict[str, list[str]]:
    """{axis: [hypothesis level 0, 1, 2, 3]} from the codebook."""
    out = {}
    for axis in AXES:
        levels = sorted(cb["axes"][axis]["levels"], key=lambda l: l["level"])
        out[axis] = [l["nli_hypothesis"] for l in levels]
    return out


# --------------------------------------------------------------------------- text
_QUOTES = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "«": '"', "»": '"', "–": "-", "—": "-", "‑": "-", " ": " ",
}
_QUOTE_RE = re.compile("|".join(map(re.escape, _QUOTES)))


def normalize(text) -> str:
    """Normalise spaces, quotes and dashes (the V2 rule). Case is kept on purpose."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = _QUOTE_RE.sub(lambda m: _QUOTES[m.group(0)], t)
    return " ".join(t.split())


def n_words(text) -> int:
    """Return the number of whitespace-separated words of `text` after normalize()."""
    return len(normalize(text).split())


def evidence_ok(evidence, text, max_words: int = MAX_EVIDENCE_WORDS) -> tuple[bool, str]:
    """(ok, reason). ok when the evidence is a non-empty substring of the text and <= max_words."""
    ev = normalize(evidence)
    if not ev:
        return False, "missing"
    if n_words(ev) > max_words:
        return False, "too_long"
    if ev not in normalize(text):
        return False, "not_in_text"
    return True, "ok"


_SENT_END = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[A-Z0-9“])|\n+")


def split_sentences(text: str) -> list[str]:
    """Split into sentences; every piece is an exact substring of `text` (stripped)."""
    text = str(text or "")
    pieces, start = [], 0
    for m in _SENT_END.finditer(text):
        piece = text[start:m.start()].strip()
        if piece:
            pieces.append(piece)
        start = m.end()
    last = text[start:].strip()
    if last:
        pieces.append(last)
    return pieces or ([text.strip()] if text.strip() else [])


def clip_words(span: str, max_words: int = MAX_EVIDENCE_WORDS) -> str:
    """Shorten a span to <= max_words, staying an exact substring.
    First try the clause (cut at ; or :) that keeps the most words under the limit, else the first words."""
    span = span.strip()
    if n_words(span) <= max_words:
        return span
    clauses = [c.strip() for c in re.split(r"(?<=[;:])\s+", span) if c.strip()]
    fitting = [c for c in clauses if n_words(c) <= max_words]
    if fitting:
        return max(fitting, key=n_words)
    m = list(re.finditer(r"\S+", span))
    return span[: m[max_words - 1].end()]


def safe_int(x, default: int = 0) -> int:
    """Convert `x` to an int (via float, so "2.0" works); return `default` if it cannot be converted."""
    try:
        v = int(float(x))
    except (TypeError, ValueError):
        return default
    return v


# --------------------------------------------------------------------------- files
def read_provisions(path) -> pd.DataFrame:
    """Read a provisions CSV and return it with every PROVISION_COLUMNS column present.

    provision_id, dimension and text_en are required; other missing columns are added as NA, and empty
    text_original / language are filled with "" / "en"."""
    df = pd.read_csv(path, dtype={"provision_id": str, "dimension": str})
    missing = [c for c in ("provision_id", "dimension", "text_en") if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for c in PROVISION_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    df["text_original"] = df["text_original"].fillna("")
    df["language"] = df["language"].fillna("en")
    return df


def read_scores(path) -> pd.DataFrame:
    """Read a scores CSV: text columns as strings ("" when empty) and `relevant` as True / False / NA."""
    df = pd.read_csv(path, dtype={"provision_id": str, "dimension": str}, keep_default_na=False,
                     na_values=[""])
    for c in ("evidence_strength", "evidence_breadth", "evidence_enforcement", "notes",
              "enforcement_source", "confidence"):
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    if "relevant" in df.columns:
        df["relevant"] = df["relevant"].map(_to_bool)
    return df


def _to_bool(x):
    """Convert a cell to True / False (accepts true/false, 1/0, yes/no, any case); return pd.NA otherwise."""
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return pd.NA


class ResumableCSV:
    """Append rows to a CSV and remember which (provision_id, dimension) pairs are done.

    with ResumableCSV(out, SCORE_COLUMNS) as w:
        for row in ...:
            if w.done(pid, dim): continue
            w.write(row)
    """

    def __init__(self, path, columns, key=("provision_id", "dimension")):
        """Read the keys already written in `path` (if it exists) and create its folder if needed."""
        self.path, self.columns, self.key = Path(path), list(columns), key
        self._done = set()
        if self.path.exists() and self.path.stat().st_size > 0:
            prev = pd.read_csv(self.path, dtype=str, usecols=list(key))
            self._done = set(map(tuple, prev[list(key)].values.tolist()))
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        """Open the file in append mode and write the header only if the file is new or empty."""
        new = not self.path.exists() or self.path.stat().st_size == 0
        self._f = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self.columns, extrasaction="ignore")
        if new:
            self._w.writeheader()
        return self

    def __exit__(self, *exc):
        """Close the file (exceptions are not suppressed)."""
        self._f.close()

    def done(self, *key) -> bool:
        """Return True if the row with this key (compared as strings) is already in the file."""
        return tuple(str(k) for k in key) in self._done

    @property
    def n_done(self) -> int:
        """Number of keys already written (from the previous runs and this one)."""
        return len(self._done)

    def write(self, row: dict):
        """Append one row, flush it to disk at once, and mark its key as done."""
        self._w.writerow(row)
        # flush after every row so that a crash or a Colab disconnection loses at most one row
        self._f.flush()
        self._done.add(tuple(str(row[k]) for k in self.key))


# --------------------------------------------------------------------------- backstop (D8)
def apply_backstop(row: dict, instrument_id, cb: dict) -> dict:
    """Codebook enforcement.law_level_backstop, version of tier2/scoring_version.py (TIER2_VERSION).

    row["enforcement_text"] must hold the provision-level score.
    v2: if strength >= 2 and the instrument's general_enforcement is higher,
    enforcement := general_enforcement, source = "law". Unknown instrument -> no backstop.
    v3 (default, see scoring_version.DEFAULT): enforcement = the provision level (source "text");
    the law level is applied at aggregation. Non-relevant rows never get the backstop.
    Returns the same dict, modified in place.
    """
    e_text = safe_int(row.get("enforcement_text", row.get("enforcement", 0)))
    row["enforcement_text"] = e_text
    row["enforcement"], row["enforcement_source"] = e_text, "text"
    if not law_level_per_provision() or not row.get("relevant", True):
        return row
    gen = {i["id"]: i.get("general_enforcement", 0) for i in cb["instruments"]}.get(instrument_id)
    if gen is not None and safe_int(row.get("strength")) >= 2 and e_text < gen:
        row["enforcement"], row["enforcement_source"] = int(gen), "law"
    return row


# --------------------------------------------------------------------------- V1 format check
def check_scores(scores: pd.DataFrame, provisions: pd.DataFrame | None = None,
                 method: str | None = None) -> tuple[pd.Series, dict]:
    """V1. Returns (valid mask per row, report dict).

    A row is invalid when: a column is missing, a score is not an integer 0-3, relevant is not
    true/false, a non-relevant row has a score > 0, confidence is not high/medium/low,
    the method name is wrong, it duplicates an earlier (provision_id, dimension) row, or the
    model output could not be parsed (notes start with 'json_failed').
    """
    missing_cols = [c for c in SCORE_COLUMNS if c not in scores.columns]
    if missing_cols:
        return pd.Series(False, index=scores.index), {"missing_columns": missing_cols,
                                                       "n_rows": len(scores), "n_valid": 0}
    ok = pd.Series(True, index=scores.index)
    reasons = {}

    def flag(mask, name):
        """Count the rows of `mask` under `name` in the report and mark them invalid (NA counts as invalid)."""
        nonlocal ok
        mask = mask.fillna(True) if hasattr(mask, "fillna") else mask
        reasons[name] = int(mask.sum())
        ok &= ~mask

    for c in ("strength", "breadth", "enforcement", "enforcement_text"):
        v = pd.to_numeric(scores[c], errors="coerce")
        flag(~(v.isin(LEVELS)), f"bad_{c}")
    rel = scores["relevant"].map(_to_bool)
    flag(rel.isna(), "bad_relevant")
    nonrel = rel.eq(False).fillna(False)
    any_pos = sum(pd.to_numeric(scores[c], errors="coerce").fillna(0) > 0 for c in AXES) > 0
    flag(nonrel & any_pos, "nonrelevant_with_score")
    flag(~scores["confidence"].astype(str).isin(CONFIDENCE), "bad_confidence")
    if method:
        flag(scores["method"].astype(str) != method, "bad_method")
    flag(scores.duplicated(["provision_id", "dimension"], keep="first"), "duplicate_pair")
    flag(scores["notes"].astype(str).str.startswith("json_failed"), "json_failed")

    report = {"n_rows": len(scores), "n_valid": int(ok.sum()), **reasons}
    if provisions is not None:
        want = set(map(tuple, provisions[["provision_id", "dimension"]].astype(str).values.tolist()))
        have = set(map(tuple, scores[["provision_id", "dimension"]].astype(str).values.tolist()))
        report["missing_pairs"] = len(want - have)
        report["unknown_pairs"] = len(have - want)
    return ok, report


# --------------------------------------------------------------------------- calibration (V3)
REAL_CALIB = HERE / "calibration_real.yaml"
CALIB_SETS = ("codebook", "real", "real_tune", "real_test")


def _calib_examples(cb: dict, which: str = "codebook") -> list[dict]:
    """codebook = the 8 constructed examples of the codebook; real* = calibration_real.yaml
    (18 verbatim provisions, split tune/test; proposal to be validated by the team)."""
    if which == "codebook":
        return [{"id": f"CALIB_p{i:04d}", "instrument_id": "CALIB", **ex}
                for i, ex in enumerate(cb["examples_calibration"], 1)]
    if which not in CALIB_SETS:
        raise ValueError(f"which must be one of {CALIB_SETS}")
    exs = yaml.safe_load(open(REAL_CALIB, encoding="utf-8"))["examples"]
    if which != "real":
        exs = [e for e in exs if e["split"] == which.split("_")[1]]
    return exs


def calibration_provisions(cb: dict, which: str = "codebook") -> pd.DataFrame:
    """The calibration examples as a provisions table. Every method scores it:
    codebook -> scores_<method>_calib.csv (V3) ; real_test -> scores_<method>_calibreal.csv (V3-real)."""
    rows = [{"provision_id": e["id"], "instrument_id": e.get("instrument_id", "CALIB"),
             "jurisdiction": "CALIB", "dimension": e["dimension"], "rank": 1, "text_en": e["text"],
             "text_original": "", "language": "en"} for e in _calib_examples(cb, which)]
    df = pd.DataFrame(rows)
    for c in PROVISION_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    return df[PROVISION_COLUMNS]


def calibration_gold(cb: dict, which: str = "codebook") -> pd.DataFrame:
    """Return the gold levels of the calibration examples: one row per example (provision_id, dimension, axes)."""
    return pd.DataFrame([{"provision_id": e["id"], "dimension": e["dimension"], **e["gold"]}
                         for e in _calib_examples(cb, which)])


def empty_score_row(pid, dim, method, notes="") -> dict:
    """Return a "not relevant" score row (all levels 0, no evidence, confidence high) in the SCORE_COLUMNS format."""
    return {"provision_id": pid, "dimension": dim, "method": method, "relevant": False,
            "strength": 0, "breadth": 0, "enforcement": 0, "enforcement_text": 0,
            "enforcement_source": "text", "evidence_strength": "", "evidence_breadth": "",
            "evidence_enforcement": "", "confidence": "high", "notes": notes}
