"""Post-processing of a method's scores, tested after the V13 expert check (experiment, branch a-v13-variants).

Each function takes a scores frame in the shared format (format_check.SCORE_COLUMNS) and returns a new frame;
the input is never modified. Rows set to "not relevant" get 0 on every axis and no evidence, as V1 requires.

- provision_enforcement: enforcement = enforcement_text (what the provision itself says), without the law-level
  backstop. Every method already writes enforcement_text and enforcement_source, so no rerun is needed.
- binding_gate: rows of an instrument whose codebook `binding` is "not normative" are not relevant.
- relevance_gate: a row stays relevant only if another method (Qwen, the best on relevance in V13) also finds it
  relevant; the levels stay those of the method.
"""
from __future__ import annotations

import pandas as pd

KEY = ["provision_id", "dimension"]
AXES = ["strength", "breadth", "enforcement", "enforcement_text"]
EVIDENCE = ["evidence_strength", "evidence_breadth", "evidence_enforcement"]


def is_true(col: pd.Series) -> pd.Series:
    """`relevant` read as a boolean whatever its type in the file (True / "True")."""
    return col.astype(str).str.strip().eq("True")


def not_relevant(scores: pd.DataFrame, mask: pd.Series, why: str) -> pd.DataFrame:
    """Rows of `mask` become not relevant: 0 on every axis, no evidence, the reason added to notes."""
    out = scores.copy()
    out[AXES] = out[AXES].astype(int)  # files are read as text; levels are integers
    out["relevant"] = is_true(out.relevant) & ~mask
    out.loc[mask, AXES] = 0
    out.loc[mask, EVIDENCE] = ""
    out.loc[mask, "enforcement_source"] = "text"
    out.loc[mask, "notes"] = (out.loc[mask, "notes"].astype(str) + f"; {why}").str.strip("; ")
    return out


def provision_enforcement(scores: pd.DataFrame) -> pd.DataFrame:
    """Enforcement read from the provision only: enforcement = enforcement_text, source "text"."""
    out = scores.copy()
    out[AXES] = out[AXES].astype(int)  # files are read as text; levels are integers
    out["enforcement"] = out.enforcement_text
    out["enforcement_source"] = "text"
    out.loc[out.enforcement == 0, "evidence_enforcement"] = ""  # no score, no evidence (V2)
    return out


def binding_gate(scores: pd.DataFrame, inputs: pd.DataFrame, binding: dict[str, str]) -> pd.DataFrame:
    """Rows of a "not normative" instrument (codebook) are not relevant; `inputs` gives each row's instrument."""
    inst = scores[KEY].merge(inputs[[*KEY, "instrument_id"]].drop_duplicates(KEY), on=KEY, how="left")
    assert inst.instrument_id.notna().all(), "a scored row is not in its input file"
    mask = inst.instrument_id.map(binding).eq("not normative").to_numpy()
    return not_relevant(scores, pd.Series(mask, index=scores.index), "binding gate: not normative")


def relevance_gate(scores: pd.DataFrame, gate: pd.DataFrame) -> pd.DataFrame:
    """A row stays relevant only if the gate method judges the same provision x dimension relevant."""
    g = scores[KEY].merge(gate[KEY].assign(gate=is_true(gate.relevant)).drop_duplicates(KEY), on=KEY, how="left")
    assert g.gate.notna().all(), "a scored row has no gate score"
    mask = pd.Series(~g.gate.astype(bool).to_numpy(), index=scores.index)
    return not_relevant(scores, mask, "relevance gate: qwen not relevant")
