"""Quick rule-based levels from the codebook lexicons, used by tune_m2.py as an M1 stand-in.

tune_m2.py compares M2 (NLI) with these levels on the dev sample while tuning thresholds.
They follow the codebook lexicons like M1 but are NOT the M1 scores: never report them.
(The file also held fake NLI and LLM models for tests without a GPU; nothing used them, so they were removed.)
"""
from __future__ import annotations

import re


def _has(text, words):
    """Return the words of the list that appear as whole words in the (lowercased) text."""
    return [w for w in words if re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", text)]


def rule_levels(text: str, cb: dict) -> dict:
    """M1 reference rules (codebook m1_rules), on one text."""
    L = cb["lexicons"]
    t = " ".join(text.lower().split())
    strong, proh, soft = _has(t, L["modal_strong"]), _has(t, L["modal_prohibition"]), _has(t, L["modal_soft"])
    vague = _has(t, L["vagueness_markers"])
    prec = [p for p in L["precision_markers_regex"] if re.search(p, t, re.I)]
    auth = _has(t, L["authority_subject"])
    if proh:
        s = 3
    elif strong and auth and not re.search(r"(provider|deployer|operator|developer|importer|distributor)s? (shall|must)", t):
        s = 0
    elif strong and prec and not vague:
        s = 3
    elif strong:
        s = 2
    elif soft:
        s = 1
    else:
        s = 0
    e = 3 if _has(t, L["enforcement_fine"]) else 2 if _has(t, L["enforcement_order"]) else \
        1 if _has(t, L["enforcement_supervision"]) else 0
    if s == 0 and e == 0:
        b = 0
    elif any(re.search(p, t, re.I) for p in L["scope_all_regex"]):
        b = 3
    elif _has(t, L["scope_sector"]):
        b = 1
    else:
        b = 2
    return {"strength": s, "breadth": b, "enforcement": e}


