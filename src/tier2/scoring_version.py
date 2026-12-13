"""Version of the Tier 2 scoring rules: v3 (final; 11 Dec, after the V13 expert check) or v2 (frozen scores of
7-8 Dec, deck of 9 Dec, kept as an option).

The two versions differ in where the law-level enforcement backstop is applied and in the M1 rule switches.
Codebook changelog 2026-12-11 and 2026-12-12.

  v2  Enforcement: a provision with strength >= 2 gets at least its instrument's general enforcement level
      (codebook enforcement.law_level_backstop, enforcement_source = "law"); enforcement_text keeps its own level.
      M1 rules: the frozen rules v2 (M1() defaults).
  v3  Enforcement: each provision keeps its own level (enforcement = enforcement_text, source "text"); the law level
      is applied once, at aggregation (scripts/tier2/index_and_stri.py, src/tier2/validate.py V8), which gives the
      same index. M1 rules: the frozen rules v3 switches (M1_V3 below: binding gate, extra relevance keywords,
      narrow D07, text cleaning, no law level per provision).

Choose with the environment variable TIER2_VERSION (default v3), or the --version option of the entry points
(src/tier2/m2_nli.py, scripts/kuma/llm_vllm_a.py, scripts/tier2/run_m1.py, m1_try.py), which sets it.
The aggregation (index, V8) is the same code for both: on v2 scores the law level is already in each provision,
so applying it again changes nothing (checked 11 Dec: identical outputs).
"""
from __future__ import annotations

import os

VERSIONS = ("v2", "v3")
DEFAULT = "v3"
ENV = "TIER2_VERSION"

# frozen rules v3 (data/processed/tier2/scores_rules_v3/test/final/snapshot/switches.json, try6 of 11 Dec)
M1_V3 = {"law_level_enforcement": False, "binding_gate": True, "clean_text": True, "extra_keywords": True,
         "narrow_d07": True}


def current() -> str:
    """The version in use: TIER2_VERSION, default v3."""
    v = os.environ.get(ENV, DEFAULT)
    if v not in VERSIONS:
        raise ValueError(f"{ENV}={v!r}: expected one of {VERSIONS}")
    return v


def set_version(v: str | None) -> str:
    """Set the version for this process (the --version option of an entry point); None keeps the current one."""
    if v is not None:
        if v not in VERSIONS:
            raise ValueError(f"version {v!r}: expected one of {VERSIONS}")
        os.environ[ENV] = v
    return current()


def law_level_per_provision() -> bool:
    """v2: the law-level backstop is applied to each provision when it is scored; v3: only at aggregation."""
    return current() == "v2"


def m1_switches(version: str | None = None) -> dict:
    """Keyword arguments of tier2.m1_rules.M1 for a version: {} = the frozen rules v2."""
    return dict(M1_V3) if (version or current()) == "v3" else {}
