"""Fake models for testing the pipeline WITHOUT a GPU or a download.

They follow the codebook lexicons (like M1), so the outputs are plausible, but they are NOT
results. Use them to check that the code runs and that files have the right format; never put
their outputs in the report.

  FakeNLI  - same interface as m2_nli.NLIModel (entail, n_tokens, max_tokens)
  FakeLLM  - same interface as llm_score backends (generate(list of messages) -> list of str)
"""
from __future__ import annotations

import json
import re

import numpy as np

from tier2.common import AXES, level_hypotheses, load_codebook, split_sentences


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


class FakeNLI:
    """P(entail) = 0.9 for the hypothesis of the rule-based level, 0.1-0.3 otherwise."""

    def __init__(self, cb: dict | None = None, max_tokens: int = 512, seed: int = 0):
        """Index the level and dimension hypotheses and map each M2 cue to the lexicon that fakes it."""
        self.cb = cb or load_codebook()
        self.max_tokens = max_tokens
        self.rng = np.random.default_rng(seed)
        self.hyp = {}
        for a, hs in level_hypotheses(self.cb).items():
            for lvl, h in enumerate(hs):
                self.hyp[h] = (a, lvl)
        self.dim_kw = {d["label"].lower(): [k.lower() for k in d["retrieval"]["bm25_keywords"]]
                       for d in self.cb["dimensions"]}
        # M2 v2 cues -> lexicon used to fake them
        import yaml
        from pathlib import Path
        L = self.cb["lexicons"]
        lex = {"must": ("w", L["modal_strong"]), "prohibit": ("w", L["modal_prohibition"]),
               "should": ("w", L["modal_soft"]), "precise": ("r", L["precision_markers_regex"]),
               "vague": ("w", L["vagueness_markers"]), "authority": ("w", L["authority_subject"]),
               "all_ai": ("r", L["scope_all_regex"]), "category": ("w", L["scope_category"]),
               "sector": ("w", L["scope_sector"]), "fine": ("w", L["enforcement_fine"]),
               "order": ("w", L["enforcement_order"]), "supervision": ("w", L["enforcement_supervision"])}
        cues = yaml.safe_load(open(Path(__file__).with_name("nli_cues.yaml"), encoding="utf-8"))["cues"]
        self.cue_lex = {h: lex[c] for c, hs in cues.items() if c in lex for h in ([hs] if isinstance(hs, str) else hs)}
        self.name = "fake-nli"

    def n_tokens(self, text: str) -> int:
        """Rough token count (1.3 tokens per word), enough for the window logic."""
        return int(len(text.split()) * 1.3)

    def _one(self, prem: str, hyp: str) -> float:
        """Fake P(entail) for one premise/hypothesis pair, from lexicon hits plus small noise."""
        noise = float(self.rng.uniform(0, 0.05))
        if hyp in self.cue_lex:
            kind, words = self.cue_lex[hyp]
            t = prem.lower()
            hit = any(re.search(w, t, re.I) for w in words) if kind == "r" else bool(_has(t, words))
            return 0.85 - noise if hit else 0.1 + noise
        if hyp in self.hyp:
            a, lvl = self.hyp[hyp]
            got = rule_levels(prem, self.cb)[a]
            return 0.9 - noise if got == lvl else 0.15 + 0.1 * (abs(got - lvl) == 1) + noise
        for label, kws in self.dim_kw.items():
            if label in hyp.lower():
                hits = len(_has(prem.lower(), kws))
                return min(0.95, 0.2 + 0.15 * hits) - noise
        return 0.2 + noise

    def entail(self, premises, hypotheses, mode="entail3"):
        """Score each (premise, hypothesis) pair; same signature as m2_nli.NLIModel.entail."""
        return np.array([self._one(p, h) for p, h in zip(premises, hypotheses)])


class FakeLLM:
    """Returns the JSON the shared prompt asks for, from the rule-based levels.
    With bad_every=k, every k-th answer has a wrong evidence span (to exercise the retries)."""

    def __init__(self, cb: dict | None = None, bad_every: int = 0):
        """Keep the codebook and a call counter (used to inject a bad answer every k calls)."""
        self.cb = cb or load_codebook()
        self.bad_every, self.n = bad_every, 0
        self.name = "fake-llm"

    def generate(self, conversations: list[list[dict]]) -> list[str]:
        """Answer each conversation with the JSON of the rule-based levels for its PROVISION text."""
        out = []
        for msgs in conversations:
            self.n += 1
            text = re.search(r'"""(.*?)"""', msgs[-1]["content"] if "PROVISION" in msgs[-1]["content"]
                             else next(m["content"] for m in reversed(msgs) if "PROVISION" in m["content"]),
                             re.S).group(1)
            lv = rule_levels(text, self.cb)
            sent = split_sentences(text)
            ev = " ".join(sent[0].split()[:30]) if sent else ""
            if self.bad_every and self.n % self.bad_every == 0:
                ev = "this sentence is not in the provision"
            ans = {"relevant": any(lv.values()), **lv,
                   **{f"evidence_{a}": (ev if lv[a] > 0 else "") for a in AXES},
                   "confidence": "medium"}
            out.append(json.dumps(ans))
        return out
