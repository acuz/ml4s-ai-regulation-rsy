"""M1: rule-based scoring with the codebook lexicons (codebook.yaml: lexicons, m1_rules,
enforcement.law_level_backstop). English text only. Starting point: docs/tier2/m1_reference.py.

Per provision x dimension:
  relevant     dimension keyword (retrieval.bm25_keywords) in the text; otherwise all axes 0
  strength     per sentence, codebook m1_rules order; the provision takes the highest sentence level
  enforcement  enforcement_text from the lexicons; then the law-level backstop (strength >= 2 and
               enforcement_text < instrument general_enforcement -> general level, source "law")
  breadth      m1_rules order; default 2 with low confidence
  evidence     the sentence (<= 40 words around the cue) that triggered each axis
"""
from __future__ import annotations

import re

from tier2.instruments import load_codebook

SENT = re.compile(r"(?<=[.;:!?])\s+(?=\S)|\s+(?=\([a-z0-9]{1,3}\)\s)|\s+(?=[a-z0-9]{1,3}\)\s)")
MAX_EVIDENCE_WORDS = 40

# Tuning on the dev sample (2026-12-02), recorded in the codebook changelog:
# phrases that contain a lexicon word but are not that cue.
FALSE_CUES = {
    "order": [r"\bin order\b", r"\border of\b", r"\bpublic order\b", r"\bordering\b"],
    "won": [r"\bwon\b(?! \d)"],               # Korean won only before an amount
    "fine": [r"\bfine[- ]tun", r"\bdefine"],
    "monitor": [],
    "sanction": [],
}


def _word_re(w: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)")


class M1:
    def __init__(self, codebook: dict | None = None):
        self.cb = cb = codebook or load_codebook()
        L = cb["lexicons"]
        self.lex = {k: [(w, _word_re(w)) for w in v] for k, v in L.items() if not k.endswith("_regex")}
        self.rx = {k: [(p, re.compile(p, re.I)) for p in v] for k, v in L.items() if k.endswith("_regex")}
        self.false = {w: [re.compile(p, re.I) for p in ps] for w, ps in FALSE_CUES.items()}
        self.dim_kw = {d["id"]: [(w, _word_re(w)) for w in d["retrieval"]["bm25_keywords"]] for d in cb["dimensions"]}
        self.general = {i["id"]: int(i["general_enforcement"]) for i in cb["instruments"]}

    # ---------------------------------------------------------------- matching
    def has(self, text: str, lexicon: str) -> list[tuple[str, int]]:
        """Matches of a word lexicon in lower-cased text: (cue, position). Known false cues removed."""
        out = []
        for w, r in self.lex[lexicon]:
            false_spans = [fm.span() for f in self.false.get(w.lower(), []) for fm in f.finditer(text)]
            for m in r.finditer(text):
                if not any(a <= m.start() < b for a, b in false_spans):
                    out.append((w, m.start()))
        return sorted(out, key=lambda x: x[1])

    def rx_has(self, text: str, lexicon: str) -> list[tuple[str, int]]:
        return sorted(((p, m.start()) for p, r in self.rx[lexicon] for m in r.finditer(text)), key=lambda x: x[1])

    # ---------------------------------------------------------------- axes
    def sentence_strength(self, s: str) -> tuple[int, str]:
        t = s.lower()
        strong, proh, soft = self.has(t, "modal_strong"), self.has(t, "modal_prohibition"), self.has(t, "modal_soft")
        if not (strong or proh or soft):
            return 0, "no modal"
        if proh:
            return 3, "prohibition"
        if strong and self.has(t, "authority_subject") and not re.search(
                r"\b(provider|deployer|operator|developer|importer|distributor|platform|controller|processor)s? "
                r"(shall|must)", t):
            return (1, "soft modal") if soft else (0, "authority duty only")
        if strong and self.rx_has(t, "precision_markers_regex") and not self.has(t, "vagueness_markers"):
            return 3, "strong modal + precision"
        if strong:
            return 2, "strong modal"
        return 1, "soft modal"

    def strength(self, sents: list[str]) -> tuple[int, str, set]:
        scored = [(self.sentence_strength(s), s) for s in sents]
        (level, rule), sent = max(scored, key=lambda x: x[0][0])
        fired = {r for (lv, r), _ in scored if lv == level and lv > 0}
        return level, (sent if level else ""), fired

    def enforcement_text(self, sents: list[str]) -> tuple[int, str, int]:
        hits = {}
        for level, lex in ((3, "enforcement_fine"), (2, "enforcement_order"), (1, "enforcement_supervision")):
            for s in sents:
                if self.has(s.lower(), lex):
                    hits.setdefault(level, s)
        if not hits:
            return 0, "", 0
        top = max(hits)
        return top, hits[top], len(hits)

    def breadth(self, sents: list[str], strength: int, enf: int, fallback: str) -> tuple[int, str, str]:
        if strength == 0 and enf == 0:
            return 0, "", "rule"
        for level, finder in ((3, lambda t: self.rx_has(t, "scope_all_regex")),
                              (1, lambda t: self.has(t, "scope_sector")),
                              (2, lambda t: self.has(t, "scope_category"))):
            for s in sents:
                if finder(s.lower()):
                    return level, s, "rule"
        return 2, fallback, "default"

    # ---------------------------------------------------------------- provision
    def relevant(self, text: str, dim: str) -> bool:
        t = text.lower()
        if any(r.search(t) for _, r in self.dim_kw[dim]):
            return True
        # codebook worked example: a sanction-only provision is relevant to D09 (supervisory powers)
        return dim == "D09" and bool(self.has(t, "enforcement_fine") or self.has(t, "enforcement_order"))

    def score(self, text: str, dim: str, instrument_id: str) -> dict:
        sents = [s for s in SENT.split(" ".join(text.split())) if s.strip()] or [text]
        if not self.relevant(text, dim):
            return self._row(False, 0, 0, 0, 0, "text", "", "", "", "medium", "no dimension keyword")
        s, s_ev, s_rules = self.strength(sents)
        e_text, e_ev, e_levels = self.enforcement_text(sents)
        b, b_ev, b_how = self.breadth(sents, s, e_text, s_ev or e_ev)
        e, source = e_text, "text"
        general = self.general.get(instrument_id, 0)
        if s >= 2 and e_text < general:
            e, source = general, "law"
        if b_how == "default":
            conf = "low"
        elif len(s_rules) <= 1 and e_levels <= 1:
            conf = "high"
        else:
            conf = "medium"
        notes = "breadth default" if b_how == "default" else ""
        cues = lambda *lex: [w for k in lex for w, _ in self.lex[k]]  # noqa: E731
        ev_s = evidence(s_ev, s, cues("modal_prohibition", "modal_strong", "modal_soft"))
        ev_b = evidence(b_ev, b, cues("scope_sector", "scope_category") + ["ai system", "provider", "deployer"])
        ev_e = evidence(e_ev, e_text, cues("enforcement_fine", "enforcement_order", "enforcement_supervision"))
        return self._row(True, s, b, e, e_text, source, ev_s, ev_b, ev_e, conf, notes)

    @staticmethod
    def _row(relevant, s, b, e, e_text, source, ev_s, ev_b, ev_e, conf, notes) -> dict:
        return {"relevant": relevant, "strength": s, "breadth": b, "enforcement": e, "enforcement_text": e_text,
                "enforcement_source": source, "evidence_strength": ev_s, "evidence_breadth": ev_b,
                "evidence_enforcement": ev_e, "confidence": conf, "notes": notes}


def evidence(sentence: str, level: int, cues: list[str] | None = None) -> str:
    """At most MAX_EVIDENCE_WORDS words of the triggering sentence, centred on the first cue found
    (a substring of the provision after whitespace normalisation)."""
    if not level or not sentence:
        return ""
    words = sentence.split()
    if len(words) <= MAX_EVIDENCE_WORDS:
        return " ".join(words)
    low = sentence.lower()
    pos = min((m.start() for c in (cues or []) for m in [re.search(re.escape(c.lower()), low)] if m), default=0)
    at = len(low[:pos].split())
    start = max(0, min(at - 10, len(words) - MAX_EVIDENCE_WORDS))
    return " ".join(words[start:start + MAX_EVIDENCE_WORDS])
