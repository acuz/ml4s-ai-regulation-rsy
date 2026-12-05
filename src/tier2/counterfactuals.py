"""V7 counterfactual edits (validation_protocol.tex). Each function returns (edited text, occurrences replaced);
0 means the pattern does not occur and the provision is not eligible.
"""
from __future__ import annotations

import re

SENT = re.compile(r"(?<=[.;])\s+(?=\S)")
FINE = re.compile(r"(?<![-\w])(fines?|penalt(y|ies)|sanctions?|imprisonment)(?![-\w])", re.I)


def _sub(pattern: str, repl, text: str, flags=re.I, count=0) -> tuple[str, int]:
    return re.subn(pattern, repl, text, count=count, flags=flags)


def _case(m: re.Match, word: str) -> str:
    return word.capitalize() if m.group(0)[0].isupper() else word


def cf1(t):  # shall / must -> should
    return _sub(r"\b(shall|must)\b", lambda m: _case(m, "should"), t)


def cf2(t):  # shall / must -> may ("shall not" -> "may choose not to", so it does not become a prohibition)
    t, n1 = _sub(r"\b(shall|must) not\b", lambda m: _case(m, "may choose not to"), t)
    t, n2 = _sub(r"\b(shall|must)\b", lambda m: _case(m, "may"), t)
    return t, n1 + n2


def cf3(t):  # should -> shall
    return _sub(r"\bshould\b", lambda m: _case(m, "shall"), t)


DEADLINE = (r"\s*,?\s*\b(within|no later than|not later than|at the latest)\s+[^,.;()]{0,40}?"
            r"\b(days?|hours?|weeks?|months?|years?)\b(\s+(after|from|of)\b)?"
            r"|\s*\bat least\b(\s+(\d+|one|two|three|four|five|six|ten|once)\b(\s+\w+)?)?")


def cf4(t):  # remove the deadline or number
    return _sub(DEADLINE, "", t)


def cf5(t):  # insert "where appropriate" after the (first) modal verb
    return _sub(r"\b(shall|must)\b(?! not)", lambda m: m.group(0) + ", where appropriate,", t, count=1)


def cf6(t):  # "AI systems" -> "AI systems used in healthcare"
    return _sub(r"\bAI systems?\b(?! used in healthcare)", lambda m: m.group(0) + " used in healthcare", t, flags=0)


def cf7(t):  # "high-risk AI systems" -> "AI systems"
    return _sub(r"\bhigh[- ]risk (AI systems?)\b", lambda m: m.group(1), t)


def _fine_sentences(t):
    sents = SENT.split(t)
    hit = [i for i, s in enumerate(sents) if FINE.search(s)]
    return sents, hit


def cf8(t):  # delete the sentence(s) with the fine or penalty
    sents, hit = _fine_sentences(t)
    if not hit or len(hit) == len(sents):
        return t, 0
    return " ".join(s for i, s in enumerate(sents) if i not in hit), len(hit)


def cf9(t):  # replace the fine sentence(s) by "the authority may request information"
    sents, hit = _fine_sentences(t)
    if not hit:
        return t, 0
    out, done = [], False
    for i, s in enumerate(sents):
        if i in hit:
            if not done:
                out.append("The authority may request information.")
                done = True
        else:
            out.append(s)
    return " ".join(out), len(hit)


# id -> (edit, axis, expectation). Expectation is checked on (before, after) of the axis;
# `apart(before)` = already at the floor / ceiling for this edit: counted apart.
TRANSFORMS = {
    "CF1": (cf1, "strength", lambda b, a: a <= b - 1, lambda b: b == 0),
    "CF2": (cf2, "strength", lambda b, a: a in (0, 1), lambda b: b <= 1),
    "CF3": (cf3, "strength", lambda b, a: a >= b + 1, lambda b: b == 3),
    "CF4": (cf4, "strength", lambda b, a: a == 2, lambda b: b != 3),
    "CF5": (cf5, "strength", lambda b, a: a == 2, lambda b: b != 3),
    "CF6": (cf6, "breadth", lambda b, a: a == 1, lambda b: b <= 1),
    "CF7": (cf7, "breadth", lambda b, a: a == 3, lambda b: b == 3),
    "CF8": (cf8, "enforcement_text", lambda b, a: a < b, lambda b: b == 0),
    "CF9": (cf9, "enforcement_text", lambda b, a: a == 1, lambda b: b == 1),
}
AXES = ("strength", "breadth", "enforcement_text")
