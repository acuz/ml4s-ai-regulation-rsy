"""Reference implementation of M1 (rules) from codebook.yaml. Usage: score(text) -> dict."""
import re, yaml
CB = yaml.safe_load(open(__file__.replace("m1_reference.py", "codebook.yaml")))
L = CB["lexicons"]

def _has(text, words):
    return [w for w in words if re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", text)]

def _rx(text, pats):
    return [p for p in pats if re.search(p, text, re.I)]

def score(text):
    t = " ".join(text.lower().split())
    strong, proh, soft = _has(t, L["modal_strong"]), _has(t, L["modal_prohibition"]), _has(t, L["modal_soft"])
    vague, prec = _has(t, L["vagueness_markers"]), _rx(t, L["precision_markers_regex"])
    auth = _has(t, L["authority_subject"])
    if proh: s = 3
    elif strong and auth and not re.search(r"(provider|deployer|operator|developer|importer|distributor)s? (shall|must)", t): s = 0
    elif strong and prec and not vague: s = 3
    elif strong: s = 2
    elif soft: s = 1
    else: s = 0
    if _has(t, L["enforcement_fine"]): e = 3
    elif _has(t, L["enforcement_order"]): e = 2
    elif _has(t, L["enforcement_supervision"]): e = 1
    else: e = 0
    if s == 0 and e == 0: b = 0
    elif _rx(t, L["scope_all_regex"]): b = 3
    elif _has(t, L["scope_sector"]): b = 1
    elif _has(t, L["scope_category"]): b = 2
    else: b = 2
    return {"strength": s, "breadth": b, "enforcement": e}

if __name__ == "__main__":
    ok = 0; n = 0
    for ex in CB["examples_calibration"]:
        got = score(ex["text"]); gold = ex["gold"]
        for a in ("strength", "breadth", "enforcement"):
            n += 1; ok += got[a] == gold[a]
        print(got, {a: gold[a] for a in got})
    print(f"M1 agrees with the calibration examples on {ok}/{n} axis scores")
