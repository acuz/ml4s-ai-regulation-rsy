"""M2 - zero-shot NLI scoring (owner: B): the NLI model wrapper, two scorers and the command-line entry point.

Two scorers exist. M2Scorer (v1, --hypothesis-set codebook) uses the codebook level hypotheses described in
steps 1-4 below. CueScorer (v2, --hypothesis-set cues, the DEFAULT) tests short concrete cues ("must",
"fine", "sector", ... in nli_cues.yaml) and turns them into levels with the codebook decision rules
(see cue_levels). Both write the same output format.

Idea. An NLI model reads a PREMISE (the provision) and a HYPOTHESIS (a sentence from the codebook)
and says whether the hypothesis follows from the premise: entailment / neutral / contradiction.
We use P(entailment) as "how much the provision says this".

For each provision x dimension:
  1. relevance  : P(entail | "This provision sets a rule about {dimension}") >= threshold (0.5).
                  Not relevant -> all axes 0 (V1 rule).
  2. each axis  : one hypothesis per level (codebook axes.*.levels[*].nli_hypothesis).
                  Decision rule (D2), --decision:
                    argmax   (default, codebook)  level = highest P(entail)
                    cascade  (variant D2c)        levels 1-3 only; 0 if none >= tau, else the highest
                    expected (interval variant)   E = sum_k k * p_k / sum p_k, cut at 0.5 / 1.5 / 2.5
                  Ordinal check (codebook): if P(3) and P(1) both > P(2) -> confidence low.
  3. evidence   : sentence of the provision with the highest P(entail) for the chosen level's
                  hypothesis, clipped to <= 40 words (stays an exact substring, V2).
  4. enforcement_text = provision-level enforcement; enforcement = law-level backstop (common.py, D8).
                  With the scoring version v3 (default, scoring_version.py) enforcement = enforcement_text
                  and the law level is applied only at aggregation.

Long provisions (D4): if the premise is longer than --max-tokens, it is split into windows of
whole sentences and the maximum P(entail) over windows is kept (so a fine in the last sentence is
not truncated away).

Outputs
  --output            scores_nli.csv   (common format, one row per provision x dimension)
  --output-probs      all probabilities (default: <output>_probs.csv), used for tuning and by C's
                      labeling function LF_nli (abstain when max entailment < 0.5)

Examples, from the repository root (the final runs, with their frozen settings, are in scripts/kuma/b_final.sbatch)
  T=data/processed/tier2
  python src/tier2/m2_nli.py --input $T/provisions_v3/provisions.csv --output scores_nli.csv
  python src/tier2/m2_nli.py --input $T/provisions_v3/provisions.csv --output scores_nli_original.csv --text-col text_original
  python src/tier2/m2_nli.py --calib --output scores_nli_calib.csv                                     # V3
  python src/tier2/m2_nli.py --input $T/validation_inputs/counterfactuals.csv --output scores_nli_cf.csv  # V7
  python src/tier2/m2_nli.py --input $T/validation_inputs/v5_sample.csv --output scores_nli_v5_para.csv \
      --cues-file src/tier2/nli_cues_paraphrased.yaml                                                   # V5 paraphrase
The codebook defaults to docs/tier2/codebook.yaml (--codebook to change it).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tier2.scoring_version import VERSIONS, current as scoring_version, set_version
from tier2.common import (AXES, SCORE_COLUMNS, ResumableCSV, apply_backstop, calibration_provisions,
                    clip_words, dimension_info, level_hypotheses, load_codebook, read_provisions,
                    split_sentences)

DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


# --------------------------------------------------------------------------- the model

def _version_key() -> dict:
    """The scoring version in the settings guard, only for v3: v2 settings stay as in the runs of 7-8 Dec."""
    return {"tier2_version": scoring_version()} if scoring_version() != "v2" else {}

class NLIModel:
    """Thin wrapper: entail(premises, hypotheses) -> P(entailment) for each pair (3-class softmax)."""

    def __init__(self, name: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = 16,
                 max_tokens: int = 512, use_fast: bool = False):
        """use_fast=False: the slow (sentencepiece) DeBERTa-v3 tokenizer. The fast one is converted on the
        fly and has produced wrong token ids with some transformers versions -> a model that looks 'weak'
        but is actually reading garbage. Always run sanity() after loading."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name, use_fast=use_fast)
        self.use_fast = use_fast
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        # kept in float32 on purpose: DeBERTa-v3 can overflow to NaN in fp16; the base model is fast enough
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail_id = next(i for l, i in labels.items() if l.startswith("entail"))
        self.contra_id = next(i for l, i in labels.items() if l.startswith("contra"))
        self.batch_size, self.max_tokens = batch_size, max_tokens
        self.name = name

    def sanity(self) -> pd.DataFrame:
        """Textbook NLI pairs + one legal pair. A working model gives entailment > 0.8 on the 'entailment'
        rows and contradiction > 0.8 on the 'contradiction' rows. Also checks the tokenizer round trip."""
        # kind "general": checks that the model + tokenizer work (must all pass).
        # kind "legal": diagnostic only - does the model read 'shall' as an obligation?
        pairs = [("A man is playing a guitar on stage.", "A person is playing music.", "entailment"),
                 ("A man is playing a guitar on stage.", "Nobody is playing an instrument.", "contradiction"),
                 ("A man is playing a guitar on stage.", "The man is a famous singer.", "neutral"),
                 ("Providers shall report any serious incident to the authority within 15 days.",
                  "Providers are required to report incidents.", "entailment"),
                 ("Infringements shall be subject to administrative fines of up to EUR 15 000 000.",
                  "A fine can be imposed.", "entailment")]
        enc = self.tok([p for p, _, _ in pairs], [h for _, h, _ in pairs], padding=True, truncation=True,
                       return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            pr = self.model(**enc).logits.float().softmax(-1).cpu().numpy()
        labels = {k: v.lower() for k, v in self.model.config.id2label.items()}
        rows = []
        for k, ((p, h, want), row) in enumerate(zip(pairs, pr)):
            d = {labels[i][:7]: round(float(row[i]), 3) for i in range(len(row))}
            rows.append({"kind": "legal" if k >= 3 else "general", "hypothesis": h, "expected": want, **d,
                         "ok": max(d, key=d.get) == want[:7]})
        txt = "Providers shall report any serious incident."
        back = self.tok.decode(self.tok(txt, add_special_tokens=False)["input_ids"])
        df = pd.DataFrame(rows)
        df.attrs["tokenizer_roundtrip_ok"] = " ".join(back.split()) == txt
        df.attrs["tokenizer_roundtrip"] = back
        df.attrs["works"] = bool(df[df.kind == "general"].ok.all()) and df.attrs["tokenizer_roundtrip_ok"]
        return df

    def n_tokens(self, text: str) -> int:
        """Return the number of tokens of `text` (without special tokens)."""
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def entail(self, premises: list[str], hypotheses: list[str], mode: str = "entail3") -> np.ndarray:
        """mode="entail3": P(entailment) in the 3-class softmax (codebook wording).
        mode="entail_contra": softmax over (entailment, contradiction) only, neutral ignored - the usual
        zero-shot practice (Hugging Face pipeline, multi_label=True). Abstract hypotheses are often
        'neutral', which crushes entail3 towards 0; entail_contra keeps the contrast between levels."""
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size],
                           # a single sentence longer than the token budget is cut here (windows() keeps it whole)
                           truncation="only_first", max_length=self.max_tokens, padding=True,
                           return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits.float()
            if mode == "entail_contra":
                two = logits[:, [self.entail_id, self.contra_id]].softmax(-1)
                out.append(two[:, 0].cpu().numpy())
            else:
                out.append(logits.softmax(-1)[:, self.entail_id].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


# --------------------------------------------------------------------------- scoring logic
def windows(text: str, model, max_tokens: int, hyp_budget: int = 64) -> list[str]:
    """Split a long premise into windows of whole sentences that fit in the model.

    `hyp_budget` tokens are kept free for the hypothesis. A single sentence longer than the budget stays one
    window (the tokenizer then truncates it)."""
    budget = max_tokens - hyp_budget
    if model.n_tokens(text) <= budget:
        return [text]
    out, cur = [], ""
    for s in split_sentences(text):
        cand = (cur + " " + s).strip()
        if cur and model.n_tokens(cand) > budget:
            out.append(cur)
            cur = s
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


def decide(p: np.ndarray, rule: str, tau: float) -> int:
    """Return the level (0-3) chosen by `rule` ("argmax", "cascade" or "expected") from p = P(entail) for levels 0..3.

    `tau` is used only by "cascade": the minimum P(entail) for a level 1-3 to be chosen."""
    if rule == "argmax":
        return int(np.argmax(p))
    if rule == "cascade":
        best = int(np.argmax(p[1:])) + 1
        return best if p[best] >= tau else 0
    if rule == "expected":
        w = p / p.sum() if p.sum() > 0 else np.full(4, 0.25)
        e = float((w * np.arange(4)).sum())
        return int(min(3, max(0, math.floor(e + 0.5))))
    raise ValueError(rule)


def confidence(p: np.ndarray, level: int, rule: str, tau: float) -> str:
    """Return "high" / "medium" / "low" from the margin between the two best levels (>= 0.3 / >= 0.1).

    Low if the ordinal check fails (P(3) and P(1) both above P(2)). For cascade with level 0 the margin is
    the distance between tau and the best level 1-3."""
    srt = np.sort(p)[::-1]
    margin = srt[0] - srt[1]
    if p[3] > p[2] and p[1] > p[2]:          # ordinal check of the codebook
        return "low"
    if rule == "cascade" and level == 0:
        margin = tau - p[1:].max()
    return "high" if margin >= 0.3 else "medium" if margin >= 0.1 else "low"


def levels_from_probs(pr: dict, rule: str = "argmax", tau: float = 0.5, rel_threshold: float = 0.5) -> dict:
    """Recompute the three levels from a row of *_probs.csv without re-running the model (for tuning)."""
    rel = pr["p_relevant"] >= rel_threshold
    out = {"relevant": bool(rel)}
    for a in AXES:
        p = np.array([pr[f"p_{a}_{l}"] for l in range(4)])
        out[a] = decide(p, rule, tau) if rel else 0
    return out


class M2Scorer:
    """M2 v1: score a provision x dimension with the codebook relevance and level hypotheses."""

    def __init__(self, cb: dict, model, rule: str = "argmax", tau: float = 0.5,
                 rel_threshold: float | None = None, hypotheses: dict | None = None,
                 prob_mode: str = "entail3"):
        """Store the settings; `hypotheses` (optional dict) replaces the codebook relevance / level hypotheses.

        rel_threshold=None takes the codebook relevance.nli_threshold."""
        self.cb, self.model, self.rule, self.tau, self.prob_mode = cb, model, rule, tau, prob_mode
        self.hypotheses_name = "custom" if hypotheses else "codebook"
        self.rel_threshold = cb["relevance"]["nli_threshold"] if rel_threshold is None else rel_threshold
        hyp = hypotheses or {}
        self.rel_template = hyp.get("relevance", cb["relevance"]["nli_hypothesis"])
        self.level_hyp = {a: hyp.get(a, h) for a, h in level_hypotheses(cb).items()}

    def prob_keys(self) -> list[str]:
        """Return the column names of the probabilities file (p_relevant, then p_<axis>_<level>)."""
        return ["p_relevant"] + [f"p_{a}_{l}" for a in AXES for l in range(4)]

    def settings(self) -> dict:
        """Return the settings that define a run (saved next to the output and checked when resuming)."""
        return {"model": getattr(self.model, "name", "?"), "decision": self.rule, "tau": self.tau,
                "rel_threshold": self.rel_threshold, "prob_mode": self.prob_mode,
                "hypotheses": self.hypotheses_name, **_version_key()}

    def relevance_hypothesis(self, dim: str) -> str:
        """Return the relevance hypothesis filled in with the label of dimension `dim`."""
        label = dimension_info(self.cb, dim)["label"]
        return self.rel_template.format(dimension_label_lower=label.lower(), dimension_label=label)

    def probabilities(self, text: str, dim: str) -> dict:
        """All P(entail): relevance + 4 levels x 3 axes, max over windows."""
        hyps = [self.relevance_hypothesis(dim)] + [h for a in AXES for h in self.level_hyp[a]]
        wins = windows(text, self.model, self.model.max_tokens)
        prem = [w for w in wins for _ in hyps]
        hy = [h for _ in wins for h in hyps]
        p = self.model.entail(prem, hy, self.prob_mode).reshape(len(wins), len(hyps)).max(0)
        out = {"p_relevant": float(p[0])}
        k = 1
        for a in AXES:
            for lvl in range(4):
                out[f"p_{a}_{lvl}"] = float(p[k])
                k += 1
        return out

    def evidence(self, text: str, hypothesis: str) -> str:
        """Return the sentence of `text` with the highest P(entail) for `hypothesis`, clipped to <= 40 words."""
        sents = split_sentences(text)
        if len(sents) == 1:
            return clip_words(sents[0])
        p = self.model.entail(sents, [hypothesis] * len(sents), self.prob_mode)
        return clip_words(sents[int(np.argmax(p))])

    def score(self, text: str, dim: str, pid: str = "", instrument_id=None, method: str = "nli"):
        """Score one provision x dimension; return (score row in SCORE_COLUMNS format, probabilities dict).

        Confidence is the lowest over the three axes, and low when P(relevant) is within 0.1 of the threshold."""
        probs = self.probabilities(text, dim)
        row = {"provision_id": pid, "dimension": dim, "method": method,
               "relevant": probs["p_relevant"] >= self.rel_threshold,
               "evidence_strength": "", "evidence_breadth": "", "evidence_enforcement": "",
               "notes": f"p_rel={probs['p_relevant']:.2f}"}
        confs = []
        for a in AXES:
            p = np.array([probs[f"p_{a}_{l}"] for l in range(4)])
            lvl = decide(p, self.rule, self.tau) if row["relevant"] else 0
            row[a] = lvl
            confs.append(confidence(p, lvl, self.rule, self.tau))
            if lvl > 0:
                row[f"evidence_{a}"] = self.evidence(text, self.level_hyp[a][lvl])
        order = {"low": 0, "medium": 1, "high": 2}
        if row["relevant"] and abs(probs["p_relevant"] - self.rel_threshold) < 0.1:
            confs.append("low")
        row["confidence"] = min(confs, key=order.get) if row["relevant"] else (
            "high" if probs["p_relevant"] < self.rel_threshold - 0.2 else "medium")
        row["enforcement_text"] = row["enforcement"]
        row = apply_backstop(row, instrument_id, self.cb)
        return row, probs


# --------------------------------------------------------------------------- M2 v2: concrete cues
DEFAULT_CUES = Path(__file__).resolve().parent / "nli_cues.yaml"
CUE_NAMES = ["must", "prohibit", "should", "precise", "vague", "authority",
             "all_ai", "category", "sector", "fine", "order", "supervision"]


def cue_levels(p: dict, t: float = 0.5, rel_threshold: float = 0.5) -> dict:
    """Codebook decision rules applied to cue probabilities (same order as the M1 rules).

    strength   : prohibit -> 3 ; must (not only an authority power) -> 3 if precise and not vague, else 2 ;
                 should -> 1 ; else 0
    enforcement: fine -> 3 ; order -> 2 ; supervision -> 1 ; else 0
    breadth    : 0 if strength = enforcement = 0 ; all_ai -> 3 ; sector -> 1 ; else 2 (category or default)
    Returns the levels and, for each axis, the cue that decided it (used for evidence and confidence)."""
    on = {c: p[f"p_{c}"] >= t for c in CUE_NAMES}
    rel = p["p_relevant"] >= rel_threshold
    out = {"relevant": bool(rel), "why_strength": None, "why_breadth": None, "why_enforcement": None}
    if not rel:
        return {**out, "strength": 0, "breadth": 0, "enforcement": 0}
    authority_only = on["authority"] and p["p_authority"] >= p["p_must"] - 0.05   # ties count as authority power
    if on["prohibit"]:
        s, ws = 3, "prohibit"
    elif on["must"] and not authority_only:
        s, ws = (3, "precise") if on["precise"] and not on["vague"] else (2, "must")
    elif on["should"]:
        s, ws = 1, "should"
    else:
        s, ws = 0, None
    if on["fine"]:
        e, we = 3, "fine"
    elif on["order"]:
        e, we = 2, "order"
    elif on["supervision"]:
        e, we = 1, "supervision"
    else:
        e, we = 0, None
    if s == 0 and e == 0:
        b, wb = 0, None
    elif on["all_ai"]:
        b, wb = 3, "all_ai"
    elif on["sector"]:
        b, wb = 1, "sector"
    else:
        b, wb = 2, "category" if on["category"] else None
    return {**out, "strength": s, "breadth": b, "enforcement": e,
            "why_strength": ws, "why_breadth": wb, "why_enforcement": we}


class CueScorer:
    """M2 v2. Each cue is tested on every sentence (and on the whole text); P(cue) = max.
    Cue probabilities do not depend on the dimension, so they are cached per text."""

    def __init__(self, cb: dict, model, threshold: float = 0.5, rel_threshold: float = 0.5,
                 prob_mode: str = "entail3", cues_file=None):
        """Load the cues and the relevance hypothesis from `cues_file` (default nli_cues.yaml); fail if a cue is missing."""
        self.cb, self.model, self.t, self.rel_threshold, self.prob_mode = cb, model, threshold, rel_threshold, prob_mode
        self.cues_file = str(cues_file or DEFAULT_CUES)
        conf = yaml.safe_load(open(self.cues_file, encoding="utf-8"))
        self.cues, self.rel_template = conf["cues"], conf["relevance"]
        missing = [c for c in CUE_NAMES if c not in self.cues]
        assert not missing, f"cues missing in {self.cues_file}: {missing}"
        self._cache = {}

    def prob_keys(self) -> list[str]:
        """Return the column names of the probabilities file (p_relevant, then p_<cue>)."""
        return ["p_relevant"] + [f"p_{c}" for c in CUE_NAMES]

    def settings(self) -> dict:
        """Return the settings that define a run, including the cue texts (checked when resuming)."""
        return {"model": getattr(self.model, "name", "?"), "hypotheses": "cues", "cue_threshold": self.t,
                "rel_threshold": self.rel_threshold, "prob_mode": self.prob_mode,
                "cues": {k: self.cues[k] for k in CUE_NAMES}, "relevance": self.rel_template, **_version_key()}

    def _premises(self, text: str) -> list[str]:
        """Return the premises to test: the windows of the whole text, then each sentence (duplicates removed)."""
        sents = split_sentences(text)
        wins = windows(text, self.model, self.model.max_tokens)
        return list(dict.fromkeys(wins + sents))      # whole text (windows) + each sentence

    def _forms(self, cue: str) -> list[str]:
        """Return the list of formulations of a cue (the YAML gives either one string or a list)."""
        v = self.cues[cue]
        return [v] if isinstance(v, str) else list(v)

    def _cue_matrix(self, text: str):
        """premises x cues matrix; a cue with several formulations takes the max over them."""
        if text not in self._cache:
            prem = self._premises(text)
            flat = [(j, h) for j, c in enumerate(CUE_NAMES) for h in self._forms(c)]
            hyps = [h for _, h in flat]
            pp = [x for x in prem for _ in hyps]
            hh = [h for _ in prem for h in hyps]
            raw = self.model.entail(pp, hh, self.prob_mode).reshape(len(prem), len(hyps))
            m = np.zeros((len(prem), len(CUE_NAMES)))
            for k, (j, _) in enumerate(flat):
                m[:, j] = np.maximum(m[:, j], raw[:, k])
            if len(self._cache) > 5000:  # simple memory bound: drop the whole cache rather than track usage
                self._cache.clear()
            self._cache[text] = (prem, m)
        return self._cache[text]

    def probabilities(self, text: str, dim: str) -> dict:
        """Return P(relevant) for dimension `dim` and P(cue) for each cue, each the max over the premises."""
        prem, m = self._cue_matrix(text)
        label = dimension_info(self.cb, dim)["label"]
        rh = self.rel_template.format(dimension_label_lower=label.lower(), dimension_label=label)
        pr = self.model.entail(prem, [rh] * len(prem), self.prob_mode).max()
        out = {"p_relevant": float(pr)}
        out.update({f"p_{c}": float(m[:, j].max()) for j, c in enumerate(CUE_NAMES)})
        return out

    def _evidence(self, text: str, cue: str) -> str:
        """Return the evidence span for `cue`: the best sentence for it, or its best part if over 40 words.

        Only sentences are accepted when possible (a window may not be a short span); the parts of a long
        sentence are its clauses and 40-word windows with a step of 20 words, each an exact substring."""
        prem, m = self._cue_matrix(text)
        sents = set(split_sentences(text))
        j = CUE_NAMES.index(cue)
        order = np.argsort(-m[:, j])
        best = next((prem[i] for i in order if prem[i] in sents), prem[int(order[0])])
        if len(best.split()) <= 40:
            return best
        # long sentence: score its clauses / 40-word windows with the same cue and keep the best one
        parts = [c.strip() for c in re.split(r"(?<=[;:,])\s+", best) if c.strip()]
        words = list(re.finditer(r"\S+", best))
        wins = [best[words[k].start():words[min(k + 39, len(words) - 1)].end()] for k in range(0, len(words), 20)]
        cands = [c for c in parts + wins if 0 < len(c.split()) <= 40]
        if not cands:
            return clip_words(best)
        forms = self._forms(cue)
        sc = self.model.entail([c for c in cands for _ in forms], [f for _ in cands for f in forms],
                               self.prob_mode).reshape(len(cands), len(forms)).max(1)
        return cands[int(np.argmax(sc))]

    def score(self, text: str, dim: str, pid: str = "", instrument_id=None, method: str = "nli"):
        """Score one provision x dimension with the cues; return (score row in SCORE_COLUMNS format, probabilities).

        Confidence per axis comes from the distance between the deciding cue's probability and the cue threshold
        (or, at level 0, between the threshold and the best cue of the axis); the row takes the lowest."""
        probs = self.probabilities(text, dim)
        lv = cue_levels(probs, self.t, self.rel_threshold)
        row = {"provision_id": pid, "dimension": dim, "method": method, "relevant": lv["relevant"],
               "evidence_strength": "", "evidence_breadth": "", "evidence_enforcement": "",
               "notes": f"p_rel={probs['p_relevant']:.2f}"}
        confs = []
        for a in AXES:
            row[a] = lv[a]
            why = lv[f"why_{a}"]
            if lv[a] > 0:
                # breadth 2 can be reached without any cue (the default): use the "category" cue for evidence
                cue = why or {"breadth": "category"}.get(a, "must")
                row[f"evidence_{a}"] = self._evidence(text, cue)
            margin = abs(probs[f"p_{why}"] - self.t) if why else (self.t - max(
                probs[f"p_{c}"] for c in {"strength": ["must", "prohibit", "should"],
                                          "breadth": ["all_ai", "sector", "category"],
                                          "enforcement": ["fine", "order", "supervision"]}[a]))
            confs.append("high" if margin >= 0.3 else "medium" if margin >= 0.1 else "low")
        if not lv["relevant"]:
            confs = ["high" if probs["p_relevant"] < self.rel_threshold - 0.2 else "medium"]
        row["confidence"] = min(confs, key={"low": 0, "medium": 1, "high": 2}.get)
        row["enforcement_text"] = row["enforcement"]
        row = apply_backstop(row, instrument_id, self.cb)
        return row, probs


def make_scorer(cb: dict, nli_model, hypotheses: str = "cues", decision: str = "argmax", tau: float = 0.5,
                rel_threshold: float = 0.5, prob_mode: str = "entail3", cue_threshold: float = 0.5,
                cues_file=None, hypotheses_override: dict | None = None, **_ignored):
    """One entry point for the notebook's FROZEN settings: hypotheses = "cues" (M2 v2) or "codebook" (v1 baseline).
    Extra keys of FROZEN (e.g. "model", the model name) are ignored here."""
    if hypotheses == "cues":
        return CueScorer(cb, nli_model, cue_threshold, rel_threshold, prob_mode, cues_file)
    return M2Scorer(cb, nli_model, decision, tau, rel_threshold, hypotheses_override, prob_mode)


# --------------------------------------------------------------------------- CLI
def run(df: pd.DataFrame, scorer: "M2Scorer | CueScorer", out: Path, probs_out: Path, text_col: str,
        method: str = "nli", limit: int | None = None, log_every: int = 25):
    """Score every row of `df` not yet in `out` and append scores to `out` and probabilities to `probs_out`.

    Refuses to resume a file scored with other settings (the _settings.json guard). With text_col="text_original"
    only non-English rows that have an original text are scored. `scorer` can be an M2Scorer or a CueScorer.
    Returns the number of new rows."""
    if text_col != "text_en":
        df = df[(df["language"].fillna("en") != "en") & df[text_col].fillna("").str.strip().ne("")]
    if limit:
        df = df.head(limit)
    guard = out.with_name(out.stem + "_settings.json")
    now = scorer.settings()
    if guard.exists() and out.exists():
        before = json.loads(guard.read_text())
        if before != now:
            raise ValueError(f"{out.name} was scored with other settings {before}; now {now}. "
                             "Use another output name or delete the old file (and its _probs file).")
    out.parent.mkdir(parents=True, exist_ok=True)
    guard.write_text(json.dumps(now, indent=2))
    prob_cols = ["provision_id", "dimension"] + scorer.prob_keys()
    n_new = 0
    with ResumableCSV(out, SCORE_COLUMNS) as w, ResumableCSV(probs_out, prob_cols) as wp:
        todo = [r for r in df.itertuples(index=False) if not w.done(r.provision_id, r.dimension)]
        print(f"{len(df)} pairs, {len(df) - len(todo)} already done, {len(todo)} to score")
        for i, r in enumerate(todo, 1):
            text = str(getattr(r, text_col))
            row, probs = scorer.score(text, r.dimension, r.provision_id,
                                      getattr(r, "instrument_id", None), method)
            w.write(row)
            wp.write({"provision_id": r.provision_id, "dimension": r.dimension, **probs})
            n_new += 1
            if i % log_every == 0:
                print(f"  {i}/{len(todo)}")
    return n_new


def main():
    """Parse the command line, load the model (with its sanity check), score the input and write the meta file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="provisions.csv / dev_sample.csv / counterfactuals.csv")
    ap.add_argument("--output", required=True)
    ap.add_argument("--output-probs")
    ap.add_argument("--calib", nargs="?", const="codebook", choices=["codebook", "real", "real_tune", "real_test"],
                    help="score calibration examples instead of --input: codebook (V3, default) or real_test (V3-real)")
    ap.add_argument("--text-col", default="text_en", choices=["text_en", "text_original"])
    ap.add_argument("--codebook")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--fast-tokenizer", action="store_true", help="use the fast tokenizer (check sanity() first)")
    ap.add_argument("--decision", default="argmax", choices=["argmax", "cascade", "expected"])
    ap.add_argument("--tau", type=float, default=0.5, help="threshold for --decision cascade")
    ap.add_argument("--rel-threshold", type=float, help="default: codebook relevance.nli_threshold")
    ap.add_argument("--hypotheses", help="YAML overriding hypotheses (V5 paraphrase or tuning)")
    ap.add_argument("--prob-mode", default="entail3", choices=["entail3", "entail_contra"])
    ap.add_argument("--hypothesis-set", default="cues", choices=["cues", "codebook"],
                    help="cues = M2 v2 (concrete cues, default); codebook = v1 level hypotheses (baseline)")
    ap.add_argument("--cue-threshold", type=float, default=0.5)
    ap.add_argument("--cues-file", help="default: nli_cues.yaml next to this script")
    ap.add_argument("--method", default="nli")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--version", choices=VERSIONS, help="scoring rules (tier2/scoring_version.py); default: "
                    "TIER2_VERSION, else v3 (final). v3: enforcement = the provision level, law level at aggregation")
    args = ap.parse_args()
    print("scoring version:", set_version(args.version))

    cb = load_codebook(args.codebook)
    df = calibration_provisions(cb, args.calib) if args.calib else read_provisions(args.input)
    hyp = yaml.safe_load(open(args.hypotheses, encoding="utf-8")) if args.hypotheses else None
    model = NLIModel(args.model, args.device, args.batch_size, args.max_tokens, use_fast=args.fast_tokenizer)
    sane = model.sanity()
    print(sane.to_string(index=False), "\ntokenizer round trip ok:", sane.attrs["tokenizer_roundtrip_ok"])
    if not sane.attrs["works"]:
        print("WARNING: the NLI model fails the sanity check - do not trust its scores (try --fast-tokenizer or another transformers version)")
    rel = cb["relevance"]["nli_threshold"] if args.rel_threshold is None else args.rel_threshold
    scorer = make_scorer(cb, model, args.hypothesis_set, args.decision, args.tau, rel, args.prob_mode,
                         args.cue_threshold, args.cues_file, hyp)
    out = Path(args.output)
    probs_out = Path(args.output_probs) if args.output_probs else out.with_name(out.stem + "_probs.csv")
    n = run(df, scorer, out, probs_out, args.text_col, args.method, args.limit)
    meta = {**scorer.settings(), "hypotheses_file": args.hypotheses,
            "text_col": args.text_col, "codebook_version": cb["meta"]["version"], "new_rows": n}
    out.with_name(out.stem + "_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {n} new rows -> {out}")


if __name__ == "__main__":
    main()
