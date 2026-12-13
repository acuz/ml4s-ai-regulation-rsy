"""Tier 1 approaches A-F: other ways than CRR (src/tier1/crr.py) to find the dimensions, kept for comparison.

Each one assigns every paragraph of a corpus variant to a dimension, so all are comparable.
Run from the repository root with the package importable (`pip install -e .` or `PYTHONPATH=src`):

    python -m tier1.approaches A B C F --variant core --seeds 0 1 2 3 4     # embeddings only (minutes)
    python -m tier1.approaches E D --variant core --seeds 0 1 2             # local LLM (hours, run alone)

  A  baseline   Ward clustering of paragraph embeddings
  B  normative  A built on normative paragraphs only (shall/must/should...), the rest attached afterwards
  C  topics     BERTopic-style: dimension reduction + HDBSCAN topics, merged into k dimensions
  D  hybrid     LLM extracts provisions (regulated object, type, addressee) per paragraph; provisions are clustered
  E  LLM        map-reduce: LLM extracts grounded provisions per chunk, then proposes 10-15 dimensions under
                Tier 2 rules; paragraphs go to the nearest sub-dimension; plus a no-document control
  F  top-down   paragraphs go to the closest category of an existing framework (HLEG 7, Jobin et al. 11)

Seed s > 0 builds the dimensions on a random 80% of the paragraphs (or provisions), then assigns all of them.
Output: data/processed/t1/runs/<variant>/<approach>/seed<s>/{labels.csv, taxonomy.json, meta.json}
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, AgglomerativeClustering
from sklearn.feature_extraction.text import CountVectorizer

from data import T1, check_resources

RUNS = T1 / "runs"
EMB_MODEL = "all-mpnet-base-v2"
K, K_SUB = 12, 40


# ---------------------------------------------------------------- shared
_enc = None


def encode(texts: list[str], device: str = "cuda") -> np.ndarray:
    """Return unit-norm all-mpnet-base-v2 embeddings of `texts`; the model is loaded once and kept in `_enc`."""
    global _enc
    if _enc is None:
        check_resources("load embedding model")
        from sentence_transformers import SentenceTransformer
        _enc = SentenceTransformer(EMB_MODEL, device=device)
    return _enc.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


def load(variant: str, device: str = "cuda") -> tuple[pd.DataFrame, np.ndarray]:
    """Return the corpus table of a variant and its embeddings, cached in emb_<variant>.npy.

    The cache is reused only if it has one row per unit; otherwise the embeddings are recomputed.
    """
    units = pd.read_csv(T1 / f"corpus_{variant}.csv")
    cache = T1 / f"emb_{variant}.npy"
    if cache.exists() and len(np.load(cache)) == len(units):
        return units, np.load(cache)
    emb = encode(units.text.tolist(), device)
    np.save(cache, emb)
    return units, emb


def ward(x: np.ndarray, k: int) -> np.ndarray:
    """Cluster the rows of `x` into k groups (fewer if there are fewer rows) with Ward linkage; return the labels."""
    return AgglomerativeClustering(n_clusters=min(k, len(x)), linkage="ward").fit_predict(x)


def sample(n: int, seed: int) -> np.ndarray:
    """Return the sorted indices to fit on: all n for seed 0, a random 80% (drawn with `seed`) otherwise."""
    return np.arange(n) if seed == 0 else np.sort(np.random.default_rng(seed).choice(n, int(0.8 * n), replace=False))


def extend(emb: np.ndarray, idx: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Labels for all units: fitted units keep theirs, the others get the nearest centroid."""
    ids = np.unique(labels[labels >= 0])
    cent = np.stack([emb[idx[labels == c]].mean(0) for c in ids])
    out = ids[(emb @ cent.T).argmax(1)]
    out[idx[labels >= 0]] = labels[labels >= 0]
    return out


def keywords(texts: pd.Series, labels: np.ndarray, n: int = 8) -> dict:
    """Return the n top keywords of each cluster, as {label: [keywords]}.

    Each cluster's texts are joined into one document; words and bigrams are ranked by a class-based TF-IDF
    (term share in the cluster times log(1 + n_clusters / clusters containing the term)).
    """
    docs = texts.groupby(labels).apply(" ".join)
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    tf = vec.fit_transform(docs).toarray().astype(float)
    score = tf / tf.sum(1, keepdims=True) * np.log(1 + len(tf) / (tf > 0).sum(0))
    vocab = vec.get_feature_names_out()
    return {c: [vocab[j] for j in np.argsort(-score[i])[:n]] for i, c in enumerate(docs.index)}


def keyword_taxonomy(units, dims) -> list[dict]:
    """Return a taxonomy for embedding-only approaches: each dimension is labelled by its 3 top keywords."""
    kw = keywords(units.text, dims)
    return [{"id": int(d), "label": " / ".join(kw[d][:3]), "keywords": kw[d]} for d in sorted(kw)]


def save(variant, approach, seed, units, dims, taxonomy, meta):
    """Write labels.csv, taxonomy.json and meta.json of one run and return its folder."""
    out = RUNS / variant / approach / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"unit_id": units.unit_id, "dim": dims}).to_csv(out / "labels.csv", index=False)
    (out / "taxonomy.json").write_text(json.dumps(taxonomy, indent=2, ensure_ascii=False, default=str))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return out


# ---------------------------------------------------------------- A, B, C, F (embeddings only)
def approach_A(units, emb, seed):
    """Approach A: Ward clustering of the paragraph embeddings into K dimensions; return (labels, meta)."""
    idx = sample(len(units), seed)
    return extend(emb, idx, ward(emb[idx], K)), {}


def approach_B(units, emb, seed):
    """Approach B: Ward clustering of the normative paragraphs only; the others get the nearest centroid.

    Return (labels, meta), where meta gives the number of paragraphs the clustering was fitted on.
    """
    idx = sample(len(units), seed)
    idx = idx[units.normative.values[idx]]
    return extend(emb, idx, ward(emb[idx], K)), {"fitted_on": int(len(idx))}


def approach_C(units, emb, seed):
    """Approach C: UMAP + HDBSCAN topics, whose centroids are merged into K dimensions by Ward; return (labels, meta).

    Noise paragraphs (HDBSCAN label -1) get the topic of the nearest centroid before the merge.
    """
    idx = sample(len(units), seed)
    import umap  # PCA does not keep the density structure HDBSCAN needs (tested: 1 topic with 90% of paragraphs)
    low = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.0, metric="cosine", random_state=seed).fit_transform(emb[idx])
    topics = HDBSCAN(min_cluster_size=15, min_samples=5).fit_predict(low)
    ids = np.unique(topics[topics >= 0])
    topic_dim = dict(zip(ids, ward(np.stack([emb[idx[topics == t]].mean(0) for t in ids]), K)))
    dims = np.array([topic_dim[t] for t in extend(emb, idx, topics)])
    return dims, {"n_topics": int(len(ids)), "noise_share": round(float((topics < 0).mean()), 2)}


FRAMEWORKS = {
    "hleg7": ["Human agency and oversight", "Technical robustness and safety", "Privacy and data governance",
              "Transparency", "Diversity, non-discrimination and fairness", "Societal and environmental well-being",
              "Accountability"],
    "jobin11": ["Transparency", "Justice and fairness", "Non-maleficence", "Responsibility", "Privacy", "Beneficence",
                "Freedom and autonomy", "Trust", "Sustainability", "Dignity", "Solidarity"],
}


def approach_F(units, emb, framework):
    """Approach F: give each paragraph the closest category of an existing framework; return (labels, taxonomy).

    Deterministic, so it takes a framework name ("hleg7" or "jobin11") instead of a seed.
    """
    cats = FRAMEWORKS[framework]
    dims = (emb @ encode([f"AI regulation: {c}" for c in cats]).T).argmax(1)
    return dims, [{"id": i, "label": c} for i, c in enumerate(cats)]


# ---------------------------------------------------------------- LLM (Ollama)
class LLM:
    """Client for a local Ollama model that returns JSON and logs token counts of every call."""

    def __init__(self, model: str, log):
        """Store the Ollama model name and the path of the jsonl token log."""
        self.model, self.log = model, log

    def __call__(self, prompt, step, seed=0, max_tokens=1024, num_ctx=8192) -> dict:
        """Send `prompt` at temperature 0 and return the parsed JSON answer, or {} if it is not a JSON object.

        `step` is a tag written to the token log next to the counts of this call.
        """
        body = {"model": self.model, "prompt": prompt, "format": "json", "stream": False,
                "options": {"temperature": 0, "seed": seed, "num_ctx": num_ctx, "num_predict": max_tokens}}
        req = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode())
        r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
        with self.log.open("a") as f:  # token counts -> cost estimate of a paid API (history/src/evaluate.py)
            f.write(json.dumps({"step": step, "in": r.get("prompt_eval_count", 0), "out": r.get("eval_count", 0),
                                "s": round(r.get("total_duration", 0) / 1e9, 1)}) + "\n")
        try:
            out = json.loads(r["response"])
        except json.JSONDecodeError:
            out = {}
        return out if isinstance(out, dict) else {}


FIELDS = """- "object": what aspect of AI is regulated, 3-8 words, generic (e.g. "human oversight of high-risk AI")
- "type": one of prohibition, obligation, recommendation, right, institution, support
- "addressee": who must act (e.g. providers, deployers, public authorities, states)"""
QUOTE = '\n- "quote": verbatim quote from the excerpt, at most 25 words'
MAP_PROMPT = """Excerpt from an AI law or policy ({source}):
\"\"\"{text}\"\"\"
List the provisions that require, prohibit, recommend or support something about AI (skip definitions, dates,
amendments of other acts). For each give:
{fields}{quote}
Return JSON {{"provisions": [...]}} with at most {n} provisions, or {{"provisions": []}}."""
NAME_PROMPT = """Provisions of AI laws grouped together because they regulate similar things:
{items}
Name the regulated object in 2-6 words and define it in one sentence. Return JSON {{"label": "...", "definition": "..."}}"""
RULES = """Rules: each dimension names WHAT is regulated (e.g. "Transparency towards users"), not a value ("Ethics")
or a container ("Regulatory frameworks"); its provisions can be scored for strictness; enforcement, penalties and
compliance are scoring axes, NOT dimensions; dimensions do not overlap and apply to any country;
2-6 sub-dimensions each; no empty label or definition.
Return JSON {"dimensions": [{"label": "...", "definition": "...", "subdimensions": [{"label": "...", "definition": "..."}]}]}"""
REDUCE_PROMPT = "Below are themes of provisions found in AI laws of several countries. Group them into 10-15 " \
                "dimensions of AI regulation, based on these themes only.\n" + RULES + "\nThemes:\n{themes}"
CONTROL_PROMPT = "From your general knowledge only (no documents), propose 10-15 dimensions of AI regulation.\n" + RULES


def provisions(raw: dict) -> list[dict]:
    """Return the well-formed provisions of an LLM answer (object, type, addressee, quote as strings).

    Items that are not dicts or have an empty "object" are dropped.
    """
    return [{k: str(p.get(k, "")).strip() for k in ("object", "type", "addressee", "quote")}
            for p in raw.get("provisions") or [] if isinstance(p, dict) and str(p.get("object", "")).strip()]


def norm(s: str) -> str:
    """Lowercase, collapse whitespace and keep only letters, digits and spaces (to check quotes verbatim)."""
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def cached_map(path, items, fn) -> list[dict]:
    """Run fn on each item once; results are appended to a jsonl file so an interrupted run resumes."""
    done = [json.loads(line) for line in path.open()] if path.exists() else []
    with path.open("a") as f:
        for i, item in enumerate(items[len(done):], start=len(done)):
            check_resources(f"{path.name} {i}")
            rec = fn(item)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done.append(rec)
            if i % 10 == 0:
                print(f"  {path.name}: {i + 1}/{len(items)}", flush=True)
    return done


def name_clusters(llm, texts, labels, emb, step, seed) -> list[dict]:
    """Ask the LLM to name and define each cluster from its 15 texts closest to the centroid; return one dict per cluster.

    If the LLM gives no label, the most central text is used as the label.
    """
    out = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        top = idx[np.argsort(-(emb[idx] @ emb[idx].mean(0)))][:15]
        named = llm(NAME_PROMPT.format(items="\n".join(f"- {texts[j]}" for j in top)), step, seed, 200)
        out.append({"id": int(c), "label": str(named.get("label") or texts[top[0]]),
                    "definition": str(named.get("definition", "")), "n": int(len(idx))})
    return out


def problems(tax: dict, n_dims: tuple[int, int] = (10, 15), n_subs: tuple[int, int] = (2, 6)) -> list[str]:
    """Return the list of problems of an LLM taxonomy (wrong number of dimensions, bad dimensions); empty if valid.

    n_dims / n_subs = accepted (min, max) counts (defaults match the short CRR list).
    """
    lo, hi = n_dims
    slo, shi = n_subs
    dims = tax.get("dimensions") or []
    p = [] if lo <= len(dims) <= hi else [f"{len(dims)} dimensions (want {lo}-{hi})"]
    for d in dims:
        subs = d.get("subdimensions") or []
        if not str(d.get("label", "")).strip() or not slo <= len(subs) <= shi or \
                any(not isinstance(s, dict) or not str(s.get("label", "")).strip() for s in subs):
            p.append(f"bad dimension '{d.get('label')}'")
    return p


def assign(emb, tax: dict, device="cpu") -> np.ndarray:
    """Each unit -> dimension of its nearest sub-dimension."""
    subs = [(i, f"{d.get('label')}: {s.get('label', '')}: {s.get('definition', '')}")
            for i, d in enumerate(tax.get("dimensions") or []) for s in (d.get("subdimensions") or [d]) if isinstance(s, dict)]
    sim = emb @ encode([t for _, t in subs], device).T
    return np.array([subs[j][0] for j in sim.argmax(1)])


def approach_E(units, emb, seed, llm, cache):
    """Approach E: LLM map-reduce over chunks of ~1500 words; return (labels, dimensions, meta).

    Map: the LLM extracts provisions per chunk; only provisions whose quote appears verbatim in the chunk are kept.
    Reduce: provisions are clustered into 40 themes, named by the LLM, and the LLM groups the themes into
    10-15 dimensions (up to 3 attempts). Paragraphs go to the nearest sub-dimension. A no-document control
    taxonomy is stored in meta.
    """
    chunks, cur = [], []
    for _, u in units.iterrows():  # consecutive paragraphs of the same source, ~1500 words
        if cur and (u.source != cur[0].source or sum(c.n_words for c in cur) + u.n_words > 1500):
            chunks.append(cur)
            cur = []
        cur.append(u)
    chunks.append(cur)

    def extract(ch):
        """Return the grounded provisions the LLM finds in one chunk."""
        text = " ".join(u.text for u in ch)
        provs = provisions(llm(MAP_PROMPT.format(source=ch[0].source, text=text, fields=FIELDS, quote=QUOTE, n=6),
                               "E_map"))
        return {"source": ch[0].source, "provisions": [p for p in provs if len(norm(p["quote"])) >= 15
                                                       and norm(p["quote"]) in norm(text)]}  # grounded only
    provs = [p for r in cached_map(cache / "map_E.jsonl", chunks, extract) for p in r["provisions"]]
    provs = [provs[i] for i in sample(len(provs), seed)]
    texts = [f"{p['object']} ({p['type']}, {p['addressee']})" for p in provs]
    pe = encode(texts, "cpu")
    themes = name_clusters(llm, texts, ward(pe, 40), pe, "E_theme", seed)
    lines = [f"{t['label']}: {t['definition']}" for t in themes]
    random.Random(seed).shuffle(lines)
    for attempt in range(3):  # small models sometimes return invalid taxonomies
        tax = llm(REDUCE_PROMPT.replace("{themes}", "\n".join(lines)), "E_reduce", seed + 100 * attempt, 4096)
        if not problems(tax):
            break
    control = llm(CONTROL_PROMPT, "E_control", seed, 4096)
    meta = {"grounded_provisions": len(provs), "attempts": attempt + 1, "problems": problems(tax),
            "control": control, "themes": themes}
    return assign(emb, tax), tax.get("dimensions", []), meta


def approach_D(units, emb, seed, llm, cache):
    """Approach D: the LLM extracts provisions of each normative paragraph; provisions are clustered into K dimensions.

    A paragraph takes the most frequent dimension of its provisions; paragraphs without provisions get the
    nearest centroid. Return (labels, named clusters, meta).
    """
    norm_units = units[units.normative].to_dict("records")

    def extract(u):
        """Return the provisions the LLM finds in one paragraph (no quote asked)."""
        prompt = MAP_PROMPT.format(source=u["source"], text=u["text"], fields=FIELDS, quote="", n=3)
        return {"unit_id": u["unit_id"], "provisions": provisions(llm(prompt, "D_map", max_tokens=400, num_ctx=4096))}
    provs = [(r["unit_id"], p) for r in cached_map(cache / "map_D.jsonl", norm_units, extract) for p in r["provisions"]]
    provs = [provs[i] for i in sample(len(provs), seed)]
    texts = [f"{p['object']} ({p['type']}, {p['addressee']})" for _, p in provs]
    pe = encode(texts, "cpu")
    lab = ward(pe, K)
    votes = {}
    for (uid, _), d in zip(provs, lab):
        votes.setdefault(uid, []).append(d)
    pos = {u: i for i, u in enumerate(units.unit_id)}
    idx = np.array([pos[u] for u in votes])
    dims = extend(emb, idx, np.array([Counter(votes[u]).most_common(1)[0][0] for u in votes]))
    return dims, name_clusters(llm, texts, lab, pe, "D_name", seed), {"provisions": len(provs), "units_with_provisions": len(idx)}


def main():
    """Parse the command line and run the chosen approaches for every seed (F once per framework)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("approaches", nargs="+", choices=list("ABCDEF"))
    ap.add_argument("--variant", default="core")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--model", default="qwen2.5:7b")
    args = ap.parse_args()
    llm_mode = bool(set(args.approaches) & {"D", "E"})
    if llm_mode and set(args.approaches) - {"D", "E"}:
        ap.error("run LLM approaches (D, E) separately from the others: one heavy job at a time")
    units, emb = load(args.variant, "cpu" if llm_mode else "cuda")
    cache = RUNS / args.variant / f"_cache_{args.model.replace(':', '-')}"
    cache.mkdir(parents=True, exist_ok=True)
    llm = LLM(args.model, cache / "tokens.jsonl")

    for a in args.approaches:
        if a == "F":
            for fw in FRAMEWORKS:
                dims, tax = approach_F(units, emb, fw)
                save(args.variant, f"F_{fw}", 0, units, dims, tax, {})
            print(f"F: {list(FRAMEWORKS)} done")
            continue
        name = a if a in "ABC" else f"{a}_{args.model.replace(':', '-')}"
        for seed in args.seeds:
            t0 = time.time()
            if a in "ABC":
                dims, meta = {"A": approach_A, "B": approach_B, "C": approach_C}[a](units, emb, seed)
                tax = keyword_taxonomy(units, dims)
            else:
                dims, tax, meta = {"D": approach_D, "E": approach_E}[a](units, emb, seed, llm, cache)
            meta["seconds"] = round(time.time() - t0, 1)
            save(args.variant, name, seed, units, dims, tax, meta)
            print(f"{name} seed{seed}: {len(set(dims))} dims, {meta['seconds']}s")
            for d in tax:
                print(f"   - {d.get('label')}")


if __name__ == "__main__":
    main()
