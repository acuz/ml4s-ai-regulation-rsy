"""CRR (Cluster–Read–Review), the Tier 1 method: cluster first, then let the LLM read the typical texts of each cluster.

In the final setting the texts are embedded with mpnet and clustered with k-means (k = 12). For each cluster a
local LLM reads the 30 texts closest to the centre plus 10 spread over the rest, and lists the rules they discuss.
The rules found in at least 2 of 3 clustering seeds are merged into 10-15 dimensions (consensus round rc). A human
then reviews the dimensions, and a last LLM pass (round r1) refines them. This method was called "Method 3" / "M3" before,
which is why its output folder is still data/processed/m3/.
Run from the repository root with the package importable (`pip install -e .` or `PYTHONPATH=src`):

    python -m tier1.crr corpus                                            # laws, abstracts, all
    python -m tier1.crr embed    --corpus laws --models mpnet bge e5
    python -m tier1.crr elbow    --corpus laws --models mpnet             # inertia and silhouette for k = 4..30
    python -m tier1.crr cluster  --corpus laws --models mpnet bge e5 --methods kmeans ward_km hdbscan
    python -m tier1.crr evaluate --corpus laws                            # ARI, NMI between models, purity
    python -m tier1.crr read     --corpus laws --models mpnet --methods kmeans --seeds 0 1 2   # LLM, round r0
    python -m tier1.crr consensus --corpus laws --models mpnet --methods kmeans --seeds 0 1 2  # round rc
    python -m tier1.crr validate --corpus laws --round r0                 # dimensions vs the law-heading grid
    python -m tier1.crr refine   --corpus laws --models mpnet --methods kmeans --revised <reviewed.json>

Corpora: "laws" = every legal or policy text in data/ (one English version per instrument, at most 30,000 words
per document), "abstracts" = OpenAlex + conference abstracts, "all" = both,
"all_bal" = all laws + as many abstracts (random sample), so genres are 50/50.
Round r0 is frozen before any human review: its agreement with the grid is the validation result. The human
review then edits r0's dimensions (reviewed.json) and `refine` makes the second LLM pass (round r1).
Output: data/processed/m3/<corpus>/
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from tier1.approaches import LLM, RULES, extend, keywords, problems, sample
from data import DATA, NORMATIVE, PROC, SOURCES, check_resources, english_blocks, units_of

warnings.filterwarnings("ignore", module="umap")
warnings.filterwarnings("ignore", module="sklearn")
M3 = PROC / "m3"  # output root of CRR; the folder keeps its old name "m3"
CORPORA = ["laws", "abstracts", "all", "all_bal"]
CAP_WORDS_PER_DOC, ABSTRACT_WORDS = 30_000, 250
MODELS = {  # name: (Hugging Face model, prefix for texts, prefix for dimension descriptions)
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "", ""),
    "bge": ("BAAI/bge-base-en-v1.5", "", ""),
    "e5": ("intfloat/e5-base-v2", "passage: ", "query: "),
}
METHODS = ["kmeans", "ward_km", "hdbscan"]
K = 12
N_CENTRAL, N_SPREAD, READ_WORDS = 30, 10, 120
MIN_SUPPORT = 5  # a final dimension must be backed by at least this many distinct texts
# Wide merge (Yahya-style longer list): --wide → round r0w / rcw, 25–40 dims (WIDE_DIMS), softer support
WIDE_DIMS = (25, 40)  # upper bound kept modest so the JSON fits in num_predict
WIDE_MIN_SUPPORT = 3


# ---------------------------------------------------------------- corpus
def law_units() -> pd.DataFrame:
    """Return the units of every source with an English text, capped at CAP_WORDS_PER_DOC words per document.

    Units are shuffled with seed 0 before the cap, so a long document keeps a random subset of its units
    (in their original order).
    """
    rows = []
    for src in SOURCES:
        blocks = english_blocks(src)
        if blocks is None:
            continue
        rows += [{"source": src.id, "bloc": src.bloc, "genre": "law", "text": u} for u in units_of(blocks)]
    df = pd.DataFrame(rows).drop_duplicates("text")
    df["n_words"] = df.text.str.split().str.len()
    df = df.sample(frac=1, random_state=0)
    df = df[df.groupby("source").n_words.cumsum() <= CAP_WORDS_PER_DOC].sort_index()
    return df


def abstract_units() -> pd.DataFrame:
    """Return the OpenAlex and conference abstracts as units ("title. abstract", cut to ABSTRACT_WORDS words).

    Abstracts under 30 words and duplicate titles are dropped.
    """
    s = pd.read_json(DATA / "scholarship/scholarship_openalex.jsonl", lines=True)
    c = pd.read_json(DATA / "conferences/conferences.jsonl", lines=True)
    df = pd.concat([pd.DataFrame({"source": s.source_name.fillna("unknown"), "bloc": "OpenAlex",
                                  "title": s.title, "abstract": s.abstract}),
                    pd.DataFrame({"source": c.venue, "bloc": "Conferences", "title": c.title, "abstract": c.abstract})])
    df = df[df.abstract.fillna("").str.split().str.len() >= 30]
    df = df[~df.title.fillna("").str.lower().str.replace(r"\W", "", regex=True).duplicated()]
    df["text"] = (df.title.fillna("") + ". " + df.abstract).str.split().str[:ABSTRACT_WORDS].str.join(" ")
    df["n_words"] = df.text.str.split().str.len()
    return df.assign(genre="abstract")[["source", "bloc", "genre", "text", "n_words"]]


def build_corpora():
    """Build the four corpora (laws, abstracts, all, all_bal) and write each to <corpus>/corpus.csv."""
    laws, abstracts = law_units(), abstract_units()
    # 50/50 genres: keep every law unit, draw the same number of abstracts (seed 0)
    all_bal = pd.concat([laws, abstracts.sample(n=len(laws), random_state=0)])
    for name, df in [("laws", laws), ("abstracts", abstracts), ("all", pd.concat([laws, abstracts])),
                     ("all_bal", all_bal)]:
        df = df.reset_index(drop=True)
        prefix = {"laws": "l", "abstracts": "a", "all": "A", "all_bal": "b"}[name]
        df.insert(0, "unit_id", [f"{prefix}{i:05d}" for i in range(len(df))])
        df["normative"] = df.text.str.contains(NORMATIVE)
        (M3 / name).mkdir(parents=True, exist_ok=True)
        df.to_csv(M3 / name / "corpus.csv", index=False)
        top = (df.groupby("source").n_words.sum() / df.n_words.sum()).nlargest(3).round(2).to_dict()
        genres = df.genre.value_counts().to_dict() if "genre" in df.columns else {}
        print(f"{name}: {len(df)} units, {df.n_words.sum():,} words, genres {genres}, largest {top}")


def units_of_corpus(corpus: str) -> pd.DataFrame:
    """Return the saved unit table of a corpus."""
    return pd.read_csv(M3 / corpus / "corpus.csv")


# ---------------------------------------------------------------- embeddings
_enc = {}


def encode(model: str, texts: list[str], kind: str = "text", device: str = "cpu") -> np.ndarray:
    """Return unit-norm embeddings of `texts` with one of MODELS; each model is loaded once.

    `kind` is "text" for corpus units or "query" for dimension descriptions (E5 needs a different prefix
    for each). A "+gc" suffix is ignored here: genre-centring is done in `embeddings`.
    """
    model = model.removesuffix("+gc")
    name, p_text, p_query = MODELS[model]
    if model not in _enc:
        check_resources(f"load {name}")
        from sentence_transformers import SentenceTransformer
        _enc[model] = SentenceTransformer(name, device=device)
    prefix = p_text if kind == "text" else p_query
    return _enc[model].encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 1000)


def embeddings(corpus: str, model: str, device: str = "cpu") -> np.ndarray:
    """model "<name>+gc": genre-centred, i.e. each unit minus the mean of its genre (law / abstract), so that clusters
    follow the content rather than the form of the document."""
    if model.endswith("+gc"):
        emb, genre = embeddings(corpus, model[:-3], device), units_of_corpus(corpus).genre.values
        for g in np.unique(genre):
            emb[genre == g] -= emb[genre == g].mean(0)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)
    path = M3 / corpus / f"emb_{model}.npy"
    if path.exists():
        return np.load(path)
    if corpus == "all" and all((M3 / c / f"emb_{model}.npy").exists() for c in ("laws", "abstracts")):
        emb = np.concatenate([np.load(M3 / c / f"emb_{model}.npy") for c in ("laws", "abstracts")])
    else:
        emb = encode(model, units_of_corpus(corpus).text.tolist(), device=device)
    np.save(path, emb)
    return emb


# ---------------------------------------------------------------- clustering
def ward(x, k):
    """Cluster the rows of `x` into k groups (fewer if there are fewer rows) with Ward linkage; return the labels."""
    return AgglomerativeClustering(n_clusters=min(k, len(x)), linkage="ward").fit_predict(x)


def cluster(emb: np.ndarray, method: str, k: int, seed: int) -> np.ndarray:
    """Seed s > 0 fits on a random 80% of the units, then every unit goes to the nearest cluster centre."""
    idx = sample(len(emb), seed)
    x = emb[idx]
    if method == "kmeans":
        lab = KMeans(k, n_init=5, random_state=seed).fit_predict(x)
    elif method == "ward_km":  # Ward on 25k units needs ~4 GB; Ward on 200 k-means centres instead
        km = KMeans(min(200, len(x) // 10), n_init=1, random_state=seed).fit(x)
        lab = ward(km.cluster_centers_, k)[km.labels_]
    elif method == "hdbscan":
        import umap
        low = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.0, metric="cosine", random_state=seed).fit_transform(x)
        topics = HDBSCAN(min_cluster_size=max(15, len(x) // 400), min_samples=5).fit_predict(low)
        ids = np.unique(topics[topics >= 0])
        merged = dict(zip(ids, ward(np.stack([x[topics == t].mean(0) for t in ids]), k)))
        lab = np.array([merged.get(t, -1) for t in topics])
    else:
        raise ValueError(method)
    return extend(emb, idx, lab)


def config_dir(corpus, model, method, k=K):
    """Return the folder of the cluster labels of one (corpus, model, method, k) configuration."""
    return M3 / corpus / "clusters" / f"{model}_{method}_k{k}"


def run_clustering(corpus, models, methods, k, seeds, device):
    """Cluster the corpus for every model, method and seed; save seed<s>.npy and the keywords of seed 0.

    Seeds whose labels are already saved are skipped.
    """
    units = units_of_corpus(corpus)
    for model in models:
        emb = embeddings(corpus, model, device)
        for method in methods:
            out = config_dir(corpus, model, method, k)
            out.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                if not (out / f"seed{seed}.npy").exists():
                    np.save(out / f"seed{seed}.npy", cluster(emb, method, k, seed))
            kw = keywords(units.text, np.load(out / "seed0.npy"))
            (out / "keywords_seed0.json").write_text(json.dumps({int(c): w for c, w in kw.items()}, indent=1))
            print(f"{out.name}: done")


K_RANGE = range(4, 31, 2)


def knee(ks, inertia) -> int:
    """Elbow: point of the normalised inertia curve farthest below the line joining its two ends."""
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(inertia) - inertia[-1]) / (inertia[0] - inertia[-1])
    return ks[int(np.argmax((1 - x) - y))]


def elbow(corpus, models):
    """Fit k-means for k in K_RANGE and save inertia and silhouette (elbow.csv, elbow.png) to help choose k.

    The silhouette is computed on a random subset of 5,000 units (seed 0) to keep it fast.
    """
    from sklearn.metrics import silhouette_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for model in models:
        emb = embeddings(corpus, model)
        sub = np.random.default_rng(0).choice(len(emb), min(5000, len(emb)), replace=False)
        for k in K_RANGE:
            km = KMeans(k, n_init=3, random_state=0).fit(emb)
            rows.append({"model": model, "k": k, "inertia": km.inertia_,
                         "silhouette": silhouette_score(emb[sub], km.labels_[sub], metric="cosine")})
        print(f"{corpus} {model}: done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(M3 / corpus / "elbow.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model, g in df.groupby("model"):
        kn = knee(g.k.tolist(), g.inertia.tolist())
        axes[0].plot(g.k, g.inertia / g.inertia.iloc[0], marker="o", ms=3, label=f"{model} (elbow k={kn})")
        axes[1].plot(g.k, g.silhouette, marker="o", ms=3, label=model)
        print(f"{model}: elbow k = {kn}, best silhouette k = {g.k[g.silhouette.idxmax()]}")
    axes[0].set(title=f"{corpus}: k-means inertia (relative to k=4)", xlabel="k")
    axes[1].set(title=f"{corpus}: silhouette (cosine, 5,000 units)", xlabel="k")
    for ax in axes:
        ax.axvline(K, color="grey", ls=":", lw=1)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(M3 / corpus / "elbow.png", dpi=130)


# ---------------------------------------------------------------- evaluation
def purity(units, labels, col):
    """Return the size-weighted share of the most frequent `col` value (e.g. source) in each cluster."""
    g = units.assign(dim=labels).groupby("dim")[col]
    return float((g.agg(lambda s: s.value_counts(normalize=True).iloc[0]) * g.size()).sum() / len(units))


def evaluate(corpus):
    """Summarise every saved clustering of a corpus and write clustering_summary.csv.

    For each configuration: ARI between seeds, source / genre purity, share of the largest cluster, and NMI with
    the same method on the other embedding models. Also prints the ARI between seeds of each LLM round.
    """
    units = units_of_corpus(corpus)
    rows, seed0 = [], {}
    for d in sorted((M3 / corpus / "clusters").iterdir()):
        seeds = [np.load(p) for p in sorted(d.glob("seed*.npy"))]
        model, method, k = d.name.split("_", 1)[0], d.name.split("_", 1)[1].rsplit("_k", 1)[0], d.name.rsplit("_k", 1)[1]
        seed0[(model, method, k)] = seeds[0]
        pairs = list(itertools.combinations(seeds, 2))
        row = {"model": model, "method": method, "k": int(k), "seeds": len(seeds),
               "stability_ari": np.mean([adjusted_rand_score(a, b) for a, b in pairs]) if pairs else np.nan,
               "source_purity": purity(units, seeds[0], "source"),
               "largest": np.bincount(seeds[0]).max() / len(units)}
        if units.genre.nunique() > 1:
            row["genre_purity"] = purity(units, seeds[0], "genre")
        rows.append(row)
    table = pd.DataFrame(rows)
    # same clustering method, different embedding models: do the clusters depend on the model?
    table["nmi_other_models"] = [np.mean([normalized_mutual_info_score(lab, seed0[o]) for o in seed0
                                          if o[1:] == (r.method, str(r.k)) and o[0] != r.model] or [np.nan])
                                 for r in table.itertuples() for lab in [seed0[(r.model, r.method, str(r.k))]]]
    table = table.round(2).sort_values(["method", "model"])
    table.to_csv(M3 / corpus / "clustering_summary.csv", index=False)
    print(f"{corpus}: {len(units)} units\n{table.to_string(index=False)}")

    for r in sorted((M3 / corpus / "rounds").glob("*/r*")):
        labs = [np.load(p) for p in sorted(r.glob("seed*/labels.npy"))]
        if len(labs) > 1:
            ari = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)])
            print(f"{r.parent.name}/{r.name}: final dimensions, ARI between seeds {ari:.2f} ({len(labs)} seeds)")


# ---------------------------------------------------------------- LLM: read, merge, refine
READ_PROMPT = """You read texts about artificial intelligence (laws, policy documents or research abstracts).
They were grouped together because they are similar. List up to 5 TYPES OF RULES about AI that these texts discuss:
what is, or should be, required, prohibited or regulated. A rule names WHAT is regulated, not a sector
("AI in health") or a value ("ethics"). For each rule give a label (3-8 words), a one-sentence definition and the
ids of the texts that discuss it (at least 3).

Example of the expected format (texts about drones, not AI):
{"rules": [{"label": "Maximum flight altitude for drones", "definition": "Limits on how high unmanned aircraft may fly.", "support": [2, 5, 11]},
 {"label": "Registration of drone operators", "definition": "Duty for operators to register with the aviation authority.", "support": [1, 7, 9, 14]}]}

Texts:
{texts}

Return JSON {"rules": [...]} with at most 5 rules."""
LABELS = ("Labels are specific regulated objects (e.g. \"Registration of high-risk systems\"), never start with "
          "\"AI system\" or \"AI\", and never use vague words such as \"considerations\", \"aspects\" or \"issues\".\n")
MERGE_PROMPT = ("Below are types of AI rules found in groups of texts (laws, policies, research), with the number of "
                "texts supporting each. Merge them into 10-15 dimensions of AI regulation, based on these rules only.\n"
                + LABELS + RULES + "\nRules found:\n{items}")
# Longer list for fair "found / 23" comparison (Yahya keeps ~39–63 dims): merge only near-duplicates.
# Keep JSON compact (short defs, exactly 2 subs) so it fits under num_predict.
MERGE_WIDE_PROMPT = (
    "Below are types of AI rules found in groups of texts (laws, policies, research), with the number of "
    "texts supporting each. Merge ONLY near-duplicate rules. Keep distinct regulated objects separate. "
    "Produce 25-40 dimensions of AI regulation (aim for about 30), based on these rules only.\n"
    + LABELS +
    "Rules: each dimension names WHAT is regulated; scorability; no enforcement/penalties as dimensions; "
    "no overlap; EXACTLY 2 short sub-dimensions each; definition ≤ 20 words; no empty labels.\n"
    'Return JSON {"dimensions": [{"label": "...", "definition": "...", '
    '"subdimensions": [{"label": "...", "definition": "..."}, {"label": "...", "definition": "..."}]}]}\n'
    "Rules found:\n{items}")
REFINE_PROMPT = ("Below are dimensions of AI regulation after a human review, then the rules found in the texts. "
                 "Keep the reviewed dimensions and their labels. Add a dimension only if several rules are covered by "
                 "none of them; give each dimension 2-6 sub-dimensions.\n" + LABELS + RULES +
                 "\nReviewed dimensions:\n{reviewed}\n\nRules found:\n{items}")


def shown_texts(emb, members, centre):
    """The N_CENTRAL units closest to the cluster centre, plus N_SPREAD spread over the rest (not only the average topic)."""
    order = members[np.argsort(-(emb[members] @ centre))]
    rest = order[N_CENTRAL:]
    spread = rest[np.linspace(0, len(rest) - 1, min(N_SPREAD, len(rest))).astype(int)] if len(rest) else rest
    return np.concatenate([order[:N_CENTRAL], spread])


def read_clusters(llm, units, emb, labels, seed, cache_path) -> list[dict]:
    """Ask the LLM to list the rules discussed in each cluster and return the grounded ones.

    Answers are cached per cluster in `cache_path`. A rule is kept only if it cites at least 3 of the texts
    shown; its "units" are the indices of those texts in the corpus.
    """
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rules = []
    for c in np.unique(labels):
        members = np.where(labels == c)[0]
        shown = shown_texts(emb, members, emb[members].mean(0))
        if str(c) not in cache:
            texts = "\n".join(f"[{i}] " + " ".join(units.text[j].split()[:READ_WORDS]) for i, j in enumerate(shown))
            cache[str(c)] = llm(READ_PROMPT.replace("{texts}", texts), "M3_read", seed, 1024, 12288)
            cache_path.write_text(json.dumps(cache, indent=1))
            print(f"  cluster {c}: read", flush=True)
        for r in cache[str(c)].get("rules") or []:
            if not isinstance(r, dict) or not str(r.get("label", "")).strip():
                continue
            ids = {int(i) for i in r.get("support") or [] if str(i).isdigit() and int(i) < len(shown)}
            if len(ids) >= 3:  # grounded: at least 3 of the texts shown
                rules.append({"cluster": int(c), "label": str(r["label"]), "definition": str(r.get("definition", "")),
                              "units": [int(shown[i]) for i in sorted(ids)]})
    return rules


def finalise(model, units, emb, rules, tax, out, meta, min_support: int = MIN_SUPPORT):
    """Rules -> dimensions (nearest sub-dimension), drop dimensions with too little support, assign every unit."""
    dims = [d for d in tax.get("dimensions") or [] if isinstance(d, dict)]
    subs = [(i, f"{d.get('label')}: {s.get('label', '')}: {s.get('definition', '')}")
            for i, d in enumerate(dims) for s in (d.get("subdimensions") or [d]) if isinstance(s, dict)]
    if not subs:  # LLM returned an empty / invalid taxonomy after retries
        out.mkdir(parents=True, exist_ok=True)
        (out / "dimensions.json").write_text("[]")
        (out / "meta.json").write_text(json.dumps({**meta, "dropped": "empty taxonomy"}, indent=1))
        np.save(out / "labels.npy", np.full(len(units), -1))
        print(f"  {out.relative_to(M3)}: 0 dimensions (empty taxonomy)")
        return
    sub_emb = encode(model, [t for _, t in subs], "query")
    if rules:
        rule_dim = [subs[j][0] for j in (encode(model, [f"{r['label']}: {r['definition']}" for r in rules], "query")
                                         @ sub_emb.T).argmax(1)]
    else:
        rule_dim = []
    for i, d in enumerate(dims):
        mine = [r for r, di in zip(rules, rule_dim) if di == i]
        d["support"] = len({u for r in mine for u in r["units"]})
        d["clusters"] = sorted({r["cluster"] for r in mine})
        d["rules"] = [r["label"] for r in mine]
    kept = [i for i, d in enumerate(dims) if d["support"] >= min_support]
    keep_subs = [j for j, (i, _) in enumerate(subs) if i in kept]
    labels = np.array([subs[keep_subs[j]][0] for j in (emb @ sub_emb[keep_subs].T).argmax(1)])
    for i in kept:
        ex = np.where(labels == i)[0]
        dims[i]["n_units"] = int(len(ex))
        dims[i]["examples"] = [f"[{units.source[j]}] {units.text[j][:200]}" for j in ex[:5]]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "labels.npy", labels)
    final = [dims[i] for i in kept]
    meta["dropped"] = [{"label": d.get("label"), "support": d["support"]} for i, d in enumerate(dims) if i not in kept]
    (out / "dimensions.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    with (out / "review.md").open("w") as f:  # for the human review
        for d in final:
            f.write(f"## {d.get('label')}\n{d.get('definition', '')}\n\nsupport: {d['support']} texts, clusters "
                    f"{d['clusters']}, {d['n_units']} units assigned\nsub-dimensions: "
                    f"{'; '.join(s.get('label', '') for s in d.get('subdimensions') or [] if isinstance(s, dict))}\n"
                    f"rules merged: {'; '.join(d['rules'])}\nexamples:\n" +
                    "".join(f"- {e}\n" for e in d["examples"]) + "\n")
    print(f"  {out.relative_to(M3)}: {len(final)} dimensions kept, {len(dims) - len(final)} dropped")
    for d in final:
        print(f"   - {d.get('label')} ({d['support']} texts)")


def run_llm(corpus, model, method, k, seeds, ollama, revised=None, wide: bool = False):
    """Run round r0 (or r0w with `wide`) for each clustering seed: read the clusters, merge the rules, finalise.

    With `revised` (the reviewed dimensions JSON), run round r1 instead: the LLM keeps the reviewed dimensions
    and adds only what the rules need. Each round retries the merge up to 3 times if the taxonomy is invalid.
    """
    units = units_of_corpus(corpus)
    emb = embeddings(corpus, model)
    run = M3 / corpus / "rounds" / f"{model}_{method}_k{k}"
    llm = LLM(ollama, M3 / corpus / "tokens.jsonl")
    n_dims = WIDE_DIMS if wide else (10, 15)
    min_support = WIDE_MIN_SUPPORT if wide else MIN_SUPPORT
    max_tok = 6000 if wide else 4096
    for seed in seeds:
        labels = np.load(config_dir(corpus, model, method, k) / f"seed{seed}.npy")
        (run / "_cache").mkdir(parents=True, exist_ok=True)
        rules = read_clusters(llm, units, emb, labels, seed, run / "_cache" / f"read_seed{seed}.json")
        lines = [f"{r['label']}: {r['definition']} ({len(r['units'])} texts)" for r in rules]
        random.Random(seed).shuffle(lines)
        if revised is None:
            prompt = (MERGE_WIDE_PROMPT if wide else MERGE_PROMPT).replace("{items}", "\n".join(lines))
            rnd = "r0w" if wide else "r0"
        else:
            reviewed = "\n".join(f"- {d['label']}: {d.get('definition', '')}" for d in json.loads(revised.read_text()))
            prompt = REFINE_PROMPT.replace("{reviewed}", reviewed).replace("{items}", "\n".join(lines))
            rnd = "r1"
        n_subs = (2, 2) if wide else (2, 6)
        for attempt in range(3):  # small models sometimes return invalid taxonomies
            tax = llm(prompt, f"M3_{rnd}", seed + 100 * attempt, max_tok, 16384)
            if not problems(tax, n_dims, n_subs):
                break
        meta = {"corpus": corpus, "model": model, "method": method, "k": k, "seed": seed, "llm": ollama,
                "round": rnd, "wide": wide, "n_dims_target": list(n_dims), "rules": len(rules),
                "attempts": attempt + 1, "problems": problems(tax, n_dims, n_subs)}
        # dimension descriptions are not genre-centred, so units are assigned in the raw embedding space
        finalise(model, units, embeddings(corpus, model.removesuffix("+gc")), rules, tax,
                 run / rnd / f"seed{seed}", meta, min_support=min_support)


SAME_RULE = 0.7  # cosine above which rules from different seeds count as the same rule
MIN_SEEDS = 2


def consensus(corpus, model, method, k, seeds, ollama, wide: bool = False):
    """Round rc: keep the rules found in >= MIN_SEEDS clustering seeds, then merge them once per merge seed
    (the merge is repeated to check that it is stable)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    units = units_of_corpus(corpus)
    emb = embeddings(corpus, model)
    run = M3 / corpus / "rounds" / f"{model}_{method}_k{k}"
    llm = LLM(ollama, M3 / corpus / "tokens.jsonl")
    n_dims = WIDE_DIMS if wide else (10, 15)
    min_support = WIDE_MIN_SUPPORT if wide else MIN_SUPPORT
    max_tok = 8192 if wide else 4096
    rnd = "rcw" if wide else "rc"
    rules = []
    (run / "_cache").mkdir(parents=True, exist_ok=True)   # read_clusters writes its cache here if read was not run
    for seed in seeds:
        labels = np.load(config_dir(corpus, model, method, k) / f"seed{seed}.npy")
        rules += [dict(r, seed=seed) for r in read_clusters(llm, units, emb, labels, seed,
                                                            run / "_cache" / f"read_seed{seed}.json")]
    # Always compare rules with mpnet: E5/BGE embeddings of short labels collapse the consensus
    r_emb = encode("mpnet", [f"{r['label']}: {r['definition']}" for r in rules], "query")
    groups = fcluster(linkage(r_emb, "average", metric="cosine"), 1 - SAME_RULE, "distance")
    kept = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        n_seeds = len({rules[i]["seed"] for i in idx})
        if n_seeds >= MIN_SEEDS:
            rep = rules[idx[np.argmax(r_emb[idx] @ r_emb[idx].mean(0))]]  # the rule closest to the group centre
            kept.append({"cluster": int(g), "label": rep["label"], "definition": rep["definition"], "seeds": n_seeds,
                         "variants": sorted({rules[i]["label"] for i in idx}),
                         "units": sorted({u for i in idx for u in rules[i]["units"]})})
    out_rc = run / rnd
    out_rc.mkdir(parents=True, exist_ok=True)
    (out_rc / "consensus_rules.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False))
    print(f"{run.name}: {len(rules)} rules, {len(np.unique(groups))} groups, {len(kept)} found in >= {MIN_SEEDS} seeds"
          f"{' [wide]' if wide else ''}")
    for seed in seeds:
        lines = [f"{r['label']}: {r['definition']} ({len(r['units'])} texts, {r['seeds']} of {len(seeds)} runs)"
                 for r in kept]
        random.Random(seed).shuffle(lines)
        prompt = (MERGE_WIDE_PROMPT if wide else MERGE_PROMPT).replace("{items}", "\n".join(lines))
        for attempt in range(3):
            tax = llm(prompt, f"M3_{rnd}", seed + 100 * attempt, max_tok, 16384)
            if not problems(tax, n_dims):
                break
        meta = {"corpus": corpus, "model": model, "method": method, "k": k, "merge_seed": seed, "llm": ollama,
                "round": rnd, "wide": wide, "n_dims_target": list(n_dims), "rules": len(kept),
                "attempts": attempt + 1, "problems": problems(tax, n_dims)}
        finalise(model, units, embeddings(corpus, model.removesuffix("+gc")), kept, tax,
                 out_rc / f"seed{seed}", meta, min_support=min_support)


# ---------------------------------------------------------------- validation against the law-heading grid
GRID = {  # docs/tier1/ai_regulation_dimensions_tree.png: 11 groups, 23 leaves
    "Prohibitions & risk tiers": ["Prohibited practices", "Risk classification"],
    "Risk management & safety": ["Risk & impact assessment", "Robustness & cybersecurity", "Monitoring & incidents"],
    "Data, privacy & fairness": ["Data governance & quality", "Privacy & personal data", "Non-discrimination"],
    "Transparency & explanation": ["Disclosure of AI use", "Labelling AI content", "Explainability"],
    "Human oversight & literacy": ["Human oversight", "AI literacy"],
    "Documentation & conformity": ["Documentation & records", "Conformity & registration"],
    "GPAI models & copyright": ["General-purpose models", "Copyright & IP"],
    "Rights, redress & liability": ["Rights & redress", "Liability for harm"],
    "Supervisory authority": ["Supervisory authority & powers"],
    "Innovation & sandboxes": ["Innovation & sandboxes"],
    "Sectoral use & societal impact": ["Employment, public sector, justice", "Societal & environmental well-being"],
}
MATCH = 0.5  # cosine (all-mpnet) above which a dimension counts as matching a grid item; matches are checked by hand


GRID_18 = ["Prohibited practices", "Risk classification", "Risk & impact assessment", "Safety & incidents",
           "Data governance & privacy", "Non-discrimination", "Transparency & labelling", "Explainability",
           "Human oversight", "AI literacy", "Documentation & conformity", "General-purpose models", "Copyright & IP",
           "Rights, redress & liability", "Supervisory authority & powers", "Innovation & sandboxes", "Sectoral use",
           "Societal & environmental well-being"]  # = values of DIM23_TO_18 in history/src/gold_ari.py
THRESHOLDS = (0.4, 0.5, 0.6)  # 0.5 = primary (MATCH), 0.4 / 0.6 = pre-announced sensitivity


def validate(corpus, rnd="r0", root=None, tag=""):
    """Strict matching rule (fixed before the run): each dimension -> its single best grid item, kept if cosine >= threshold
    (many-to-one, a dimension never counts for several items). Recall = share of grid items with >= 1 dimension attached;
    precision = share of dimensions attached. Levels 11 / 18 / 23, per seed, then mean and min-max over seeds."""
    root = root or (M3 / corpus)
    leaves = [x for l in GRID.values() for x in l]
    grid = {"11": [f"{g}: {', '.join(l)}" for g, l in GRID.items()], "18": GRID_18, "23": leaves}
    grid_emb = {lvl: encode("mpnet", items, "query") for lvl, items in grid.items()}
    rows, matches = [], []
    for d in sorted(root.glob(f"rounds/*/{rnd}/seed*")):
        config, seed = d.parent.parent.name, d.name
        dims = json.loads((d / "dimensions.json").read_text())
        texts = [f"{x.get('label')}: {x.get('definition', '')}" for x in dims]
        e = encode("mpnet", texts, "query") if texts else None
        for level, items in grid.items():
            if e is None:
                for t in THRESHOLDS:
                    rows.append({"config": config, "seed": seed, "level": level, "threshold": t, "dims": 0,
                                 "recall": 0.0, "precision": np.nan})
                continue
            sim = grid_emb[level] @ e.T                      # items x dimensions
            best, best_sim = sim.argmax(0), sim.max(0)       # each dimension -> its single best item
            for t in THRESHOLDS:
                att = best_sim >= t
                rows.append({"config": config, "seed": seed, "level": level, "threshold": t, "dims": len(texts),
                             "recall": len(set(best[att])) / len(items), "precision": float(att.mean())})
            matches += [{"config": config, "seed": seed, "level": level, "dimension": texts[j],
                         "best_grid_item": items[best[j]], "cosine": round(float(best_sim[j]), 3),
                         "auto_match_0.5": bool(best_sim[j] >= MATCH), "reviewer_1": "", "reviewer_2": ""}
                        for j in range(len(texts))]
    if not rows:
        print(f"no {rnd} round found under {root}")
        return
    per_seed = pd.DataFrame(rows).round(3)
    summary = (per_seed.groupby(["config", "level", "threshold"])
               .agg(seeds=("seed", "count"), recall_mean=("recall", "mean"), recall_min=("recall", "min"),
                    recall_max=("recall", "max"), precision_mean=("precision", "mean"),
                    precision_min=("precision", "min"), precision_max=("precision", "max")).round(3).reset_index())
    out = root                                   # write next to the rounds that were read (default M3 / corpus)
    per_seed.to_csv(out / f"validation_{rnd}{tag}_per_seed.csv", index=False)
    summary.to_csv(out / f"validation_{rnd}{tag}_summary.csv", index=False)
    pd.DataFrame(matches).to_csv(out / f"validation_{rnd}{tag}_matches.csv", index=False)
    print(f"[{rnd}{tag}] primary threshold {MATCH}:\n"
          f"{summary[summary.threshold == MATCH].to_string(index=False)}")



def main():
    """Parse the command line and run one step of CRR (see the usage lines at the top of this file)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["corpus", "embed", "elbow", "cluster", "evaluate", "read", "consensus",
                                     "validate", "refine"])
    ap.add_argument("--corpus", default="laws", choices=CORPORA)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS) + [m + "+gc" for m in MODELS])
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cpu", help="mps is faster, but only when Ollama is not running")
    ap.add_argument("--llm", default="qwen2.5:7b")
    ap.add_argument("--revised", type=lambda p: __import__("pathlib").Path(p))
    ap.add_argument("--round", default="r0", help="round to validate: r0, r0w, rc, rcw or r1")
    ap.add_argument("--wide", action="store_true",
                    help="merge into 25-40 dimensions (rounds r0w/rcw); reuse cluster-read cache")
    a = ap.parse_args()
    if a.step == "corpus":
        build_corpora()
    elif a.step == "embed":
        for m in a.models:
            print(m, embeddings(a.corpus, m, a.device).shape)
    elif a.step == "cluster":
        run_clustering(a.corpus, a.models, a.methods, a.k, a.seeds, a.device)
    elif a.step == "evaluate":
        evaluate(a.corpus)
    elif a.step == "elbow":
        elbow(a.corpus, a.models)
    elif a.step == "validate":
        validate(a.corpus, a.round)
    elif a.step == "consensus":
        for m, meth in itertools.product(a.models, a.methods):
            consensus(a.corpus, m, meth, a.k, a.seeds, a.llm, wide=a.wide)
    else:
        if a.step == "refine" and a.revised is None:
            ap.error("refine needs --revised <reviewed dimensions json>")
        if a.step == "refine" and a.wide:
            ap.error("refine has no --wide mode")
        for m, meth in itertools.product(a.models, a.methods):
            run_llm(a.corpus, m, meth, a.k, a.seeds, a.llm,
                    a.revised if a.step == "refine" else None, wide=a.wide)


if __name__ == "__main__":
    main()
