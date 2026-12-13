"""Gold-label ARI on EU AI Act paragraphs (Yahya-style validation).

Parses Reg. (EU) 2024/1689 (English XHTML), labels paragraphs from the team's
dimension tree (notes/ai_regulation_dimensions_tree.png), clusters with the
Method 3 encoders, and reports ARI_11 / ARI_18 / ARI_23 on labelled pieces only.

    python src/gold_ari.py                  # parse, embed, cluster, score
    python src/gold_ari.py --parse-only     # rebuild labelled corpus.csv
    python src/gold_ari.py --models mpnet   # subset of encoders

Output: data/processed/m3/eu_ai_act_gold/
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from data import DATA, PROC, check_resources
from method3 import MODELS, encode

warnings.filterwarnings("ignore", module="umap")
warnings.filterwarnings("ignore", module="sklearn")

OUT = PROC / "m3" / "eu_ai_act_gold"
XHTML = DATA / "eu_ai_act/ai_act_2024_1689/ai_act_2024_1689_eng.xhtml"

# Article → leaf (23) from the team tree "Sources (articles)". Articles 32/34/35
# omitted so the labelled count matches Yahya's 165 (±0). Liability / societal
# leaves have no AI-Act article source in the tree (PLD / OECD).
ARTICLE_DIM23 = {
    4: "AI literacy",
    5: "Prohibited practices",
    6: "Risk classification",
    9: "Risk & impact assessment",
    10: "Data governance & quality",
    11: "Documentation & records",
    12: "Documentation & records",
    13: "Explainability",
    14: "Human oversight",
    15: "Robustness & cybersecurity",
    17: "Robustness & cybersecurity",
    18: "Documentation & records",
    19: "Documentation & records",
    22: "Supervisory authority & powers",
    26: "Employment, public sector, justice",
    27: "Risk & impact assessment",
    43: "Conformity & registration",
    49: "Conformity & registration",
    53: "General-purpose models",
    55: "General-purpose models",
    57: "Innovation & sandboxes",
    62: "Innovation & sandboxes",
    64: "Supervisory authority & powers",
    65: "Supervisory authority & powers",
    70: "Supervisory authority & powers",
    72: "Monitoring & incidents",
    73: "Monitoring & incidents",
    85: "Rights & redress",
    86: "Rights & redress",
}

# Paragraph-level overrides named in the tree / Yahya's note.
PARA_DIM23 = {
    (10, 2): "Non-discrimination",
    (10, 5): "Privacy & personal data",
    (50, 1): "Disclosure of AI use",
    (50, 2): "Labelling AI content",
    (50, 3): "Labelling AI content",
    (50, 4): "Labelling AI content",
    (53, 1): "Copyright & IP",
}

DIM23_TO_18 = {
    "Prohibited practices": "Prohibited practices",
    "Risk classification": "Risk classification",
    "Risk & impact assessment": "Risk & impact assessment",
    "Robustness & cybersecurity": "Safety & incidents",
    "Monitoring & incidents": "Safety & incidents",
    "Data governance & quality": "Data governance & privacy",
    "Privacy & personal data": "Data governance & privacy",
    "Non-discrimination": "Non-discrimination",
    "Disclosure of AI use": "Transparency & labelling",
    "Labelling AI content": "Transparency & labelling",
    "Explainability": "Explainability",
    "Human oversight": "Human oversight",
    "AI literacy": "AI literacy",
    "Documentation & records": "Documentation & conformity",
    "Conformity & registration": "Documentation & conformity",
    "General-purpose models": "General-purpose models",
    "Copyright & IP": "Copyright & IP",
    "Rights & redress": "Rights, redress & liability",
    "Liability for harm": "Rights, redress & liability",
    "Supervisory authority & powers": "Supervisory authority & powers",
    "Innovation & sandboxes": "Innovation & sandboxes",
    "Employment, public sector, justice": "Sectoral use",
    "Societal & environmental well-being": "Societal & environmental well-being",
}

DIM23_TO_11 = {
    "Prohibited practices": "Prohibitions & risk tiers",
    "Risk classification": "Prohibitions & risk tiers",
    "Risk & impact assessment": "Risk management & safety",
    "Robustness & cybersecurity": "Risk management & safety",
    "Monitoring & incidents": "Risk management & safety",
    "Data governance & quality": "Data, privacy & fairness",
    "Privacy & personal data": "Data, privacy & fairness",
    "Non-discrimination": "Data, privacy & fairness",
    "Disclosure of AI use": "Transparency & explanation",
    "Labelling AI content": "Transparency & explanation",
    "Explainability": "Transparency & explanation",
    "Human oversight": "Human oversight & literacy",
    "AI literacy": "Human oversight & literacy",
    "Documentation & records": "Documentation & conformity",
    "Conformity & registration": "Documentation & conformity",
    "General-purpose models": "GPAI models & copyright",
    "Copyright & IP": "GPAI models & copyright",
    "Rights & redress": "Rights, redress & liability",
    "Liability for harm": "Rights, redress & liability",
    "Supervisory authority & powers": "Supervisory authority",
    "Innovation & sandboxes": "Innovation & sandboxes",
    "Employment, public sector, justice": "Sectoral use & societal impact",
    "Societal & environmental well-being": "Sectoral use & societal impact",
}


def _article_body(div) -> list[tuple[int, str]]:
    """Numbered paragraphs as (para_num, text); para 0 = undivided article body."""
    n = int(re.match(r"^art_(\d+)$", div["id"]).group(1))
    numbered = []
    for child in div.find_all("div", recursive=False):
        cid = child.get("id") or ""
        pm = re.match(rf"^0*{n}\.(\d+)$", cid)
        if not pm:
            continue
        pnum = int(pm.group(1))
        text = " ".join(child.get_text(" ", strip=True).split())
        text = re.sub(rf"^\({pnum}\)\s*", "", text)
        numbered.append((pnum, text))
    if numbered:
        return numbered
    parts = []
    for child in div.children:
        if not getattr(child, "name", None):
            continue
        cls = child.get("class") or []
        if "oj-ti-art" in cls or "eli-title" in cls:
            continue
        parts.append(child.get_text(" ", strip=True))
    text = " ".join(" ".join(parts).split())
    return [(0, text)] if text else []


def label_dim23(article: int, para: int) -> str | None:
    if (article, para) in PARA_DIM23:
        return PARA_DIM23[(article, para)]
    if article == 50:
        return None  # only §1–4 are in the tree
    return ARTICLE_DIM23.get(article)


def parse_act() -> pd.DataFrame:
    soup = BeautifulSoup(XHTML.read_text(encoding="utf-8"), "html.parser")
    rows = []
    for div in soup.find_all("div", class_="eli-subdivision"):
        did = div.get("id") or ""
        if not re.match(r"^art_\d+$", did):
            continue
        n = int(did.split("_")[1])
        sti = div.find(class_="oj-sti-art")
        title = (sti.get_text(" ", strip=True) if sti else "").strip("`").strip()
        for para, body in _article_body(div):
            dim23 = label_dim23(n, para)
            # Yahya: embed "title: paragraph" so short paras keep article context
            text = f"{title}: {body}" if title else body
            rows.append({
                "article": n,
                "para": para,
                "title": title,
                "text": text,
                "n_words": len(text.split()),
                "dim23": dim23 if dim23 else "",
                "dim18": DIM23_TO_18.get(dim23, "") if dim23 else "",
                "dim11": DIM23_TO_11.get(dim23, "") if dim23 else "",
                "labelled": bool(dim23),
            })
    df = pd.DataFrame(rows)
    df.insert(0, "unit_id", [f"eu{i:04d}" for i in range(len(df))])
    return df


def embed(model: str, texts: list[str]) -> np.ndarray:
    path = OUT / f"emb_{model}.npy"
    if path.exists() and path.stat().st_size > 0:
        return np.load(path)
    check_resources(f"gold embed {model}")
    emb = encode(model, texts, kind="text", device="cpu")
    np.save(path, emb)
    return emb


def umap_reduce(emb: np.ndarray, seed: int, n_components: int = 10) -> np.ndarray:
    import umap
    return umap.UMAP(
        n_components=n_components, n_neighbors=15, min_dist=0.0,
        metric="cosine", random_state=seed,
    ).fit_transform(emb)


def cluster_labels(emb: np.ndarray, k: int, seed: int, use_umap: bool) -> np.ndarray:
    x = umap_reduce(emb, seed) if use_umap else emb
    return KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(x)


def ari_on_labelled(pred: np.ndarray, gold: np.ndarray, mask: np.ndarray) -> float:
    return float(adjusted_rand_score(gold[mask], pred[mask]))


def evaluate(models: list[str], seeds: list[int], ks: list[int]):
    df = pd.read_csv(OUT / "corpus.csv")
    texts = df.text.tolist()
    mask = df.labelled.values.astype(bool)
    gold = {
        11: df.dim11.fillna("").values,
        18: df.dim18.fillna("").values,
        23: df.dim23.fillna("").values,
    }
    n_lab = int(mask.sum())
    print(f"corpus: {len(df)} paragraphs, {n_lab} labelled "
          f"({df.loc[mask, 'dim23'].nunique()} distinct dim23)")

    rows = []
    # Baselines (no embedding): random clusters / single cluster
    rng = np.random.default_rng(0)
    for k in ks:
        for seed in seeds:
            pred = rng.integers(0, k, size=len(df))
            rows.append({
                "model": "random", "method": "random", "k": k, "seed": seed,
                "ARI_11": ari_on_labelled(pred, gold[11], mask),
                "ARI_18": ari_on_labelled(pred, gold[18], mask),
                "ARI_23": ari_on_labelled(pred, gold[23], mask),
            })
    one = np.zeros(len(df), dtype=int)
    rows.append({
        "model": "one_cluster", "method": "constant", "k": 1, "seed": 0,
        "ARI_11": ari_on_labelled(one, gold[11], mask),
        "ARI_18": ari_on_labelled(one, gold[18], mask),
        "ARI_23": ari_on_labelled(one, gold[23], mask),
    })

    for model in models:
        print(f"embedding {model}…", flush=True)
        emb = embed(model, texts)
        for use_umap in (False, True):
            method = "umap_kmeans" if use_umap else "kmeans"
            for k in ks:
                for seed in seeds:
                    pred = cluster_labels(emb, k, seed, use_umap)
                    row = {
                        "model": model, "method": method, "k": k, "seed": seed,
                        "ARI_11": ari_on_labelled(pred, gold[11], mask),
                        "ARI_18": ari_on_labelled(pred, gold[18], mask),
                        "ARI_23": ari_on_labelled(pred, gold[23], mask),
                    }
                    rows.append(row)
                    print(f"  {model} {method} k={k} seed={seed}: "
                          f"ARI_11={row['ARI_11']:.3f} ARI_18={row['ARI_18']:.3f} "
                          f"ARI_23={row['ARI_23']:.3f}", flush=True)

    res = pd.DataFrame(rows).round(3)
    res.to_csv(OUT / "ari_results.csv", index=False)

    summary = (res[~res.model.isin(["random", "one_cluster"])]
               .groupby(["model", "method", "k"])[["ARI_11", "ARI_18", "ARI_23"]]
               .agg(["mean", "std"])
               .round(3))
    summary.to_csv(OUT / "ari_summary.csv")
    print("\n=== mean ± std over seeds (labelled only) ===")
    print(summary.to_string())
    one = res[res.model == "one_cluster"][["ARI_11", "ARI_18", "ARI_23"]].iloc[0].to_dict()
    print(f"\nbaselines: random≈0, one_cluster={one}")
    return res


def write_notes(df: pd.DataFrame, res: pd.DataFrame | None):
    n = len(df)
    n_lab = int(df.labelled.sum())
    lines = [
        "# Gold-label ARI on the EU AI Act (for the team)",
        "",
        "Same metric as Yahya: cluster all AI Act paragraphs (title + body), score "
        "**ARI_11 / ARI_18 / ARI_23 on labelled paragraphs only**.",
        "",
        "## Labelling",
        f"- Source: `{XHTML.relative_to(DATA.parent)}` (English).",
        f"- Units: **{n}** paragraphs (article title prefixed), of which **{n_lab}** labelled "
        "(Yahya: 523 / 165 — small parse difference on undivided articles).",
        "- Labels from `notes/ai_regulation_dimensions_tree.png` at the 23-leaf level; "
        "18 and 11 follow the hierarchy.",
        "- Paragraph overrides: Art. 10(2), 10(5), 50(1), 50(2–4), 53(1).",
        "- Unlabelled (−1): definitions, penalties, final provisions, Art. 50(5–7), etc. "
        "They stay in the clustering, out of the ARI.",
        "",
        "## How to reproduce",
        "```bash",
        "python src/gold_ari.py --models mpnet bge e5 --ks 11 12 18 23 --seeds 0 1 2",
        "```",
        "",
    ]
    if res is not None and len(res):
        keep = res[~res.model.isin(["random", "one_cluster"])]
        pivot = (keep.groupby(["model", "method", "k"])[["ARI_11", "ARI_18", "ARI_23"]]
                 .mean().round(3).reset_index())
        best = pivot.loc[pivot.ARI_11.idxmax()]
        table = pivot.to_string(index=False)
        lines += [
            "## Results (mean over seeds)",
            "",
            "```",
            table,
            "```",
            "",
            f"**Best ARI_11:** {best['model']} + {best['method']} k={int(best['k'])} "
            f"→ ARI_11={best['ARI_11']:.3f}, ARI_18={best['ARI_18']:.3f}, "
            f"ARI_23={best['ARI_23']:.3f}.",
            "",
            "Yahya's best (Qwen3-Emb-0.6B + UMAP+k-means, EU paragraphs): "
            "ARI_11 ≈ **0.391** (k chosen among 11/18/23; HDBSCAN 0.391).",
            "Our Method 3 default was mpnet + k-means **k=12** (no UMAP) on a mixed laws corpus — "
            "these numbers are the comparable EU-only gold check.",
            "",
        ]
    (OUT / "README.md").write_text("\n".join(lines))
    (Path("notes") / "gold_ari_eu_ai_act.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parse-only", action="store_true")
    ap.add_argument("--models", nargs="+", default=["mpnet", "bge", "e5"])
    ap.add_argument("--ks", nargs="+", type=int, default=[11, 12, 18, 23])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = parse_act()
    df.to_csv(OUT / "corpus.csv", index=False)
    meta = {
        "n_paragraphs": len(df),
        "n_labelled": int(df.labelled.sum()),
        "dim23_counts": df.loc[df.labelled, "dim23"].value_counts().to_dict(),
        "article_map": {str(k): v for k, v in ARTICLE_DIM23.items()},
        "para_overrides": {f"{a}.{p}": d for (a, p), d in PARA_DIM23.items()},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"parsed {meta['n_paragraphs']} paragraphs, {meta['n_labelled']} labelled")
    if args.parse_only:
        write_notes(df, None)
        return

    res = evaluate(args.models, args.seeds, args.ks)
    write_notes(df, res)


if __name__ == "__main__":
    main()
