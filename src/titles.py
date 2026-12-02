"""Quick validation set: dimensions derived only from the headings of the national AI laws.

    python src/titles.py extract     # original headings -> data/processed/titles/titles.csv
    python src/titles.py translate   # headings only, Qwen 7B via Ollama (cached)
    python src/titles.py group       # 10-15 dimensions from the English headings, then each heading assigned

No embeddings: the LLM reads the list of headings. Titles of laws, chapters, sections and articles are kept,
tagged with their level.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request

import pandas as pd

from data import DATA, PROC, SOURCES, check_resources, extract

OUT = PROC / "titles"
MODEL = "qwen2.5:7b"
LAWS = ["kr_ai_basic_act_2026", "jp_ai_promotion_act_2025", "cn_genai_measures_2023", "cn_labelling_measures_2025",
        "it_law_132_2025", "br_pl2338_2024", "us_tx_traiga_2025"]
LAW_TITLES = {  # official titles, from data/national_laws/manifest.csv
    "kr_ai_basic_act_2026": "인공지능 발전과 신뢰 기반 조성 등에 관한 기본법",
    "jp_ai_promotion_act_2025": "人工知能関連技術の研究開発及び活用の推進に関する法律",
    "cn_genai_measures_2023": "生成式人工智能服务管理暂行办法",
    "cn_labelling_measures_2025": "人工智能生成合成内容标识办法",
    "it_law_132_2025": "Disposizioni e deleghe al Governo in materia di intelligenza artificiale",
    "br_pl2338_2024": "Dispõe sobre o desenvolvimento, o fomento e o uso ético e responsável da inteligência "
                      "artificial com base na centralidade da pessoa humana",
    "us_tx_traiga_2025": "Texas Responsible Artificial Intelligence Governance Act",
}
LANG = {"ko": "Korean", "ja": "Japanese", "zh": "Chinese", "it": "Italian", "pt": "Portuguese"}
FIXED = {  # law titles: official English titles from the manifest; generic headings Qwen got wrong
    **{t: en for t, en in zip(LAW_TITLES.values(), [
        "Framework Act on the Development of Artificial Intelligence and the Creation of a Foundation for Trust",
        "Act on Promotion of Research and Development, and Utilization of Artificial Intelligence-related Technology",
        "Interim Measures for the Management of Generative Artificial Intelligence Services",
        "Measures for Labeling Artificial Intelligence-Generated Synthetic Content",
        "Provisions and delegations to the Government on artificial intelligence",
        "Development, promotion and ethical and responsible use of AI based on the centrality of the human person",
        "Texas Responsible Artificial Intelligence Governance Act"])},
    "보칙": "Supplementary Provisions", "附则": "Supplementary Provisions", "总则": "General Provisions",
}


# ---------------------------------------------------------------- extract
def continued(blocks, i, stop, max_len=90):
    """Heading text spread over the following blocks (PDF line breaks)."""
    parts = []
    for b in blocks[i + 1:i + 4]:
        if re.match(stop, b) or len(b) > max_len:
            break
        parts.append(b)
    return parts


def headings(law: str) -> list[tuple[str, str, str]]:
    """(level, number, original title) in document order."""
    src = next(s for s in SOURCES if s.id == law)
    if law.startswith("jp_"):
        xml = (DATA / "national_laws/japan/JP_AI_Promotion_Act_2025_Act53_ja_eGov.xml").read_text()
        xml = xml[xml.find("<MainProvision"):]  # skip the table of contents
        out = []
        for tag, text in re.findall(r"<(ChapterTitle|ArticleCaption)>([^<]+)", xml):
            if tag == "ChapterTitle":
                num, title = re.match(r"(第.+?章)\s*(.+)", text).groups()
                out.append(("chapter", num, title))
            else:
                out.append(("article", "", text.strip("（）")))
        return out

    blocks, out = extract(src), []
    for i, b in enumerate(blocks):
        if law.startswith("kr_"):
            if b.startswith("부칙"):
                break
            if m := re.match(r"제(\d+)(장|절) (.+)", b):
                out.append(("chapter" if m[2] == "장" else "section", m[1], m[3]))
            elif m := re.match(r"제(\d+조(?:의\d+)?)\((.+?)\)", b):
                out.append(("article", m[1], m[2]))
        elif law.startswith("cn_"):
            if m := re.match(r"第([一二三四五六七八九十]+)章\s*(.+)", b):
                out.append(("chapter", m[1], m[2].replace(" ", "")))
        elif law.startswith("it_"):
            if m := re.match(r"Capo ([IVX]+) (.+)", b):
                out.append(("chapter", m[1], " ".join([m[2]] + continued(blocks, i, r"Art\.|Capo"))))
            elif m := re.match(r"Art\. (\d+)\.$", b):
                out.append(("article", m[1], " ".join(continued(blocks, i, r"\d+\. |Art\.|Capo", 200))))
        elif law.startswith("br_"):
            if m := re.match(r"(CAPÍTULO|Seção) ([IVXL]+) (.+)", b):
                rest = continued(blocks, i, r"Art\.|CAPÍTULO|Seção", 60)
                out.append(("chapter" if m[1] == "CAPÍTULO" else "section", m[2], " ".join([m[3]] + rest)))
        elif law.startswith("us_"):
            if m := re.match(r"(SUB)?CHAPTER ([A-Z0-9]+)\. (.+)", b):
                rest = [x for x in continued(blocks, i, r"Sec\.|SUB|CHAPTER") if x.isupper()]
                out.append(("section" if m[1] else "chapter", m[2], " ".join([m[3]] + rest)))
            elif m := re.match(r"Sec\.A(55[1-4]\.\d+)\.AA(.+)", b):
                text = b[m.start(2):] + " " + (blocks[i + 1] if i + 1 < len(blocks) else "")
                out.append(("article", m[1], re.match(r"([A-Z0-9 ,;'\-]+)", text)[1].strip()))
    return out


def extract_all():
    rows = []
    for law in LAWS:
        src = next(s for s in SOURCES if s.id == law)
        lang = "ja" if law.startswith("jp_") else src.lang
        rows.append(dict(law=law, jurisdiction=src.jurisdiction, lang=lang, level="law", number="",
                         title=LAW_TITLES[law]))
        rows += [dict(law=law, jurisdiction=src.jurisdiction, lang=lang, level=lv, number=n, title=t)
                 for lv, n, t in headings(law)]
    df = pd.DataFrame(rows).drop_duplicates(["law", "level", "number", "title"])
    df.insert(0, "id", range(len(df)))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "titles.csv", index=False)
    print(df.groupby(["jurisdiction", "level"]).size().unstack(fill_value=0))


# ---------------------------------------------------------------- LLM
def ask(prompt: str, max_tokens=2048) -> dict:
    check_resources("titles")
    body = {"model": MODEL, "prompt": prompt, "format": "json", "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 16384, "num_predict": max_tokens}}
    req = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode())
    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    try:
        out = json.loads(r["response"])
    except json.JSONDecodeError:
        out = {}
    return out if isinstance(out, dict) else {}


TRANSLATE_PROMPT = """Translate these {lang} headings of an AI law into short English headings.
Translate each one faithfully, keep the same numbering. Return JSON {{"1": "...", "2": "...", ...}}.

{items}"""


def translate():
    df = pd.read_csv(OUT / "titles.csv", dtype=str).fillna("")
    cache = OUT / "translations.json"
    done = json.loads(cache.read_text()) if cache.exists() else {}
    todo = df[(df.lang != "en") & ~df.id.isin(done)]
    for (law, lang), g in todo.groupby(["law", "lang"], sort=False):
        for start in range(0, len(g), 20):
            batch = g.iloc[start:start + 20]
            items = "\n".join(f"{k + 1}. {t}" for k, t in enumerate(batch.title))
            out = ask(TRANSLATE_PROMPT.format(lang=LANG[lang], items=items))
            for k, i in enumerate(batch.id):
                if str(out.get(str(k + 1), "")).strip():
                    done[i] = str(out[str(k + 1)]).strip()
            cache.write_text(json.dumps(done, ensure_ascii=False, indent=1))
            print(law, start + len(batch), "/", len(g))
    df["title_en"] = [FIXED.get(t) or (t if lang == "en" else done.get(i, "")) for i, t, lang in
                      zip(df.id, df.title, df.lang)]
    df["title_en"] = [t.capitalize() if t.isupper() else t for t in df.title_en]
    df.to_csv(OUT / "titles.csv", index=False)
    print("missing translations:", (df.title_en == "").sum())


# ---------------------------------------------------------------- group
PROCEDURAL = re.compile(r"^(purpose|definitions?|scope( of application)?|entry into force|effective date|"
                        r"general provisions|preliminary provisions|supplementary provisions|final (and transitional )?"
                        r"provisions|.*financial (invariance|neutrality).*|construction .*|applicability .*|"
                        r"relationship with other (acts|laws)|delegation .* cabinet order|review)\.?$", re.I)
GROUP_PROMPT = """Below are the headings (titles of laws, chapters, sections and articles) of national AI laws from
Korea, Japan, China, Italy, Brazil and Texas. Using ONLY these headings, propose 10-15 dimensions of AI regulation.
Rules: a dimension names WHAT is regulated (e.g. "Transparency towards users"), not a value or a legal form;
enforcement, penalties and sanctions are scoring axes, NOT dimensions; dimensions do not overlap; prefer dimensions whose headings come from several countries; ignore purely
procedural headings and generic ones ("Ethics", "Governance", "Safety" alone are too broad). For each dimension
give a label (2-6 words) and a one-sentence definition.
Return JSON {{"dimensions": [{{"label": "...", "definition": "..."}}]}}

Headings ([country] heading):
{items}"""
ASSIGN_PROMPT = """Dimensions of AI regulation:
{dims}
0. none (procedural or too generic)

Assign each heading below to the ONE dimension number it best belongs to.
Return JSON {{"<heading id>": <dimension number>, ...}} for every heading.

{items}"""


def group():
    df = pd.read_csv(OUT / "titles.csv", dtype=str).fillna("")
    keep = df[~df.title_en.str.strip().str.match(PROCEDURAL)]
    items = "\n".join(f"[{j}] {t}" for j, t in zip(keep.jurisdiction, keep.title_en))
    dims = ask(GROUP_PROMPT.format(items=items), max_tokens=1500).get("dimensions", [])
    dims = [d for d in dims if isinstance(d, dict) and d.get("label")]
    print(len(keep), "headings kept,", len(dims), "dimensions")

    dim_list = "\n".join(f"{k + 1}. {d['label']}: {d.get('definition', '')}" for k, d in enumerate(dims))
    assign = {}
    for start in range(0, len(keep), 30):
        batch = keep.iloc[start:start + 30]
        out = ask(ASSIGN_PROMPT.format(dims=dim_list, items="\n".join(
            f"{i}. [{j}] {t}" for i, j, t in zip(batch.id, batch.jurisdiction, batch.title_en))))
        for i in batch.id:
            v = out.get(i)
            assign[i] = int(v) if str(v).isdigit() and int(v) <= len(dims) else 0
    df["dimension"] = [dims[assign[i] - 1]["label"] if assign.get(i) else ("procedural" if i not in assign else "none")
                       for i in df.id]
    df.to_csv(OUT / "titles_assigned.csv", index=False)

    for d in dims:
        g = df[df.dimension == d["label"]]
        d["n_headings"], d["jurisdictions"] = len(g), sorted(g.jurisdiction.unique())
        d["headings"] = [f"[{j}] {t}" for j, t in zip(g.jurisdiction, g.title_en)]
    (OUT / "dimensions.json").write_text(json.dumps(dims, ensure_ascii=False, indent=1))
    for d in dims:
        print(f"\n{d['label']} ({d['n_headings']} headings, {len(d['jurisdictions'])} countries: "
              f"{', '.join(d['jurisdictions'])})\n  {d.get('definition', '')}")
        for h in d["headings"][:6]:
            print("   -", h)
    print("\nnot assigned:", (df.dimension == "none").sum(), "| procedural:", (df.dimension == "procedural").sum())


if __name__ == "__main__":
    {"extract": extract_all, "translate": translate, "group": group}[sys.argv[1]]()
