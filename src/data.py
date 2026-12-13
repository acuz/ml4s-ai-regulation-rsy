"""Tier 1 data: source texts, translation of non-English laws, paragraph corpus balanced by jurisdiction bloc.

This module lists the 26 source documents (SOURCES), extracts their text blocks from PDF or HTML,
translates the non-English laws with a local LLM, and cuts the texts into units of 40-250 words.

    python src/data.py translate      # once; Qwen 7B via Ollama, cached in data/processed/translations/
    python src/data.py corpus         # writes data/processed/t1/corpus_<variant>.csv

Inclusion rule for the core corpus: AI-specific, normative, issued by a public authority, one version per
instrument, full text public.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pymupdf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROC = DATA / "processed"
TRANSLATIONS = PROC / "translations"
T1 = PROC / "t1"
BLOCS = ["EU", "US", "Asia", "Other national", "International"]


# ---------------------------------------------------------------- sources
@dataclass
class Source:
    id: str
    path: str                  # relative to data/
    bloc: str
    jurisdiction: str
    binding: bool
    tags: tuple = ("core",)    # core | legacy9 | extra | general_law
    lang: str = "en"
    pages: tuple | None = None  # PDF page range [start, end)
    stop_at: str | None = None  # drop everything from the first block containing this
    selector: str | None = None  # HTML element holding the text


P, NL = "policy/", "national_laws/"
SOURCES = [
    Source("eu_ai_act_2024", P + "eu_ai_act_2024_1689_en.pdf", "EU", "EU", True, ("core", "legacy9")),
    Source("eu_hleg_ethics_2019", P + "eu_hleg_ethics_guidelines_trustworthy_ai_2019.pdf", "EU", "EU", False, ("core", "legacy9")),
    Source("eu_omnibus_ai_2026", P + "eu_digital_omnibus_ai_2026_1744_en.pdf", "EU", "EU", True, ("legacy9",)),
    Source("eu_hleg_altai_2020", P + "eu_hleg_altai_2020.pdf", "EU", "EU", False, ("legacy9",)),
    Source("eu_gdpr_2016", P + "eu_gdpr_2016_679_en.pdf", "EU", "EU", True, ("general_law",)),
    Source("eu_dsa_2022", P + "eu_dsa_2022_2065_en.pdf", "EU", "EU", True, ("general_law",)),
    Source("eu_pld_2024", P + "eu_product_liability_directive_2024_2853_en.pdf", "EU", "EU", True, ("general_law",)),
    Source("us_nist_rmf_2023", P + "nist_ai_100-1_rmf_2023.pdf", "US", "US-federal", False, ("core", "legacy9")),
    Source("us_nist_genai_2024", P + "nist_ai_600-1_genai_profile_2024.pdf", "US", "US-federal", False, ("core", "legacy9")),
    Source("us_tx_traiga_2025", NL + "us_texas/TX_HB149_89R_TRAIGA_enrolled.pdf", "US", "US-Texas", True),
    Source("kr_ai_basic_act_2026", NL + "korea/KR_AI_Basic_Act_current_Law21311_eff2026-07-21_ko_lawgokr.pdf",
           "Asia", "Korea", True, lang="ko"),
    Source("jp_ai_promotion_act_2025", NL + "japan/JP_AI_Promotion_Act_2025_Act53_en_MOJ_JLT.pdf", "Asia", "Japan", True),
    Source("cn_genai_measures_2023", NL + "china/CN_Generative_AI_Interim_Measures_2023_zh_CAC.html",
           "Asia", "China", True, lang="zh", selector="#BodyLabel"),
    Source("cn_labelling_measures_2025", NL + "china/CN_AI_Generated_Content_Labeling_Measures_2025_zh_CAC.html",
           "Asia", "China", True, lang="zh", selector="#BodyLabel"),
    Source("it_law_132_2025", NL + "italy/IT_Legge_2025-09-23_n132_IA_GU_SG223_2025-09-25_full_issue.pdf",
           "Other national", "Italy", True, lang="it", pages=(2, 13), stop_at="LAVORI PREPARATORI"),
    Source("br_pl2338_2024", NL + "brazil/BR_PL2338-2023_Senado_Parecer208-2024_redacao_final_turno_suplementar.pdf",
           "Other national", "Brazil", False, lang="pt", pages=(1, None)),
    Source("intl_oecd_2024", P + "oecd_ai_recommendation_2024.pdf", "International", "OECD", False, ("core", "legacy9")),
    Source("intl_g7_principles_2023", P + "g7_hiroshima_guiding_principles_2023.pdf", "International", "G7", False),
    Source("intl_g7_code_2023", P + "g7_hiroshima_code_of_conduct_2023.pdf", "International", "G7", False),
    Source("intl_un_78_265_2024", P + "un_ares_78_265_2024_en.pdf", "International", "UN", False),
    Source("intl_bletchley_2023", P + "bletchley_declaration_2023.html", "International", "AI summits", False, ("core", "legacy9")),
    Source("intl_seoul_2024", P + "seoul_declaration_2024.html", "International", "AI summits", False, ("core", "legacy9")),
    Source("intl_ai_safety_report_2025", P + "intl_ai_safety_report_2025.pdf", "International", "AI Safety Report", False,
           ("extra",)),
    Source("intl_ai_safety_report_2026", P + "intl_ai_safety_report_2026.pdf", "International", "AI Safety Report", False,
           ("extra",)),
    # to download by hand (the sites block scripts)
    Source("intl_coe_convention_2024", P + "coe_ai_framework_convention_cets225_2024.pdf", "International", "Council of Europe", True),
    Source("intl_unesco_2021", P + "unesco_ai_ethics_recommendation_2021.pdf", "International", "UNESCO", False),
]

PAGE_NOISE = re.compile(r"^(법제처\s+\d+\s+국가법령정보센.*|터|—\s*\d+\s*—|GAZZETTA UFFICIALE.*|Serie generale.*|"
                        r"\d{1,2}-\d{1,2}-\d{4}|SENADO FEDERAL|\d{1,3})$")


def clean(text: str) -> str:
    """Join words hyphenated across a line break, collapse all whitespace, and return the stripped text."""
    return re.sub(r"\s+", " ", re.sub(r"-\n(\w)", r"\1", text)).strip()


def extract(src: Source) -> list[str]:
    """Text blocks of a source, in its original language."""
    path = DATA / src.path
    if path.suffix == ".pdf":
        start, end = src.pages or (0, None)
        blocks = [b[4] for page in list(pymupdf.open(path))[start:end] for b in page.get_text("blocks")]
    else:
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        root = soup.select_one(src.selector) if src.selector else (soup.find("main") or soup)
        blocks = [p.get_text(" ") for p in root.find_all(["p", "li"])]
    out = []
    for b in map(clean, blocks):
        if src.stop_at and src.stop_at in b:
            break
        if b and not PAGE_NOISE.match(b):
            out.append(b)
    return out


def english_blocks(src: Source) -> list[str] | None:
    """Return the English text blocks of a source (extracted or from its cached translation), or None if missing."""
    if src.lang == "en":
        return extract(src) if (DATA / src.path).exists() else None
    path = TRANSLATIONS / f"{src.id}.txt"
    return path.read_text().split("\n\n") if path.exists() else None


# ---------------------------------------------------------------- resources
def check_resources(context: str = "", min_disk_gb: float = 3, min_free_mem_pct: float = 10):
    """Stop before the Mac runs out of disk (swap needs disk) or memory. Run one heavy job at a time."""
    disk = shutil.disk_usage("/").free / 1e9
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    mem = float(m.group(1)) if (m := re.search(r"free percentage: (\d+)%", out)) else 100
    if disk < min_disk_gb or mem < min_free_mem_pct:
        raise RuntimeError(f"{context}: {disk:.1f} GB disk, {mem:.0f}% memory free. "
                           "Stop other jobs (`ollama stop <model>`) or restart the Mac; cached work is kept.")


# ---------------------------------------------------------------- translation
LANG = {"ko": "Korean", "zh": "Chinese", "it": "Italian", "pt": "Portuguese"}
TRANSLATE_PROMPT = """Translate the following {lang} legal text into English.
Translate faithfully and completely, keep article and paragraph numbers, keep one line per paragraph.
Output only the English translation, nothing else.

{text}"""


def segments(blocks: list[str], max_chars: int) -> list[str]:
    """Group consecutive blocks into newline-joined segments of at most `max_chars` characters (one LLM call each).

    A single block longer than `max_chars` is kept whole in its own segment.
    """
    out, cur = [], []
    for b in blocks:
        if cur and sum(map(len, cur)) + len(b) > max_chars:
            out.append("\n".join(cur))
            cur = []
        cur.append(b)
    return out + ["\n".join(cur)] if cur else out


def translate_all(model: str = "qwen2.5:7b"):
    """Segment by segment, cached in <id>.jsonl so an interrupted run resumes. Output: <id>.txt."""
    TRANSLATIONS.mkdir(parents=True, exist_ok=True)
    for src in [s for s in SOURCES if s.lang != "en" and (DATA / s.path).exists()]:
        segs = segments(extract(src), 1200 if src.lang in ("ko", "zh") else 1800)
        cache = TRANSLATIONS / f"{src.id}.jsonl"
        done = [json.loads(line) for line in cache.open()] if cache.exists() else []
        with cache.open("a") as f:
            for i in range(len(done), len(segs)):
                check_resources(f"translate {src.id}")
                body = {"model": model, "stream": False,
                        "prompt": TRANSLATE_PROMPT.format(lang=LANG[src.lang], text=segs[i]),
                        "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 3072}}
                req = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode())
                r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
                rec = {"segment": i, "model": model, "source": segs[i], "english": r["response"].strip(),
                       "prompt_tokens": r.get("prompt_eval_count", 0), "output_tokens": r.get("eval_count", 0),
                       "seconds": round(r.get("total_duration", 0) / 1e9, 1)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done.append(rec)
                print(f"  {src.id} {i + 1}/{len(segs)}", flush=True)
        lines = [ln.strip() for rec in done for ln in rec["english"].split("\n") if ln.strip()]
        (TRANSLATIONS / f"{src.id}.txt").write_text("\n\n".join(lines))


# ---------------------------------------------------------------- corpus
MIN_WORDS, MAX_WORDS, CAP_WORDS_PER_BLOC = 40, 250, 25_000
SKIP = re.compile(r"https?://|doi\.org|\(\d{4}\);|unofficial translation|All rights reserved|ISBN|"
                  r"Open Government Licence|cookies", re.I)
AI_TERMS = re.compile(r"\b(?:artificial intelligence|AI|algorithm\w*|automated decision\w*|machine learning|profiling)\b")
NORMATIVE = re.compile(r"\b(?:shall|must|should|may not|prohibit\w*|required to|obliged to|obligation\w*|"
                       r"ensure\w*|penalt\w*|fines?)\b", re.I)
VARIANTS = {  # name: (source tags, cap words per bloc)
    "core": ({"core"}, True),
    "core_uncapped": ({"core"}, False),
    "core_plus_general": ({"core", "general_law"}, True),
    "legacy9": ({"legacy9"}, False),
}


HEAD_LINE = re.compile(r"^(?:CHAPTER|SECTION|TITLE|PART|ANNEX|SUBCHAPTER|CAPO|CAPÍTULO|SEÇÃO|SEZIONE)\b", re.I)
ARTICLE = re.compile(r"^(?:Article|Art\.|Articolo|Artigo|Sec\.|Section|§)\s*\d+[a-z]?(?:[.\-]\d+)*\.?", re.I)
NUMBERED = re.compile(r"(?:^|\s)(?:1\.|\(1\)|1\)|\(a\))\s")
PAREN_TITLE = re.compile(r"\b((?:Article|Art\.)\s*\d+[a-z]?)\s*\([^)]{1,80}\)")
CAPS_TITLE = re.compile(r"^[A-Z][A-Z0-9 ,;:'&/\-]{3,}\.\s")   # Texas: "DISCLOSURE TO CONSUMERS. (a) ..."

def strip_heading(b: str) -> str:
    """Remove article/chapter headings so the clustering cannot rediscover the heading-based grid."""
    b = b.strip()
    words = b.split()
    if HEAD_LINE.match(b) and len(words) <= 20:          # "CHAPTER III HIGH-RISK AI SYSTEMS", "ANNEX III"
        return ""
    m = ARTICLE.match(b)
    if m:                                                 # "Article 14 Human oversight 1. High-risk AI systems shall..."
        rest = b[m.end():].strip()
        rest = re.sub(r"^\([^)]{1,80}\)\s*", "", rest)   # "Article 15 (Data governance) ..."
        rest = CAPS_TITLE.sub("", rest).strip()
        p = NUMBERED.search(rest)
        if p and p.start() < 150:
            return rest[p.start():].strip()
        if len(rest.split()) <= 12 and not rest.endswith((".", ";", ":")):
            return ""                                     # the block is only the heading
        return rest
    if len(words) <= 8 and not b.endswith((".", ";", ":", ",")):
        return ""                                         # short title line ("Human oversight")
    return PAREN_TITLE.sub(r"\1", b)                      # "Article 15 (Data governance)" -> "Article 15"


def units_of(blocks: list[str]) -> list[str]:
    """Merge consecutive blocks up to MIN_WORDS (legal texts have many short paragraphs), split above MAX_WORDS."""
    units, cur = [], []
    for b in blocks:
        if SKIP.search(b):
            continue
        b = strip_heading(b)
        if not b:
            continue
        cur.append(b)
        if len(" ".join(cur).split()) >= MIN_WORDS:
            units.append(" ".join(cur))
            cur = []
    words = [u.split() for u in units]
    return [" ".join(w[i:i + MAX_WORDS]) for w in words for i in range(0, len(w), MAX_WORDS)]


def build_corpus(variant: str) -> pd.DataFrame:
    """Build the unit table of one corpus variant (see VARIANTS) and return it with unit ids.

    Units of general laws (GDPR, DSA, ...) are kept only if they mention AI. In capped variants, units are
    shuffled with seed 0 and each bloc keeps units until it reaches CAP_WORDS_PER_BLOC words.
    """
    tags, capped = VARIANTS[variant]
    rows = []
    for src in SOURCES:
        if not tags & set(src.tags):
            continue
        blocks = english_blocks(src)
        if blocks is None:
            print(f"  missing: {src.id}")
            continue
        for u in units_of(blocks):
            if "general_law" in src.tags and not AI_TERMS.search(u):
                continue
            rows.append({"source": src.id, "bloc": src.bloc, "jurisdiction": src.jurisdiction,
                         "binding": src.binding, "translated": src.lang != "en", "text": u})
    df = pd.DataFrame(rows).drop_duplicates("text")
    df["n_words"] = df.text.str.split().str.len()
    df["normative"] = df.text.str.contains(NORMATIVE)
    if capped:
        df = df.sample(frac=1, random_state=0)
        df = df[df.groupby("bloc").n_words.cumsum() <= CAP_WORDS_PER_BLOC]
    df = df.assign(bloc=pd.Categorical(df.bloc, BLOCS)).sort_values(["bloc", "source"], kind="stable")
    df.insert(0, "unit_id", [f"u{i:05d}" for i in range(len(df))])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["translate"]:
        translate_all()
    elif sys.argv[1:] == ["corpus"]:
        T1.mkdir(parents=True, exist_ok=True)
        for v in VARIANTS:
            df = build_corpus(v)
            df.to_csv(T1 / f"corpus_{v}.csv", index=False)
            share = (df.groupby("bloc", observed=True).n_words.sum() / df.n_words.sum()).round(2).to_dict()
            print(f"{v}: {len(df)} units, {df.n_words.sum():,} words, bloc shares {share}")
    else:
        print(__doc__)
