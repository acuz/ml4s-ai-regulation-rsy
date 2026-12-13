"""Download the raw law texts from their official sources and check that they are exactly our version.

The raw texts cannot be put on GitHub. data/raw/SOURCES.csv (versioned) has one row per text: identifier,
official URL, date consulted, expected file name and SHA-256. This script downloads each text into data/raw/
and checks its SHA-256, so you get byte-for-byte the files we used.

    python scripts/download_laws.py                  # download what is missing into data/raw/, then check
    python scripts/download_laws.py --check          # only check the files already there
    python scripts/download_laws.py --dest data      # legacy layout read by src/data.py today (data/policy/...)
    python scripts/download_laws.py --write-sources  # (maintainers) rebuild SOURCES.csv from our local copies

Some sites block automatic downloads (EUR-Lex, law.go.kr, CAC, Senado...). For those the script prints the
URL and the exact place where to save the file by hand; run --check afterwards.
A file that is already there is never downloaded again nor overwritten: if its hash differs, the script only
reports it (expected and actual SHA-256) and exits with code 1.

Inputs:  data/raw/SOURCES.csv; with --write-sources: SOURCES of src/data.py, <from-dir>/policy/manifest.csv,
         <from-dir>/national_laws/manifest.csv and the local copies of the texts
Outputs: the raw texts under --dest (default data/raw/); with --write-sources: data/raw/SOURCES.csv
Seed:    not random
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES_CSV = ROOT / "data/raw/SOURCES.csv"
COLUMNS = ["id", "tier1_id", "file", "url", "download_url", "retrieved", "bytes", "sha256", "language", "note"]

# Tier 1 identifier (src/data.py) -> Tier 2 instrument identifier (docs/tier2/codebook.yaml)
T2_ID = {
    "eu_ai_act_2024": "EU_AIACT_2024", "eu_omnibus_ai_2026": "EU_OMNIBUS_2026", "eu_dsa_2022": "EU_DSA_2022",
    "eu_gdpr_2016": "EU_GDPR_2016", "eu_pld_2024": "EU_PLD_2024", "eu_hleg_ethics_2019": "EU_HLEG_2019",
    "eu_hleg_altai_2020": "EU_ALTAI_2020", "us_nist_rmf_2023": "US_NIST_RMF_2023",
    "us_nist_genai_2024": "US_NIST_GAI_2024", "us_tx_traiga_2025": "US_TX_TRAIGA_2025",
    "br_pl2338_2024": "BR_PL2338", "it_law_132_2025": "IT_L132_2025", "cn_genai_measures_2023": "CN_GENAI_2023",
    "cn_labelling_measures_2025": "CN_LABEL_2025", "jp_ai_promotion_act_2025": "JP_AIPROMO_2025",
    "kr_ai_basic_act_2026": "KR_AIBASIC_2026", "intl_oecd_2024": "INT_OECD_2024",
    "intl_g7_code_2023": "INT_G7_CODE_2023", "intl_g7_principles_2023": "INT_G7_PRINC_2023",
    "intl_bletchley_2023": "INT_BLETCHLEY_2023", "intl_seoul_2024": "INT_SEOUL_2024",
    "intl_un_78_265_2024": "INT_UN_78265", "intl_ai_safety_report_2025": "INT_AISR_2025",
    "intl_ai_safety_report_2026": "INT_AISR_2026",
}
# CELLAR URIs (publications.europa.eu/resource/celex/...) negotiate the format; EUR-Lex serves the PDF directly.
EURLEX_PDF = "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:{celex}"
UA = "Mozilla/5.0 (research reproduction; CS-433 EPFL)"


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks of 1 MiB."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_sources(data_dir: Path):
    """Build SOURCES.csv from src/data.py (which file each text comes from) and the manifests (URL, date)."""
    from data import SOURCES
    manifest = {}
    for m in [data_dir / "policy/manifest.csv", data_dir / "national_laws/manifest.csv"]:
        prefix = m.parent.name + "/"
        with open(m, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("file"):
                    manifest[prefix + r["file"]] = r
    rows = []
    for s in SOURCES:
        if s.id not in T2_ID:
            continue                                  # CoE and UNESCO: listed in data.py but not in the corpus
        path = data_dir / s.path
        if not path.exists():
            print(f"missing locally, row written without hash: {s.path}")
        m = manifest.get(s.path, {})
        url = m.get("source_url", "")
        dl = url
        if "publications.europa.eu/resource/celex/" in url:
            dl = EURLEX_PDF.format(celex=url.rsplit("/", 1)[1])
        note = m.get("licence") or m.get("official") or ""
        if s.lang != "en":
            note = (note + "; " if note else "") + f"read through our English translation (data/processed/translations/{s.id}.txt)"
        rows.append({"id": T2_ID[s.id], "tier1_id": s.id, "file": s.path, "url": url, "download_url": dl,
                     "retrieved": m.get("retrieved", ""), "bytes": path.stat().st_size if path.exists() else "",
                     "sha256": sha256(path) if path.exists() else "", "language": s.lang, "note": note})
    SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SOURCES_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} texts -> {SOURCES_CSV}")


def fetch(url: str, dest: Path, timeout: int = 60) -> None:
    """Download `url` into `dest`, sending the User-Agent UA (some official sites refuse requests without one)."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,text/html,*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        f.write(r.read())


def main():
    """Download the missing texts (unless --check), check every SHA-256, list what must be fetched by hand.

    Exits with code 1 if a file is missing or has another hash. With --write-sources, rebuild SOURCES.csv instead.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=ROOT / "data/raw", help="where the raw texts go (default data/raw)")
    ap.add_argument("--check", action="store_true", help="only check the hashes of the files already there")
    ap.add_argument("--write-sources", action="store_true", help="rebuild SOURCES.csv from the local copies")
    ap.add_argument("--from-dir", type=Path, default=ROOT / "data",
                    help="with --write-sources: folder holding policy/ and national_laws/ (default data/)")
    a = ap.parse_args()
    if a.write_sources:
        return write_sources(a.from_dir)

    rows = list(csv.DictReader(open(SOURCES_CSV, encoding="utf-8")))
    ok, manual, bad = [], [], []
    for r in rows:
        path = a.dest / r["file"]
        if not path.exists() and not a.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            try:
                fetch(r["download_url"] or r["url"], tmp)
                tmp.rename(path)
            except Exception as e:                    # blocked site, timeout, captcha page...
                tmp.unlink(missing_ok=True)
                manual.append((r, f"{type(e).__name__}: {e}"))
                continue
        if not path.exists():
            manual.append((r, "not present"))
            continue
        h = sha256(path)
        if h == r["sha256"]:
            ok.append(r["id"])
        else:
            bad.append((r, h))
    print(f"\n{len(ok)} / {len(rows)} texts present with the expected SHA-256")
    for r, h in bad:
        print(f"  HASH DIFFERS  {r['id']:20s} {a.dest / r['file']}\n"
              f"                expected {r['sha256']}\n                got      {h}\n"
              f"                (the site may serve a newer version: keep ours from the shared folder)")
    if manual:
        print("\nDownload these by hand (the site blocks scripts), then run with --check:")
        for r, why in manual:
            print(f"  {r['id']:20s} {r['url']}\n{'':22s}-> save as {a.dest / r['file']}   [{why}]")
    sys.exit(0 if not bad and not manual else 1)


if __name__ == "__main__":
    main()
