"""Tier 2 instruments: codebook ids <-> Tier 1 sources (src/data.py).

TIER1_SOURCE maps each of the 24 codebook instrument ids to the Tier 1 source with the same text, so that
Tier 2 reads exactly the files of Tier 1. instruments() joins the two and fails if a mapping is missing.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from data import SOURCES

ROOT = Path(__file__).resolve().parents[2]

CODEBOOK = ROOT / "docs/tier2/codebook.yaml"

# codebook instrument_id -> Tier 1 source id (same files as Tier 1, decided 2026-12-02)
TIER1_SOURCE = {
    "EU_AIACT_2024": "eu_ai_act_2024",
    "EU_OMNIBUS_2026": "eu_omnibus_ai_2026",
    "EU_DSA_2022": "eu_dsa_2022",
    "EU_GDPR_2016": "eu_gdpr_2016",
    "EU_PLD_2024": "eu_pld_2024",
    "EU_HLEG_2019": "eu_hleg_ethics_2019",
    "EU_ALTAI_2020": "eu_hleg_altai_2020",
    "US_NIST_RMF_2023": "us_nist_rmf_2023",
    "US_NIST_GAI_2024": "us_nist_genai_2024",
    "US_TX_TRAIGA_2025": "us_tx_traiga_2025",
    "BR_PL2338": "br_pl2338_2024",
    "IT_L132_2025": "it_law_132_2025",
    "CN_GENAI_2023": "cn_genai_measures_2023",
    "CN_LABEL_2025": "cn_labelling_measures_2025",
    "JP_AIPROMO_2025": "jp_ai_promotion_act_2025",
    "KR_AIBASIC_2026": "kr_ai_basic_act_2026",
    "INT_OECD_2024": "intl_oecd_2024",
    "INT_G7_CODE_2023": "intl_g7_code_2023",
    "INT_G7_PRINC_2023": "intl_g7_principles_2023",
    "INT_BLETCHLEY_2023": "intl_bletchley_2023",
    "INT_SEOUL_2024": "intl_seoul_2024",
    "INT_UN_78265": "intl_un_78_265_2024",
    "INT_AISR_2025": "intl_ai_safety_report_2025",
    "INT_AISR_2026": "intl_ai_safety_report_2026",
}


def load_codebook(path: Path = CODEBOOK) -> dict:
    """Load the codebook YAML (default: docs/tier2/codebook.yaml) and return it as a dict."""
    return yaml.safe_load(path.read_text())


def instruments(codebook: dict | None = None) -> list[dict]:
    """Codebook instrument rows, each with its Tier 1 `source` (Source object). Fails if a mapping is missing."""
    cb = codebook or load_codebook()
    by_id = {s.id: s for s in SOURCES}
    rows = []
    for ins in cb["instruments"]:
        sid = TIER1_SOURCE.get(ins["id"])
        if sid is None or sid not in by_id:
            raise KeyError(f"no Tier 1 source for instrument {ins['id']}")
        rows.append({**ins, "source": by_id[sid]})
    extra = set(TIER1_SOURCE) - {i["id"] for i in cb["instruments"]}
    if extra:
        raise KeyError(f"instruments mapped but not in the codebook: {sorted(extra)}")
    return rows


def dimension_ids(codebook: dict | None = None) -> list[str]:
    """Return the dimension ids of the codebook (D01 ... D11), in codebook order."""
    cb = codebook or load_codebook()
    return [d["id"] for d in cb["dimensions"]]
