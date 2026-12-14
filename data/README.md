# Data sources

What is in this folder, where it comes from, and what to watch out for. Everything is public. Sections 1–3
are a tentative starting corpus (built on 2 Nov 2026), not a final one. Large files are not in git; they are
in the [shared data folder](https://alumnisssup-my.sharepoint.com/:f:/g/personal/angelo_cuzzola_santannapisa_it/IgBpfL8lYZ-RT6VFLdf0KPOgAcL2D5o_AY_H2KH57oY2VdM?e=01LxXT).

| Source | In this repo | Licence |
|---|---|---|
| [1. Conference papers on AI ethics, fairness and governance](#1-conference-papers) | `conferences/` | OpenAlex metadata CC0; abstracts belong to their authors |
| [2. Legal and governance scholarship (OpenAlex)](#2-legal-and-governance-scholarship-openalex) | `scholarship/` (CSV); abstracts in the shared folder | CC0 (OpenAlex) |
| [3. International frameworks and EU legal texts](#3-international-frameworks-and-eu-legal-texts) | `policy/` (17 of 28 documents) | see `policy/manifest.csv` |
| [4. EU AI Act in 24 languages (CELLAR)](#4-eu-ai-act-in-24-languages-cellar) | shared folder, `eu_ai_act/` | EU reuse policy |
| [5. National AI laws](#5-national-ai-laws) | shared folder, `national_laws/` | see `national_laws/manifest.csv` |
| [6. OECD Digital STRI](#6-oecd-digital-stri) | `external/oecd_stri/` | OECD terms (CC BY 4.0 type) |
| [7. Other indices and datasets, not checked in detail](#7-other-indices-and-datasets-not-checked-in-detail) | no | see each |


## 0. Where the pipeline's data lives

Sections 1–7 describe the sources. This section maps `data/` to the pipeline: what each folder holds, which step
makes it and which step reads it. The plan of 10 Dec proposed a `data/processed/tier1/` folder (task B1). We
kept the Tier 1 data where the Tier 1 code reads it (`data/processed/m3/`, `translations/`, `titles/`,
`data/reviewed/`) and document it here instead: a copy under `tier1/` would put every Tier 1 file in git twice,
with nothing reading the copy, and the Tier 1 code must not change (decision of 12 Dec).

| Folder | What | Made by | Read by | In git |
|---|---|---|---|---|
| `raw/SOURCES.csv` | the 24 law texts: official URL, date, file name, SHA-256 | B2 | `scripts/download_laws.py` | yes |
| `policy/`, `national_laws/`, `eu_ai_act/` | raw law texts (sections 3–5) | `scripts/download_laws.py --dest data` | `src/data.py` (Tier 1 units, Tier 2 provisions) | `policy/`: the 17 documents whose licence allows it; the others: no |
| `conferences/`, `scholarship/` | research abstracts (sections 1–2) | download of 2 Nov | `src/tier1/crr.py` (corpora `abstracts`, `all`, `all_bal`) | `conferences/`: yes; `scholarship/`: no (shared folder) |
| `external/oecd_stri/` | OECD Digital STRI (section 6) | download of 10 Nov | `scripts/tier2/index_and_stri.py` | yes |
| `processed/translations/` | Qwen 2.5 7B translations of the 5 non-English texts | `python src/data.py translate` | `src/data.py` | yes |
| `processed/m3/laws_nohead/` | **Tier 1 final run**: corpus (3,778 units), rounds r0 / rc / r1 (`dimensions.json`, LLM cache), validation | `src/tier1/crr.py` | Tier 2 (`dimensions`), A8–A10, B6, `notebooks/gpu/tier1_pipeline.ipynb` | yes, except `*.npy` |
| `processed/m3/all_notitles/` | Tier 1, laws + abstracts without headings | `src/tier1/crr.py` | report Table VIII (laws + abstracts), B7 | yes, except `*.npy` |
| `processed/m3/laws/`, `abstracts/`, `all/`, `all_bal/` | Tier 1 first iteration, with headings (robustness) | `src/tier1/crr.py` | A9 (`with_headings` rows), B3, B4 | yes, except `*.npy` |
| `processed/m3/eu_ai_act_gold/` | earlier check: ARI on labelled AI Act paragraphs | `history/src/gold_ari.py` | not used by the reported numbers | yes |
| `processed/m3_colab*/` | summary tables of the Colab matrix runs (the runs themselves are not in git) | Colab notebooks | report Appendix B-E (time), choice of the embedding | top-level CSVs only |
| `processed/titles/` | dimensions from the headings of the national laws | `history/src/titles.py` | earlier check, not used by the reported numbers | yes |
| `reviewed/` | reviewed dimension lists (human review of rc) | review, then A8 checks it (`results/tier1/m3/review/reviewed.json`) | r1 rounds | yes |
| `processed/tier1/rebuild/` | Tier 1 corpus, embeddings and clusters rebuilt for B3–B6 | `scripts/tier1/build_runs.py` | B3–B6 | no (rebuilt at every run) |
| `processed/tier2/units/`, `emb/` | Tier 2 units, ids of the embedded units | `scripts/tier2/build_units.py`, `embed.py` | `retrieve.py` | yes (embeddings `*.npy`: no) |
| `processed/tier2/provisions_v3/` | **the 1,320 provisions scored by every method** | `scripts/tier2/retrieve.py` | every method, `validate.py`, the index | yes |
| `processed/tier2/split_v1/`, `validation_inputs/`, `v10_segments/` | tune / test split, inputs of the checks (calibration, counterfactuals, controls, V5 sample), V10 segments | `make_split.py`, `make_validation_inputs.py`, `make_v10_segments.py` | `validate.py`, the LLM and NLI runs | yes |
| `processed/tier2/dev_sample_v2/`, `silver_core/` | dev sample and Tier 1 silver labels (V4) | `scripts/tier2/make_dev_sample.py`, `silver_confidence.py` | M1 development, `check_retrieval.py` (V4), `tune_m2.py` | yes |
| `processed/tier2/scores_rules_v2/`, `scores_qwen_vllm_v1/` | the runs that produced the v2 M1 scores and the Qwen scores (tries on tune, final on test) | `m1_try.py`, `notebooks/gpu/tier2_qwen_final.ipynb` | copied to `results/tier2/method_runs/rules/`, `qwen/` | yes |
| `processed/tier2/scores_rules_v3/` | rules v3 (the final M1, v3) | `rules_v3_try.py` | `results/tier2/method_runs/rules_v3/` | yes |
| `processed/tier2/final_B_rel0.5/`, `llm_tries/`, `tuning_m2/` | NLI and Llama runs on the cluster | `scripts/kuma/*.sbatch` | rebuilt into `results/tier2/method_runs/nli/`, `llama_try5/` by `scripts/kuma/collect_b.py` | no (outputs of a rerun) |

The `*.npy` files are not in git (`.gitignore`), with exceptions for the two final CRR runs: their k-means labels
(`m3/laws_nohead/clusters/mpnet_kmeans_k12/seed<s>.npy`, `m3/all_notitles/clusters/mpnet+gc_kmeans_k12/seed<s>.npy`)
their r1 paragraph → dimension labels (`rounds/<cfg>/r1/seed<s>/labels.npy`) and, for the laws run, the r0 and rc
labels (report Table II, agreement between seeds), so that `notebooks/gpu/tier1_pipeline.ipynb` (reproduce mode),
`notebooks/tier1.ipynb` and `scripts/tier1/dimensions_table.py` run from git. The embeddings (12 and 68 MB) and the
labels of the other runs are not in git; embeddings and clusters are rebuilt by `scripts/tier1/build_runs.py`.

A `labels.npy` gives each paragraph the index of its dimension. The files written by the LLM run (`crr.finalise`)
index the merged list before the dimensions with too little support are dropped; those rebuilt by
`scripts/tier1/rebuild_labels.py` (the r1 files in git) index the kept list (0–10). The two agree when no dimension
was dropped; `scripts/tier1/dimensions_table.py` reads both.
---

## 1. Conference papers

**What.** Metadata and abstracts of papers from computing venues on AI ethics, fairness and governance.

**Provider.** OpenAlex (FAccT, AIES, EAAMO, CSLAW) and PMLR (FAT* 2018, ICML position papers).

**Files.**
- `conferences/conferences.jsonl`: one record per paper with `venue`, `source`, `id`, `doi`, `title`, `year`,
  `type`, `authors`, `countries`, `cited_by`, `is_oa`, `pdf_url`, `landing_url`, `abstract`.
- `conferences/conferences.csv`: the same records without `abstract`, plus a `has_abstract` flag.

**Coverage.** 2,872 papers, 2,814 with an abstract, 1,928 with a PDF link.

| Venue | Years | Papers | Source |
|---|---|---|---|
| ACM FAccT | 2019–2026 | 1,239 | OpenAlex S4363608463 |
| AAAI/ACM AIES | 2018–2026 | 1,285 | OpenAlex S5407048695 |
| ACM EAAMO | 2021–2025 | 123 | OpenAlex S7407105071 |
| ACM CSLAW | 2019–2026 (see quirks) | 57 | OpenAlex S7407107587 |
| FAT* 2018 | 2018 | 20 | PMLR vol. 81 |
| ICML "Position:" papers | 2024, 2025 | 75 + 73 | PMLR vol. 235 and 267 |

**Format.** JSON Lines and CSV, UTF-8.

**Licence and citation.** OpenAlex data is CC0 (https://openalex.org/about). Abstracts are the authors' and
publishers' text; use them for research, do not republish them. Cite OpenAlex as: Priem, J., Piwowar, H. and
Orr, R. (2022), "OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts",
arXiv:2205.01833.

**How to get it.** OpenAlex API, `https://api.openalex.org/works?filter=primary_location.source.id:<source id>`;
PMLR volume pages (https://proceedings.mlr.press/v235/, `v267`, `v81`). Retrieved 2 Nov 2026. Full texts were
not downloaded; open-access PDF links are in the records.

**Quirks.**
- OpenAlex stores abstracts as an inverted index. The abstracts here were rebuilt from it, so the word order is
  right but the punctuation is approximate.
- `type` mixes in conference abstracts (95) and reviews (17) besides papers.
- Some CSLAW years look wrong: the conference started in 2022, yet 7 records are dated 2019.
- The ICML set is every PMLR title starting with "Position:", so it includes position papers that have nothing
  to do with governance.
- Not included: NeurIPS governance workshops (on OpenReview, which needs the `openreview-py` client and an
  account), and venues on AI for legal reasoning (ICAIL, JURIX, *Artificial Intelligence and Law*).

---

## 2. Legal and governance scholarship (OpenAlex)

**What.** 20,004 works (articles, preprints, book chapters, reviews) on AI and law, regulation or governance,
2012–2026.

**Provider.** OpenAlex.

**Files.**
- `scholarship/scholarship_openalex.csv` (in the repo, 10.7 MB): metadata without abstracts, plus an
  `abstract_available` flag. UTF-8 with BOM; list fields are joined with "; ".
- `scholarship_openalex.jsonl` (shared folder, 43 MB): the same records with the `abstract` field.

Fields: `openalex_id`, `doi`, `title`, `publication_year`, `type`, `source_name`, `source_type`, `authors`,
`institution_countries`, `topics`, `primary_topic`, `cited_by_count`, `is_oa`, `oa_url`, `best_oa_pdf_url`,
`language`, `selection`, `cs_venue_flag`, `is_anchor`.

**How the set was selected.** The query matched 87,629 works:
- OpenAlex topics T13364 (Digitalization, Law, and Regulation), T10883 (Ethics and Social Impacts of AI),
  T13851 (Law, AI, and Intellectual Property), T13643 (Artificial Intelligence in Law) and T12185 (Regulation and
  Compliance Studies);
- years 2012–2026; types article, review, book chapter, preprint;
- title or abstract matching

  ```
  ("artificial intelligence" OR AI OR "machine learning" OR algorithm OR algorithmic OR algorithms)
  AND (regulation OR regulatory OR regulate OR law OR legal OR governance OR liability OR "AI Act")
  ```

The selection keeps the 15,000 most cited works (`selection = top_cited`), the next 5,000 from 2024–2026
(`recent_2024_2026`, works with 1–2 citations) and 4 well-known papers that the query missed (`anchor_added`).
Papers from FAccT, AIES, ICML and NeurIPS were dropped because section 1 covers them. `is_anchor` marks 12
reference papers (e.g. Jobin, Ienca and Vayena 2019; Veale and Zuiderveen Borgesius 2021; Bradford, *The
Brussels Effect*). Retrieved 1–2 Nov 2026, without an API key.

**Licence and citation.** CC0; cite OpenAlex as in section 1.

**Quirks.**
- 80% of works have an abstract. Coverage is weak before 2016 and for some publishers (Elsevier, many law
  reviews). Works without an abstract were matched on their title alone.
- Duplicates are not removed: 280 duplicate titles (mostly SSRN or preprint copies of the same article) and 7
  duplicate DOIs.
- SSRN is the largest source (1,755 works), then arXiv (594) and Zenodo (523).
- US law reviews are under-covered (no *Harvard Law Review* after 2021) and 98% of works are in English.
  Some `language` values are wrong.
- Some works are off-topic (health-care AI ethics, legal NLP methods, cloud compliance).
- 2024–2026 make up most of the matches. Within the recent slice, ranking by 1–2 citations is close to arbitrary.
- Citation counts are as of 2 Nov 2026.

---

## 3. International frameworks and EU legal texts

**What.** 28 documents: international soft law and treaties, standards and reports, summit declarations, the
AI Act in four versions, and three general EU laws that also regulate AI (GDPR, DSA, Product Liability Directive).

**Files.** `policy/manifest.csv` lists every document with `title`, `issuer`, `year`, `type`, `binding`,
`pages`, `in_repo`, `licence`, `source_url`, `retrieved` and `notes`. Files are PDF, except three web pages
saved as HTML.

**In the repo (17 documents),** because their licence allows it:

| Documents | Licence |
|---|---|
| AI Act 2024/1689 (original and consolidated 27 Jul 2026), 2021 proposal and annexes, Digital Omnibus on AI 2026/1744, GDPR, DSA, Product Liability Directive 2024/2853 | EU reuse policy (Commission Decision 2011/833/EU): free reuse, acknowledge the source |
| High-Level Expert Group on AI: Ethics Guidelines (2019), ALTAI (2020) | same |
| NIST AI RMF 1.0 (AI 100-1) and Generative AI Profile (AI 600-1) | US Government work, not under copyright in the US |
| International AI Safety Report 2025 and 2026; Bletchley Declaration (2023); Seoul Declaration (2024) | Open Government Licence v3.0, Crown copyright |
| OECD Recommendation on AI (2019, amended 2024) | may be reproduced free of charge if not altered |

**Not in the repo (9),** licence unclear or not allowing redistribution; get them from `source_url`:
Council of Europe Framework Convention (CETS 225) and its explanatory report; UN General Assembly resolutions
A/RES/78/265, A/RES/79/1 (Global Digital Compact) and A/RES/79/325; G7 Hiroshima Guiding Principles and
Code of Conduct (2023); OECD Framework for the Classification of AI Systems (2022); Paris AI Action Summit
statement (2025).

**To be added (2):** UNESCO Recommendation on the Ethics of AI (2021) and G20 AI Principles (2019). Both sites
refuse scripted downloads; the URLs are in the manifest.

**Citation.** Cite each document by its official reference (title, issuer, number, date), e.g. Regulation (EU)
2024/1689, OJ L, 12.7.2024. Retrieved 1–2 Nov 2026.

**Quirks.**
- The consolidated AI Act is a documentation tool with no legal effect; the Official Journal texts are authentic.
- The GDPR file is the 2016 original, not a consolidated version.
- The HTML pages include the website menus around the text.
- The G7 documents are the European Commission's copies; the Japanese foreign-ministry server refuses scripts.
- Binding status varies (`binding` column): treaties bind only the states that ratify them.

---

## 4. EU AI Act in 24 languages (CELLAR)

**What.** Four versions of the AI Act, each in all 24 official EU languages:

| Folder (shared folder, `eu_ai_act/`) | Document | CELEX |
|---|---|---|
| `ai_act_2024_1689/` | Regulation (EU) 2024/1689, original Official Journal text | `32024R1689` |
| `ai_act_consolidated_20260727/` | Consolidated text as of 27 Jul 2026 (no legal effect) | `02024R1689-20260727` |
| `digital_omnibus_ai_2026_1744/` | Regulation (EU) 2026/1744 (Digital Omnibus on AI), which amends it | `32026R1744` |
| `ai_act_proposal_com2021_206/` | Commission proposal COM(2021) 206, act and annexes in separate files | `52021PC0206` |

120 files in all, named `<document>_<language>.xhtml` with three-letter language codes (`bul`, `ces`, `dan`, `deu`,
`ell`, `eng`, `est`, `fin`, `fra`, `gle`, `hrv`, `hun`, `ita`, `lav`, `lit`, `mlt`, `nld`, `pol`, `por`, `ron`,
`slk`, `slv`, `spa`, `swe`). `eu_ai_act/manifest.csv` lists each file with its source URI. Downloaded 10 Nov 2026,
about 80 MB.

**Not checked.** The files were downloaded by script and checked only for language and article ids. Assessing
them (completeness, consistency across languages, which version to use) is up to you.

**Provider.** Publications Office of the EU, CELLAR repository.

**Coverage and granularity.** Full text, structured by recital, chapter, article, paragraph and annex.

**Format.** XHTML, UTF-8. The 2024 act, the consolidated text and the Omnibus carry machine-readable ids
(e.g. `art_1`, `art_1.tit_1`). The 2021 proposal is converted from Word and has no such ids, so its articles are
harder to parse. PDFs are also available from CELLAR (the English ones are in `policy/`).

**Licence and citation.** EU reuse policy (Decision 2011/833/EU), see https://eur-lex.europa.eu/content/legal-notice/legal-notice.html.
Cite as: Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 (Artificial
Intelligence Act), OJ L, 12.7.2024, ELI: http://data.europa.eu/eli/reg/2024/1689/oj.

**How to get it (again).** Content negotiation on the CELEX URI, no login:

```
curl -L -H "Accept: application/xhtml+xml" -H "Accept-Language: ita" \
  http://publications.europa.eu/resource/celex/32024R1689
```

Change `Accept-Language` (three-letter codes: `eng`, `fra`, `deu`, `ita`, ...) and the CELEX number. A SPARQL
endpoint is at https://publications.europa.eu/webapi/rdf/sparql.

**Quirks.**
- The EUR-Lex website blocks scripts (it returns an empty challenge page); use CELLAR.
- Some documents return HTTP 300 with a list of parts (e.g. the proposal: main text and annexes).
- Some PDFs come only with `Accept: application/pdf;type=pdfa2a` (or `pdfa1a` for older acts).

---

## 5. National AI laws

**What.** Official texts of AI laws outside the EU, in the original language, plus government English
translations where they exist. In the shared folder under `national_laws/`, one subfolder per jurisdiction.
`national_laws/manifest.csv` gives each file's title (original and English), issuer, date, status, language,
whether it is official, source URL and notes. Downloaded 10 Nov 2026.

**Not checked.** The files were downloaded by script and checked only for the right title. Status notes come from
the official sites, where they say anything; otherwise they are unconfirmed. Assessing the texts (which version is
in force, later amendments, how far a translation can be trusted) is up to you.

| Jurisdiction | Files | Notes |
|---|---|---|
| Korea | AI Basic Act (인공지능기본법), current version (Act 21311) and as enacted (Act 20676), Korean, PDF, from law.go.kr | In force 22 Jan 2026, amended twice since. The KLRI English translation is not included: KLRI forbids redistribution. Read it at https://elaw.klri.re.kr |
| Japan | AI Promotion Act (Act No. 53 of 2025), Japanese (XML and HTML, e-Gov) and English (PDF, Ministry of Justice) | Fully in force since 1 Sept 2025. Only the Japanese text has legal effect. Public Data License v1.0 |
| China | Interim Measures for Generative AI Services (2023) and Measures for Labelling AI-Generated Content (2025), Chinese, HTML, from cac.gov.cn | Pages saved as served, without images. No official English; unofficial translations are at China Law Translate |
| Italy | Law 132/2025, Gazzetta Ufficiale n. 223 of 25 Sept 2025 (the law is on pp. 1–28), and the correction notice in n. 242 | In force 10 Oct 2025 and amended since; the files are the text as first published. Consolidated text: https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:legge:2025-09-23;132 |
| Texas | HB 149, Texas Responsible AI Governance Act (TRAIGA), enrolled, PDF | Effective 1 Jan 2026 |
| Brazil | PL 2338/2023 as approved by the Senate (a scanned copy with no text layer, and the searchable final wording) | A bill, not a law: approved by the Senate in Dec 2024, pending in the Chamber of Deputies |
| Colorado | **Not downloaded:** the legislature's site blocks scripts | SB 24-205 (2024); reportedly repealed and re-enacted by SB 26-189 in May 2026 (unconfirmed). https://leg.colorado.gov |
| Canada | — | AIDA (Bill C-27) died in Jan 2025 |

**Licence.** Statutes and official acts are generally outside copyright (e.g. Korea, Italy, China, Brazil),
and Japan's texts are under the Public Data License v1.0. Translations follow their publisher's terms.

---

## 6. OECD Digital STRI

**What.** The OECD Digital Services Trade Restrictiveness Index: an overall score and five policy areas
(infrastructure and connectivity, electronic transactions, payment systems, intellectual property, other
barriers). It measures barriers to digital trade, not AI law.

**Provider.** OECD.

**Coverage and granularity.** Country by year; 129 countries, 2014–2025.

**File.** `external/oecd_stri/oecd_digital_stri_2014_2025.csv` (400 KB, 9,288 rows), downloaded 10 Nov 2026, unchanged.

**Format.** CSV with a header: `FREQ` (always `A`, annual), `REF_AREA` (ISO alpha-3 country), `MEASURE`,
`ACTIVITY` (always `_Z`), `STRI_TYPE` (always `DIGITAL`), `OBS_VALUE` (0 = open, 1 = closed), `TIME_PERIOD`.
`MEASURE` codes, from the SDMX codelist:

| Code | Meaning |
|---|---|
| `STRI` | Overall index |
| `CLAS1_6` | Infrastructure and connectivity |
| `CLAS1_7` | Electronic transactions |
| `CLAS1_8` | Payment system |
| `CLAS1_9` | Intellectual property rights |
| `CLAS1_10` | Other barriers affecting trade in digitally enabled services |

Also on OECD Data Explorer as dataflow `OECD.TAD.TPD/DSD_STRI@DF_STRI_DIGITAL` (SDMX).

**Licence and citation.** OECD open-by-default policy: content published since 1 July 2024 is under Creative
Commons licences; older content falls under the OECD terms and conditions, which allow reuse on terms similar to
CC BY 4.0 (https://www.oecd.org/en/about/oecd-open-by-default-policy.html). Cite as: OECD (2026), Digital Services
Trade Restrictiveness Index, downloaded 10 Nov 2026.

**How to get it.** https://webfs-tad.oecd.org/files/TPD/oecd_digital_stri_2014_2025.csv (no login).

**Quirks.** Values are stored with a leading dot (`.1097…`), which most CSV readers parse fine.

---

## 7. Other indices and datasets, not checked in detail

Listed for completeness. Nothing from them is in the repo.

| Source | What | Access | Licence |
|---|---|---|---|
| ETO AGORA | AI laws and policies, mostly US, coded segment by segment (77-code taxonomy) | https://agora.eto.tech ; Zenodo https://zenodo.org/records/13883066 | CC BY-NC 4.0 (Zenodo record) |
| Global Index on Responsible AI (GIRAI) | Country scores on responsible AI | https://www.global-index.ai | not stated |
| Stanford AI Index 2026 | Annual report, includes a chapter on AI policy | https://hai.stanford.edu/ai-index | not checked |
| OECD.AI Policy Navigator | National AI policies and initiatives | https://oecd.ai | no bulk export found; not checked |
