# Data sources

What is in this folder, where it comes from, and what to watch out for. Everything is public. Sections 1–3
are a tentative starting corpus (built on 2 Nov 2026), not a final one. Large files are not in git; they are
in the [shared data folder](https://alumnisssup-my.sharepoint.com/:f:/g/personal/angelo_cuzzola_santannapisa_it/IgBpfL8lYZ-RT6VFLdf0KPOgAcL2D5o_AY_H2KH57oY2VdM?e=01LxXT).

| Source | In this repo | Licence |
|---|---|---|
| [1. Conference papers on AI ethics, fairness and governance](#1-conference-papers) | `conferences/` | OpenAlex metadata CC0; abstracts belong to their authors |
| [2. Legal and governance scholarship (OpenAlex)](#2-legal-and-governance-scholarship-openalex) | `scholarship/` (CSV); abstracts in the shared folder | CC0 (OpenAlex) |
| [3. International frameworks and EU legal texts](#3-international-frameworks-and-eu-legal-texts) | `policy/` (17 of 28 documents) | see `policy/manifest.csv` |
| [4. EU AI Act in 24 languages (CELLAR)](#4-eu-ai-act-in-24-languages-cellar) | no, download yourself | EU reuse policy |
| [5. National AI laws](#5-national-ai-laws) | no | see each |
| [6. OECD Digital STRI](#6-oecd-digital-stri) | no, download yourself | OECD terms (not checked) |
| [7. Other indices and datasets, not checked in detail](#7-other-indices-and-datasets-not-checked-in-detail) | no | see each |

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

**What.** Regulation (EU) 2024/1689 in all 24 official EU languages, with machine-readable article ids and
headings (e.g. `art_1`, `art_1.tit_1`). The same route gives the 2021 proposal (CELEX `52021PC0206`), the Digital
Omnibus on AI (`32026R1744`) and the consolidated text (`02024R1689-20260727`).

**Provider.** Publications Office of the EU, CELLAR repository.

**Coverage and granularity.** Full text, structured by recital, chapter, article, paragraph and annex.

**Format.** Formex (XML) or XHTML for the 2024 act; the 2021 proposal has only Word-derived XHTML, PDF or DOCX,
so its articles are harder to parse.

**Licence and citation.** EU reuse policy (Decision 2011/833/EU), see https://eur-lex.europa.eu/content/legal-notice/legal-notice.html.
Cite as: Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 (Artificial
Intelligence Act), OJ L, 12.7.2024, ELI: http://data.europa.eu/eli/reg/2024/1689/oj.

**How to get it.** Content negotiation on the CELEX URI, no login:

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

Not downloaded. Official English is missing for China, Brazil and Italy, and is not authoritative for Korea and
Japan. Status as of early November 2026, from the sources below or secondary sources; check before relying on it.

| Law | Where | Notes |
|---|---|---|
| Korea, AI Basic Act | https://www.law.go.kr ; English translation by KLRI | In force 22 Jan 2026; the English text has "no legal authority" |
| Japan, AI Promotion Act (2025) | https://www.japaneselawtranslation.go.jp/en/laws/view/5066 | Provisional government translation; no penalties |
| China, generative AI measures (2023), AI content labelling measures (2025) | https://www.cac.gov.cn | Chinese only; unofficial English at China Law Translate |
| Italy, Law 132/2025 | https://www.normattiva.it | Italian only; in force 10 Oct 2025 |
| Texas, TRAIGA (HB 149) | https://capitol.texas.gov | In force 1 Jan 2026 |
| Colorado, SB 24-205 | https://leg.colorado.gov | Repealed and replaced by SB 26-189 (May 2026, effective Jan 2027, narrower) |
| Brazil, PL 2338/2023 | Senado and Câmara bill trackers | Passed the Senate in Dec 2024; not adopted |
| Canada, AIDA (Bill C-27) | — | Died in Jan 2025 |

---

## 6. OECD Digital STRI

**What.** The OECD Digital Services Trade Restrictiveness Index: an overall score and five policy areas
(infrastructure and connectivity, electronic transactions, payment systems, intellectual property, other
barriers). It measures barriers to digital trade, not AI law.

**Provider.** OECD.

**Coverage and granularity.** Country by year; 129 countries, 2014–2025.

**Format.** CSV (about 400 KB), columns `FREQ`, `REF_AREA`, `MEASURE`, `ACTIVITY`, `STRI_TYPE`, `OBS_VALUE`,
`TIME_PERIOD`. Also on OECD Data Explorer as dataflow `DSD_STRI@DF_STRI_DIGITAL` (SDMX).

**Licence and citation.** OECD terms and conditions (https://www.oecd.org/en/about/terms-conditions.html); not
checked for redistribution, so the file is not in the repo. Cite as: OECD, Digital Services Trade
Restrictiveness Index, with the download date.

**How to get it.** https://webfs-tad.oecd.org/files/TPD/oecd_digital_stri_2014_2025.csv (no login).

---

## 7. Other indices and datasets, not checked in detail

Listed for completeness. Nothing from them is in the repo.

| Source | What | Access | Licence |
|---|---|---|---|
| ETO AGORA | AI laws and policies, mostly US, coded segment by segment (77-code taxonomy) | https://agora.eto.tech ; Zenodo https://zenodo.org/records/13883066 | CC BY-NC 4.0 (Zenodo record) |
| Global Index on Responsible AI (GIRAI) | Country scores on responsible AI | https://www.global-index.ai | not stated |
| Stanford AI Index 2026 | Annual report, includes a chapter on AI policy | https://hai.stanford.edu/ai-index | not checked |
| OECD.AI Policy Navigator | National AI policies and initiatives | https://oecd.ai | no bulk export found; not checked |
