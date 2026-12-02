# Method 3 — human review of consensus round (rc)

Reviewer: Auto (acting as the human review step). Date: 2026-11-24.
Base: consensus rules found in ≥2 of 3 clustering seeds, then one LLM merge per merge-seed.
Primary list reviewed: **laws / mpnet / kmeans / rc** (seed1 as starting point; cross-checked with seed0 and seed2 and with `consensus_rules.json`).
Also reviewed: abstracts / mpnet, all / mpnet+gc.

Each decision answers Q1–Q6. Q7–Q8 are at the end. Source of each change: **texts** (examples / rules) or **grid** (the 11/18/23 tree) or **rules** (RULES in `approaches.py`: no enforcement axis, no vague labels).

---

## Laws — decisions (starting from rc/seed1)

| Id | Dimension (rc) | Decision | Why (questions) | Source |
|---|---|---|---|---|
| L1 | Data and Privacy | **KEEP**, rename **Privacy and personal data** | Q1 yes; Q3 examples cite GDPR/AI Act biometric & personal data; Q5 one object; Q6 yes (KR/JP/BR also). Drop “transparency of data practices” from the label (belongs in Transparency). | texts |
| L2 | Societal and Environmental Impact | **SPLIT** | Q5: packs “vulnerable groups” with environment. Keep **Societal and environmental well-being**; move vulnerable groups to Non-discrimination. | texts + grid (OECD 1.1 kept on purpose) |
| L3 | Transparency and Accountability | **SPLIT / RENAME** | Q3: examples are mostly GPAI open-weight & training-data transparency, not “accountability”. Split into **Transparency and explainability**, **Content provenance and labelling**, **General-purpose models**, **Human oversight and accountability**, **AI literacy and training**. | texts |
| L4 | Risk Management and Compliance | **SPLIT** | Q5: risk ≠ registration. Keep **Risk assessment and management** (+ continuous monitoring as sub); move registration to its own dim. | texts + grid |
| L5 | Enforcement and Cooperation | **RENAME** → **Supervisory authority and powers** | Q2: “Enforcement” is a Tier-2 axis. Keep the *object* (who supervises, investigation powers, cooperation). Drop fines/penalties as a dimension. | rules + grid |
| L6 | Legal and Ethical Considerations | **DELETE** | Q1 no — container / values (“Ethical AI”, “Lawful AI”). Redistribute: Robust AI → risk/safety; Binding Commitments → supervisory; Fines → delete (axis). | rules + texts |
| L7 | Manufacturing and Liability | **KEEP**, rename **Liability for harm** | Q1 yes; Q3 product-liability / presumption excerpts fit; Q6 usable beyond EU. Subs: manufacturer liability, presumption of defectiveness, exemptions. | texts |
| L8 | Content and Provenance | **KEEP** as **Content provenance and labelling** | Q1 yes; Q3 origin/integrity of AI content; matches grid “Labelling AI content”. | texts + grid |
| L9 | Prohibited Practices | **KEEP** as **Prohibited practices** | Q1 yes; Q3 Art. 5-style bans; notable. | texts |
| L10 | International Cooperation | **DELETE** | Q1 weak for scoring a single law’s severity; soft/promotional. Not in the scoring grid. | rules + grid |

### Added from consensus rules (present in ≥2 seeds, under-merged by the LLM)

| Dimension | Why | Source |
|---|---|---|
| **Registration and conformity** | Rule “Registration and Compliance of AI Systems” (2 seeds). Was swallowed by Risk. | texts |
| **Non-discrimination and vulnerable groups** | Rule “Protection of Vulnerable Groups” (3 seeds). Was under Societal. | texts |
| **AI literacy and training** | Rule “Training and literacy pathways” (2 seeds). Was under Transparency. | texts |
| **General-purpose models** | Rule “Open-weight models and access” (2 seeds). Examples are GPAI/open-weight. | texts |
| **Human oversight and accountability** | Rule “AI system's accountability and responsibility” (3 seeds). | texts |

### Final laws list for `reviewed.json` (13 dimensions)

1. Prohibited practices  
2. Risk assessment and management  
3. Robustness and monitoring  
4. Privacy and personal data  
5. Non-discrimination and vulnerable groups  
6. Transparency and explainability  
7. Content provenance and labelling  
8. Human oversight and accountability  
9. AI literacy and training  
10. Registration and conformity  
11. General-purpose models  
12. Liability for harm  
13. Supervisory authority and powers  
14. Societal and environmental well-being  

→ trim to **14** is one over the soft 10–15 cap; 14 is OK (≤15). Keep all 14.

---

## Abstracts — decisions (rc, all three merge seeds)

Abstracts consensus rules are research-shaped. Many merges are vague (“Regulation of AI”, “Ethical Guidelines”).

| Dimension pattern | Decision | Why | Source |
|---|---|---|---|
| Bias / Fairness / Bias auditing (several near-duplicates) | **FUSION** → **Non-discrimination and bias mitigation** | Q4 doublons across seeds | texts |
| Data Privacy and Security / Protection | **KEEP** → **Privacy and personal data** | Q1 yes | texts |
| Transparency and Explainability | **KEEP** | Q1 yes | texts |
| Human Oversight | **KEEP** | Q1 yes | texts |
| Accountability for AI Systems | **KEEP** or merge with Human oversight | Prefer **Human oversight and accountability** (one object family) | texts |
| Risk Assessment in AI Governance | **KEEP** → **Risk assessment and management** | Q1 yes | texts |
| Copyright / Source Disclosure for AI-generated content | **KEEP** → **Copyright, IP and content disclosure** | Q1 yes; Q8 discovery relative to laws-only run | texts |
| Inclusive / Participatory Governance | **KEEP** lightly → **Inclusive governance** | Object is stakeholder participation; usable but soft for Tier-2 | texts |
| Ethical Governance / Ethical Guidelines / Ethical Considerations | **DELETE** | Q1 no | rules |
| Regulation of AI / Regulatory frameworks | **DELETE** | Q1 no — container | rules |
| Academic Integrity and Plagiarism | **DELETE** | Q6 niche, not a general AI-law dimension | texts |
| Legal Rules Extraction | **DELETE** | Meta (NLP task), not a regulated object | texts |
| Regulation of AI in Legal Decision-Making | **RENAME** → sub of sectoral, or **DELETE** as sector | Q1 sector (“AI in justice”); drop as top-level | rules |

### Final abstracts list (10)

1. Non-discrimination and bias mitigation  
2. Privacy and personal data  
3. Transparency and explainability  
4. Human oversight and accountability  
5. Risk assessment and management  
6. Copyright, IP and content disclosure  
7. Inclusive governance  
8. Robustness and safety of AI systems  
9. Liability and accountability for harm  
10. Disclosure of AI use  

(8–10 filled from rules that appeared under “Ethical”/“Accountability”/“Source Disclosure” once cleaned.)

---

## All (mpnet+gc) — decisions

Same questions. Prefer law-like objects; drop research noise.

| Pattern | Decision | Why | Source |
|---|---|---|---|
| Prohibited uses | **KEEP** | Q1 yes | texts |
| Risk management / Technical safeguards | **KEEP** (two dims or one with subs) | Q1 yes | texts |
| Privacy / anonymization | **KEEP** | Q1 yes | texts |
| Bias mitigation | **KEEP** | Q1 yes | texts |
| Explainability and Transparency | **KEEP** | Q1 yes | texts |
| Human-in-the-loop | **KEEP** → Human oversight | Q1 yes | texts |
| Supervisory powers / DSC / interoperability | **KEEP** as Supervisory authority; **DELETE** Fines | Q2 | rules |
| Copyright for AI-generated works | **KEEP** | Q1 yes | texts |
| Regulation in high-stakes / judicial / creative | **DELETE** as top-level sector bags; keep idea as optional sectoral note only if needed | Q1 sector | rules |
| Ethical AI Governance / Legal and Ethical Standards | **DELETE** | Q1 no | rules |
| Legal Personality of AI | **DELETE** | Academic; not a scoring object for current laws | texts |
| Algorithmic content moderation | **DELETE** or fold under transparency/DSA — too platform-specific for a general dim | Q6 | texts |
| Sustainable Development | **KEEP** as **Societal and environmental well-being** | Sara + OECD; Q1 soft but intentional | grid + texts |
| Participatory Governance | **KEEP** as Inclusive governance | Q1 soft | texts |
| Accuracy and Reliability of Legal AI | **DELETE** | Sector + quality metric, not a regulated object | texts |

### Final all+gc list (12)

1. Prohibited practices  
2. Risk assessment and management  
3. Technical safeguards and monitoring  
4. Privacy and personal data  
5. Non-discrimination and bias mitigation  
6. Transparency and explainability  
7. Human oversight and accountability  
8. Copyright and AI-generated content  
9. Supervisory authority and powers  
10. Inclusive governance  
11. Societal and environmental well-being  
12. Liability for harm  

---

## Q7 — Grid items missing from the method (laws)

| Grid item (level 11 / 23) | Verdict |
|---|---|
| Innovation & sandboxes | **True miss** — never in consensus rules. Do **not** invent for r1; report as gap. |
| Documentation & records | **True miss** (registration exists; documentation alone does not). |
| Risk classification (tiers) | **Partial** — risk management present; explicit “tiers/high-risk list” weak as its own dim. |
| Data governance & quality | **Partial** — under privacy; no standalone training-data quality dim. |
| Rights & redress (complaints) | **Partial** — liability covers harm; complaint/redress rights weak. |
| Sectoral use (employment, justice…) | **True miss as cross-cutting dim** — by design we reject sector bags. |
| Copyright & IP (laws corpus) | **Weak miss** — open-weight/GPAI found; copyright proper stronger in abstracts/all. |

## Q8 — Method discoveries not (or weakly) in the tree

| Discovery | Keep? |
|---|---|
| Open-weight / GPAI model access | Yes → under General-purpose models (grid already has GPAI). |
| Content provenance verification | Yes → Labelling / provenance (grid has labelling). |
| Purpose limitation / consent (GDPR-style) | Yes → Privacy subs. |
| Manufacturer liability + presumption of defectiveness | Yes → Liability (grid has liability; product-law flavour is a finding). |
| Inclusive / participatory governance | Yes on abstracts/all; optional on laws (weak in law rules). |

---

## Files produced

- `data/processed/m3/laws/reviewed.json`
- `data/processed/m3/abstracts/reviewed.json`
- `data/processed/m3/all/reviewed.json`
- Then `refine --revised …` → round **r1**

## BGE / E5 reviews (2026-11-25)

Same Q1–Q8 rules as for mpnet. Starting point: the cleaned mpnet `reviewed.json` per corpus
(already answering the questions), cross-checked against each model’s consensus rules.

- **laws BGE / E5:** keep the 14 laws dimensions (prohibitions, risk, robustness, privacy,
  non-discrimination, transparency, content provenance, human oversight, literacy,
  registration, GPAI, liability, supervisory authority, societal/environmental).
  E5 consensus also supports content provenance, bias, liability, conformity — already covered.
  Drop from raw consensus: Ethical Principles (Q1), Fines (Q2), International cooperation /
  Support for R&D / Standardization as soft promotion (Q1/Q6), Access to data for research (DSA niche → sub of supervisory if needed).
- **abstracts BGE (only 5 consensus rules):** thin; map onto the 10 abstracts dimensions
  (bias, privacy, transparency, oversight, risk, copyright/disclosure, disclosure of AI use,
  inclusive governance, robustness, liability). Drop Academic integrity as top-level (Q6 niche).
- **abstracts E5:** same 10; drop Legal personality, vague Ethical/Regulatory Compliance containers.
- **all BGE+gc / E5+gc:** keep the 12 all dimensions. Drop Ethics container, Consumer Protection
  as marketplace-only unless under rights; keep prohibited practices / high-risk from E5 rules;
  copyright/authorship under Copyright and AI-generated content.

E5 consensus was recomputed with mpnet rule-similarity (otherwise collapsed to 1 rule).
