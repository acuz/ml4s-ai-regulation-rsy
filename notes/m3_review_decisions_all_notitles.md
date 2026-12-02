# Method 3 — review of consensus round (rc), corpus all, no titles

Corpus: all (laws + abstracts), titles removed · mpnet+gc · k-means · k = 12 · seeds 0 1 2.
Reviewers: Rania, Yahya. Date: 2026-11-30. Draft prepared with an AI assistant (Claude), then checked and corrected by the reviewers.
Input: `data/processed/m3/all_notitles/review_rc_all_notitles.md`.

Rules: Q1–Q6 only. Allowed actions: keep (+ rename), merge, split, delete, add only from a consensus rule.
**The grid was not used.** Nothing was added that is not in rc.

## Decisions (one line per rc dimension; seeds where it appears in brackets)

| rc dimension (seeds) | Decision | Why | Source |
|---|---|---|---|
| Transparency and Explainability (0, 1, 2) | **KEEP** → Transparency and explainability | Q1 yes; Q4 same dimension in all seeds. Q3: rule "Accuracy of AI in Legal Text Analysis" does not fit the label → removed (see Accuracy). | texts |
| Bias Mitigation / Fairness and Bias Mitigation (0, 1, 2) | **MERGE + KEEP** → Non-discrimination and bias mitigation | Q4 duplicates across seeds; Q1 yes; Q3 the three rules (bias, fairness, social bias) support it. | texts |
| Human-in-the-Loop (0, 2; in seed 1 inside "Ethical Use of AI") | **KEEP** → Human oversight | Q1 yes. Q6: sub "Patient Safety" is healthcare-specific → dropped. | texts |
| Data Privacy and Security / Privacy Protection (0, 1, 2) | **SPLIT** → Privacy and personal data + Data security | Q5: privacy rights and data security are two objects (seed 1 already has the subs "Data Security" / "Privacy Protection"). Q3: rule "Copyright protection for AI-generated content" (seed 0) does not fit → moved to Copyright. | texts |
| Accuracy and Reliability (0) | **DELETE** | Q1/Q6: quality of AI for legal text analysis — a sector and a performance metric, not a regulated object. Support 11. | rules |
| Enforcement and Penalties / Enforcement and Governance (0, 1, 2) | **RENAME + SPLIT** → Supervisory authority and powers + Complaint mechanisms | Q2: penalties are an axis, not a dimension → dropped. Keep the object (who supervises, with which powers). Q5: rule "Complaint Mechanisms" (seed 2) is a different object (individuals' complaints) → own dimension. Rule "Global AI Governance" → see below. | rules + texts |
| Risk-Based Classification / Risk Management (0, 1, 2) | **KEEP** → Risk-based classification | Q1 yes. Q3: rule "Toxicity in AI Responses" does not fit → own dimension (see Toxicity). | texts |
| Legal and Ethical Challenges (0, 1) | **DELETE** | Q1 no: values and dilemmas, a container. | rules |
| Ethical Use of AI / Ethical Use (1, 2) | **DELETE** | Q1 no (ethics = value); Q6: healthcare-specific. Its rule "Human-in-the-Loop Approach" is kept under Human oversight. | rules |
| Global AI Governance (0) | **DELETE** | Q1/Q6: describes the global governance landscape, not a rule one law imposes. Support 12. | rules |
| Legal Personality of AI (1, 2) | **DELETE** | Q1: academic debate; no law in the corpus regulates it. | texts |
| Copyright Protection (1, 2) | **KEEP** → Copyright and AI-generated content | Q1 yes; Q6 comparable across countries. | texts |
| Toxicity Mitigation (2) | **KEEP** → Harmful content mitigation | Consensus rule "Toxicity in AI Responses". Q1: limits on harmful AI outputs are regulated (content rules). Low support (5): to watch in r1. | texts |

## Final list for `reviewed_all_notitles.json` (10 dimensions)

1. Transparency and explainability
2. Non-discrimination and bias mitigation
3. Human oversight
4. Privacy and personal data
5. Data security
6. Risk-based classification
7. Supervisory authority and powers
8. Complaint mechanisms
9. Copyright and AI-generated content
10. Harmful content mitigation

## Notes

- Without the two splits (privacy / security, supervision / complaints) and Harmful content, the list would have 7 dimensions. The code requires 10–15 at r1 (`problems()` in `approaches.py`), otherwise the LLM must add dimensions itself.
- r1 only receives the label and definition of each reviewed dimension (`run_llm` in `method3.py`); the sub-dimensions above are documentation, the LLM writes its own.
- rc on `all` is dominated by abstracts (≈ 82 % of units): several law topics seen on `laws` (prohibited practices, liability, registration, GPAI, literacy) are not in rc here, so they are not added.
