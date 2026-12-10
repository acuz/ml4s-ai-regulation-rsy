# Human review — no-headings run (laws, mpnet k-means k=12)

**Input:** the 33 `rc` dimensions (3 seeds) and their consensus rules (rules found in ≥ 2 seeds).
**Rules:** checklist Q1–Q6 below, applied to each `rc` dimension. Labels are taken from the `rc` labels or their consensus rules. **The validation grid is not used in any decision**; it is only used afterwards, to validate r1.
**Allowed actions:** KEEP (+ rename), MERGE, SPLIT, DELETE, ADD (only from a consensus rule merged into another dimension).

| # | Question |
|---|---|
| Q1 | Is it a regulated object that can be scored? (no values, frameworks or catch-alls) |
| Q2 | Is it enforcement, penalties or compliance? → not a dimension (it is an axis) |
| Q3 | Do the consensus rules and examples support the label? |
| Q4 | Does it duplicate another dimension or seed? → MERGE |
| Q5 | Is it one object, or a bundle? → SPLIT |
| Q6 | Is it comparable across countries rather than a niche? |

## Decisions

| `rc` dimension (seeds) | Action | Why | Output |
|---|---|---|---|
| Risk Management (and Tiers / Proactive Measures) (0,1,2) | MERGE | Q4; Q5 moves out "future capabilities" and "AI literacy" | Risk management and risk tiers |
| Safety and Security / Safety and Defectiveness (0,1,2) | SPLIT | Q5: safety + defectiveness + standards + risk | safety → Safety and incident reporting; defectiveness → Liability; standards → Standardization |
| Incident Management (and Reporting) (1,2) | MERGE | Q4: overlaps safety (already merged in seed 0); "action plans" removed (Q2) | Safety and incident reporting |
| Data Protection (and Privacy) (1,2) | KEEP | Q3: rules on data processing and right of access | Data protection and privacy |
| Transparency and Accountability (0,1,2) | SPLIT, part DELETE | Q5; Q3: no rule supports "accountability" | Transparency and explainability |
| Content Authentication / Content Integrity / Registration and Documentation (part) (0,1,2) | MERGE | Q4; Q3: disclosure and authentication rules | Content authentication and disclosure |
| Education and Awareness (0) + AI literacy rule (in Risk, seeds 1–2) | KEEP + RENAME | Q3: only the AI literacy rule holds | AI literacy |
| High-Risk (AI) Systems / Registration and Documentation (0,1,2) | KEEP | Q3: registration and compliance-function rules | Registration of high-risk AI systems |
| Joint and Several Liability (1) + defectiveness rules (in Safety 0, Legal Compliance 2) | ADD from consensus rules | Q3: defectiveness, presumption, joint liability | Liability and defectiveness |
| Regulatory Compliance and Enforcement (0,1) | KEEP + RENAME | Q2: keep the authority, drop enforcement | Supervisory authority powers and cooperation |
| Standardization (and Certification) (0,2) | KEEP | Q1, Q6: regulated object, comparable | Standardization and evaluation |
| Prohibition of Harmful AI Systems (1) + consensus rule | KEEP | Q3: supported by one consensus rule (narrow) | Prohibition of harmful AI uses |
| Supervisory Fees and Action Plans (1) | DELETE | Q2 | — |
| Provider Obligations (2) | DELETE | Q1 catch-all; Q4 rules already covered | — |
| Ethical and Legal Compliance / Legal Compliance (0,1,2) | DELETE | Q1: value or catch-all | — |
| International Cooperation (0,1,2) | DELETE | Q1: not a regulated object that can be scored | — |

**Output: 11 dimensions** → `reviewed_noheadings.json`.

## Open points (to decide by both reviewers)
1. Keep "Standardization and evaluation"? (Q1)
2. Keep "Prohibition of harmful AI uses", supported by a single rule? (Q3, Q6)
3. Safety and incidents: merged (as in seed 0) or separate? (Q4)
