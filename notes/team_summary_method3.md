# Method 3 — résumé pour l’équipe (à décider ensemble)

**Date :** 25 nov. 2026  
**But :** choisir la combinaison qui donne les **dimensions finales** (Tier 1), puis enchaîner Tier 2.

---

## Ce qu’on a testé

Pour chaque case : **k-means (k=12)** → LLM lit les clusters (règles) → **consensus sur les règles** (≥2 seeds / 3) → relecture → refine (r1).

| Corpus | mpnet | BGE | E5 |
|---|---|---|---|
| Lois | ✅ r0 → rc → r1 | ✅ | ✅ (r1 un peu flaky) |
| Abstracts | ✅ | ✅ | ✅ |
| All + centrage genre (`+gc`) | ✅ | ✅ | ✅ |

Fait : **`all_bal`** = toutes les lois + **autant** d’abstracts (50/50), mpnet+gc et bge+gc.

---

## Résultats (stabilité des dimensions = ARI entre seeds)

| Corpus | mpnet | BGE | E5 |
|---|---|---|---|
| **Lois (r1)** | **0.46** | 0.18 | ~0.06 (instable) |
| Abstracts (r1) | 0.20 | 0.14 | 0.16 |
| All (+gc, r1) | 0.20 | 0.27 | 0.23 |
| **All balancé 50/50 (rc)** | 0.28 | **0.36** | — |

`all_bal` améliore un peu la stabilité vs `all` brut, **sans rattraper les lois**.  
Clustering `all_bal` : ARI ≈ 0.58 (un peu sous `all` non balancé ≈ 0.69).

Couverture vs notre grille (niveau 11) : lois ~55–64 %, abstracts ~42–45 %, all+gc ~61–64 %.

**Liste type lois + mpnet (r1) :**  
Prohibited practices · Risk assessment · Robustness/monitoring · Privacy · Transparency · Content provenance · Human oversight · AI literacy · Registration/conformity · GPAI models · Liability · Supervisory authority · Societal/environmental well-being.

---

## Point méthodo important (fuite / grille)

La grille (arbre 11/18/23) est construite à partir des **mêmes lois**.  
→ Un bon score « couverture grille » sur le corpus **lois** n’est **pas** une preuve indépendante.  
→ Le vrai test anti-fuite, c’est plutôt **abstracts → grille** (~45 % : le cœur éthique/transparence/biais, mais peu d’objets « registration / supervisory / prohibitions »).

On s’appuie surtout sur : **stabilité (ARI)**, caractère scorable des dims, et le fait que le Tier 2 note des **lois**.

---

## Proposition pour décider

| Option | Pour | Contre |
|---|---|---|
| **A. Lois + mpnet + r1** (reco actuelle) | Stabilité max, dims scorables, adapté Tier 2 | Grille non indépendante ; on « reste dans le légal » |
| **B. All (+gc ou all_bal) + meilleur modèle** | Narratif « tous les textes » ; all_bal BGE rc ARI 0.36 | Toujours sous lois (0.46) ; dims plus vagues (ethics, cooperation) |
| **C. Abstracts seuls** | Hold-out propre vs grille | Manque trop d’objets régulatoires pour scorer une loi |

**Reco Sara/Auto :** **Option A**, avec `all` / `all_bal` en **expérience de robustesse** dans le rapport (pas comme liste finale).

---

## Gold ARI sur l’AI Act (métrique Yahya)

Clustering des paragraphes AI Act vs labels de l’arbre (165 labellisés / 519). Détail : `notes/gold_ari_eu_ai_act.md`.

| Setup | ARI_11 |
|---|---:|
| Yahya — Qwen3-Emb + UMAP+k-means | ≈ 0.391 |
| **Nous — e5 + UMAP + k=18** | **0.403** |
| Notre défaut M3 — mpnet k-means k=12 (sans UMAP) | 0.234 |

Cette ARI juge le **clustering**, pas le consensus LLM / r1. Compatible avec garder lois+mpnet pour la liste de dimensions, tout en reportant un gold ARI compétitif.

---

## À décider ensemble

1. On fige **lois + mpnet** comme dimensions finales ?  
2. On considère `all_bal` comme expérience de robustesse (pas liste finale) ?  
3. Ensuite : qui porte le **Tier 2** (notation force / étendue / application) ?

Détails chiffrés : `notes/m3_comparison.md`, `data/processed/m3/comparison_*.csv`.  
Dimensions : `data/processed/m3/laws/reviewed.json` et `.../laws/rounds/mpnet_kmeans_k12/r1/`.
