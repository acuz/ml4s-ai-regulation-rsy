# Tier 1 — note de travail (18 novembre 2026)

But de cette note : avoir en un seul texte ce qui a été décidé, ce qui a été fait, et ce que chaque méthode a produit. Les slides de vendredi s'en déduiront. Les chiffres viennent du corpus `core` (1 486 paragraphes) et des runs dans `data/processed/t1/runs/core/`.

## 1. Ce qu'on cherche

Le projet mesure la sévérité de la régulation de l'IA, pays par pays. À la fin, il faut un tableau juridiction × dimensions, avec un score dans chaque case. Le Tier 1 ne construit que les colonnes de ce tableau : 10 à 15 dimensions, éventuellement avec des sous-dimensions.

Une dimension n'est utile que si elle remplit trois conditions.

1. Plusieurs juridictions en parlent, sinon il n'y a rien à comparer.
2. On peut y noter une disposition sur trois axes : force (obligation, recommandation, interdiction), portée (qui est visé, quels systèmes), et application (sanctions, autorités, contrôle).
3. Elle ne recouvre pas les autres, sinon la même règle est comptée deux fois.

« Enforcement » n'est pas une dimension. C'est l'un des trois axes de notation du Tier 2.

## 2. Les données

**Règle d'inclusion.** Un texte entre dans le corpus s'il porte sur l'IA, s'il est normatif (il dit ce qui doit ou devrait être fait), s'il est émis par une autorité publique ou intergouvernementale, s'il n'en existe qu'une version, et si le texte intégral est public.

**Équilibre.** Sans plafond, l'AI Act représente à lui seul la moitié des mots et impose ses sujets à toutes les méthodes. Chaque bloc de juridiction est donc plafonné à 25 000 mots, tirés au hasard avec la graine 0.

**Corpus `core`, celui des résultats ci-dessous.** 1 486 paragraphes, 103 170 mots. Parts : UE 24 %, États-Unis 24 %, Asie 17 %, autres pays 22 %, international 13 %.

| Bloc | Textes |
|---|---|
| UE | AI Act 2024, lignes directrices HLEG 2019 |
| États-Unis | NIST AI RMF, profil GenAI NIST, loi du Texas (TRAIGA) |
| Asie | loi-cadre coréenne (traduite), loi japonaise de 2025 (traduction officielle anglaise), mesures chinoises 2023 et 2025 (traduites) |
| Autres | loi italienne 132/2025 (traduite, articles seulement), projet de loi brésilien PL 2338 (traduit, pas encore une loi) |
| International | recommandation OCDE 2024, principes et code de conduite G7 Hiroshima, résolution ONU 78/265, déclarations de Bletchley et de Séoul |

**Hors du corpus, et pourquoi.** Les rapports International AI Safety décrivent, ils ne prescrivent pas. Les autres versions de l'AI Act (proposition, texte consolidé) doublonnent le texte de 2024. Le RGPD, le DSA et la directive sur la responsabilité du fait des produits sont des lois générales : ils sont dans une variante `core_plus_general`, pas dans le corpus principal. La littérature (OpenAlex, conférences) servira à valider, pas à construire les dimensions.

**Trois variantes servent de contrôle, elles ne sont pas encore toutes passées dans les six méthodes.** `core_uncapped` (l'UE pèse 55 %), `core_plus_general`, et `legacy9` (les 9 textes du premier essai : 78 % UE).

**Manque encore.** La convention du Conseil de l'Europe (le site bloque le téléchargement) et la recommandation UNESCO (à enregistrer à la main). Le Colorado n'est pas dans le dossier partagé.

**Langues.** L'embedding utilisé (`all-mpnet-base-v2`) ne lit que l'anglais. Les textes coréen, chinois, italien et portugais ont été traduits une fois par Qwen 7B en local (température 0, graine fixe, reprise possible si le calcul s'arrête). 1,4 h, 71 000 tokens en entrée, 47 000 en sortie. La traduction est une limite assumée du Tier 1 : au Tier 2, les scores devront revenir au texte original.

**Découpage.** Les paragraphes juridiques sont souvent trop courts. Les blocs consécutifs sont fusionnés jusqu'à 40 mots et coupés au-delà de 250. Un paragraphe est marqué « normatif » s'il contient un mot comme shall, must, should, prohibit, obligation, penalty, fine. Environ 630 paragraphes sur 1 486 le sont.

## 3. Comment on compare les méthodes

Chaque méthode affecte **les mêmes 1 486 paragraphes** à une dimension. On peut donc utiliser les mêmes mesures partout, sans seuil arbitraire.

| Mesure | Lecture |
|---|---|
| Stabilité (ARI) | On reconstruit les dimensions sur un tirage aléatoire de 80 % des paragraphes (5 graines pour A, B, C ; 3 pour D et E) et on mesure si les paragraphes restent groupés ensemble. 1 = identique, 0 = hasard. |
| Pureté par source | Part du document dominant dans une dimension, en moyenne. Proche de 1 : la dimension est un document, pas un sujet. Plus bas est mieux. |
| Multi-bloc | Part des dimensions présentes (au moins 3 paragraphes) dans au moins 3 des 5 blocs. |
| Prescriptif | Part des dimensions dont la majorité des paragraphes sont normatifs, donc notables au Tier 2. |
| Plus grande dimension | Part des paragraphes dans la plus grosse dimension. Proche de 1 : tout est tombé dans le même sac. |

Le code tient en trois fichiers : `src/data.py` (sources, traduction, corpus), `src/approaches.py` (les six méthodes), `src/evaluate.py` (le tableau). Un garde-fou arrête le calcul si le disque libre passe sous 3 Go ou si la mémoire libre passe sous 10 %, pour éviter le plantage du 18 novembre (16 Go de RAM, swap qui ne pouvait plus grossir).

## 4. Les six méthodes, et les dimensions obtenues

Les listes ci-dessous sont celles de la graine 0. Pour A, B et C, une dimension n'a pas de nom : elle est étiquetée par ses mots les plus caractéristiques (c-TF-IDF). Pour D et E, le nom est proposé par Qwen 7B.

### A — baseline : clustering des paragraphes bruts

Embeddings des 1 486 paragraphes, puis clustering hiérarchique de Ward en 12 groupes. C'est la méthode la plus simple, et la référence contre laquelle les autres doivent faire mieux.

1. AI, systems, development, trustworthy, sustainable development
2. Artificial intelligence, development, technology, article
3. GenAI, content, risks, information, data
4. Information, data, shall, law, public, content
5. AI, shall, high-risk, systems
6. AI RMF, categories and subcategories (c'est le document NIST, pas un sujet)
7. Article, shall, paragraph, committee, council (c'est la forme juridique)
8. Generated synthetic content, generative AI
9. Regulation, EU, Parliament, Council (c'est le document européen)
10. AI, intelligence, systems, law
11. AI, risks, AI RMF
12. Biometric data, remote identification

Stabilité 0,35. Pureté 0,44 : plusieurs groupes suivent un document (NIST, AI Act) ou la forme du texte (« article », « shall ») plutôt qu'un enjeu. 83 % des dimensions sont quand même présentes dans au moins 3 blocs.

### B — on ne groupe que les paragraphes normatifs

Même clustering que A, mais les groupes sont construits seulement sur les paragraphes qui prescrivent quelque chose. Les paragraphes descriptifs sont rattachés ensuite au groupe le plus proche. L'idée : le bruit (définitions, considérants, descriptions) est ce qui faisait coller A aux documents.

1. High-risk AI, AI systems, regulation
2. Generative AI, models
3. GenAI, systems, risks
4. AI systems, artificial intelligence
5. Committee, agency, article (institutions)
6. Biometric data, remote identification
7. Information, personal data, law
8. Artificial intelligence, research, development
9. Law, sanctions, unlawful
10. Article, regulation, EU (forme juridique européenne)
11. Regulatory sandbox, testing
12. Synthetic content, identifiers

Stabilité **0,57**, la meilleure. 100 % des dimensions sont dans au moins 3 blocs. 50 % sont à majorité prescriptive, le plus haut score. Retirer un bloc de juridiction change peu le résultat (ARI 0,46 à 0,62). C'est la baseline à garder.

### C — topic model (BERTopic simplifié)

Réduction de dimension (UMAP, 5 dimensions) puis HDBSCAN, qui cherche des zones denses et a le droit de laisser des paragraphes sans thème. Les thèmes sont ensuite regroupés en 12 dimensions par Ward. Une PCA à la place d'UMAP ne marche pas : presque tout tombe dans un seul groupe (testé).

Les 12 dimensions de la graine 0 ressemblent beaucoup à celles de A : regulation / shall, forme juridique (article, paragraph), GenAI et contenu, AI RMF, OCDE, biométrie, contenu synthétique, développement durable. Deux dimensions sur douze sont de nouveau « AI systems » sans autre distinction.

Stabilité **0,21**, la plus faible avec E. Une graine sur cinq s'effondre à 2 dimensions. Retirer l'UE casse le résultat (ARI 0,02). C'est un résultat négatif, et il est utile : la méthode standard de topic modeling ne tient pas sur ce corpus.

### D — hybride : le LLM extrait, le clustering regroupe

Qwen 7B lit chacun des 630 paragraphes normatifs et en sort jusqu'à 3 dispositions, sous la forme (objet régulé, type, destinataire). Exemple de type : obligation, interdiction, recommandation, droit, institution, soutien. Les dispositions sont ensuite regroupées par embeddings en 12 dimensions. Le paragraphe hérite de la dimension majoritaire de ses dispositions ; un paragraphe sans disposition va au groupe le plus proche. Le LLM ne fait que nommer les groupes.

Noms proposés par Qwen, graine 0 : AI Providers ; AI System ; AI systems ; Data Protection ; AI systems ; High-risk AI ; AI systems ; AI systems ; AI providers ; AI Technology Development ; High-risk AI systems ; Human Rights.

Le regroupement est réel (12 groupes distincts, stabilité 0,31, pureté 0,32, 100 % multi-blocs, 42 % prescriptifs). Le **nommage échoue** : 7 groupes sur 12 s'appellent « AI systems » ou « AI providers ». Un modèle de 7B ne sait pas nommer un objet régulé de façon distincte. Les dimensions de D ne sont pas citables tant qu'un humain, ou un plus gros modèle, ne les a pas renommées.

Coût mesuré : 1,3 h, 180 000 tokens en entrée, 45 000 en sortie.

### E — le LLM propose la taxonomie

Map-reduce. Le corpus est coupé en 79 morceaux d'environ 1 500 mots. Pour chaque morceau, Qwen liste au plus 6 dispositions avec une citation verbatim ; on ne garde que les citations vraiment présentes dans le texte (322 dispositions ancrées). Ces dispositions sont regroupées en 40 thèmes, que le LLM nomme. Un second appel regroupe les 40 thèmes en 10 à 15 dimensions, avec 2 à 6 sous-dimensions, sous des règles explicites : objet régulé, notable en sévérité, pas de recouvrement, et l'application n'est pas une dimension. Si la sortie est mal formée (nombre de dimensions, label vide), on relance jusqu'à 3 fois. Les trois graines ont réussi du premier coup. Chaque paragraphe est ensuite affecté à la sous-dimension la plus proche par embedding.

Le même appel est fait **sans aucun document** (contrôle). Si la taxonomie des documents ressemble à celle que le modèle sort de mémoire, ce sont les textes qui ne l'ont pas produite.

Dimensions de la graine 0, avec leurs sous-dimensions :

1. AI System Performance — fiabilité, sécurité, transparence, exactitude
2. Technical Standards — spécifications, tests, interopérabilité, sécurité
3. Training and Education in AI — formation, certification, sensibilisation
4. Public Reporting — obligations de rapport, accès public, étude d'impact
5. Risk Management — identification, évaluation, mitigation, suivi
6. Data Protection and Privacy — collecte, sécurité, droits des personnes, anonymisation
7. Vulnerable Persons and Groups — protections spéciales, accessibilité, âge, handicap
8. Algorithmic Impact Assessment — impact, biais, effets sociaux, éthique
9. Inclusive AI Governance — accès, conception inclusive, parties prenantes
10. High-Risk AI — classification, régulation renforcée, normes, surveillance
11. Use of AI in Criminal Activities — interdictions, contrôle, responsabilité
12. AI Regulatory Sandbox — cadre de test, flexibilité, protocoles
13. AI in Public Administration — usage public, transparence, responsabilité
14. Worker Information — données des salariés, droits, formation

Les graines 1 et 2, elles, donnent des dimensions beaucoup plus vagues : « AI Systems », « AI Development », « AI Use and Deployment », « AI Regulatory Framework ». D'où la stabilité de **0,12**, la plus basse.

Le contrôle sans documents (graine 0) propose : transparence envers les utilisateurs, biais et équité, vie privée, responsabilité, sécurité, contrôle humain, accessibilité, impact environnemental, impact économique, impact social. L'accord entre les trois graines (NMI 0,22) n'est qu'à peine supérieur à l'accord avec ce contrôle (NMI 0,17). **Avec un modèle de 7B, on ne peut pas affirmer que la taxonomie vient des documents.** C'est le point à corriger par rapport à la slide actuelle, qui concluait le contraire.

E est quand même la méthode dont les dimensions dépendent le moins d'un seul document (pureté 0,30) et qui couvre tous les blocs. Elle nomme des objets qu'aucune autre méthode ne sépare : sandbox, personnes vulnérables, information des travailleurs, usage criminel. Ces noms sont intéressants, mais ils ne se reproduisent pas d'une graine à l'autre.

Coût mesuré : 1,4 h, 178 000 tokens en entrée, 39 000 en sortie.

### F — on part de taxonomies qui existent déjà

Aucune découverte. Chaque paragraphe va vers la catégorie la plus proche, par embedding, de deux listes fixes.

HLEG, 7 exigences : contrôle humain ; robustesse et sécurité ; vie privée et gouvernance des données ; transparence ; diversité, non-discrimination et équité ; bien-être social et environnemental ; responsabilité.

Jobin, Ienca et Vayena 2019, 11 principes : transparence, justice et équité, non-malfaisance, responsabilité, vie privée, bienfaisance, liberté et autonomie, confiance, soutenabilité, dignité, solidarité.

Il n'y a pas de stabilité à calculer : la liste est fixée, elle ne dépend pas d'un tirage. Le résultat utile est ailleurs. L'accord entre F et toutes les méthodes apprises sur les textes est faible (NMI 0,11 à 0,18). Les regroupements trouvés dans les lois ne coïncident pas avec les principes éthiques de la littérature. HLEG et Jobin restent le point de comparaison externe, pas le résultat.

## 5. Lecture d'ensemble

| Méthode | Stabilité | Pureté (bas = mieux) | ≥ 3 blocs | Prescriptif |
|---|---|---|---|---|
| A, baseline | 0,35 | 0,44 | 83 % | 33 % |
| B, filtre normatif | **0,57** | 0,40 | 100 % | **50 %** |
| C, topic model | 0,21 | 0,52 | 75 % | 42 % |
| D, hybride | 0,31 | 0,32 | 100 % | 42 % |
| E, LLM | 0,12 | **0,30** | 100 % | 14 % |
| F, HLEG / Jobin | — | 0,23–0,28 | 100 % | 18–29 % |

B est la seule méthode à la fois stable, comparable entre pays, et composée de texte qu'on pourra noter. C ne tient pas. D regroupe mieux que E mais ne sait pas nommer. E propose les dimensions les plus lisibles sur une graine, et les plus instables sur trois.

Les méthodes ne s'accordent pas entre elles (NMI 0,11 à 0,51). A, B et C se ressemblent un peu (0,44 à 0,51). D, E et F sont chacune dans leur coin. Ce n'est pas un échec de mesure : les six méthodes ne répondent pas à la même question. A, B et C groupent des paragraphes qui se ressemblent. E et F imposent une liste de sujets. La liste finale devra être choisie, pas votée.

## 6. Ce que ça coûte, et ce qu'un modèle en ligne changerait

Tout a tourné en local sur le Mac (M4, 16 Go) avec Qwen 2.5 7B (4,7 Go) et un modèle d'embeddings d'environ 400 Mo. Rien n'a été payé.

Les tokens réellement consommés, repris au tarif Claude de novembre 2026 (le compte est à ±20 % près, les tokenizers diffèrent) :

| Run | Heures locales | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|---|
| Traduction | 1,4 | ~0,03 $ | ~0,60 $ | ~1,20 $ |
| D, 3 graines | 1,3 | 0,04 $ | 0,81 $ | 1,61 $ |
| E, 3 graines | 1,4 | 0,04 $ | 0,74 $ | 1,48 $ |

Refaire D et E avec un modèle nettement meilleur coûte donc de l'ordre de 2 $ (Sonnet) à 3 $ (Opus) pour trois graines, et moins de 10 $ pour un protocole plus large (10 graines, variantes de corpus). L'alternative gratuite est un GPU du cluster RCP de l'EPFL, qui permettrait un modèle ouvert bien plus gros que 7B. Le disque du Mac (souvent sous les 10 Go libres, à cause des mises à jour système) interdit de télécharger un modèle plus gros en local.

## 7. Ce qu'on peut dire vendredi, et ce qu'on ne peut pas dire

On peut dire : le corpus est défini par une règle, équilibré par juridiction, et il manque deux textes (CoE, UNESCO). Six méthodes ont été comparées sur les mêmes paragraphes avec les mêmes mesures. Filtrer le texte non prescriptif est l'amélioration la plus nette et la plus robuste. Un topic model ne tient pas. Un LLM local de 7B trouve des dimensions plus transversales, mais il ne les stabilise pas et il les nomme mal. Un modèle plus fort est réaliste pour quelques dollars, ou via un GPU de l'école.

On ne peut pas dire : que la taxonomie vient des documents plutôt que de la mémoire du modèle. Le contrôle sans documents ne le montre pas à l'échelle de 7B. On ne peut pas non plus présenter les noms de D, ni une graine isolée de E, comme « les » dimensions du projet.

Questions concrètes pour Angelo : quels textes manquants valent le coup (CoE, UNESCO, Colorado) ; est-ce qu'on part de B en faisant nommer les groupes par un plus gros modèle, ou est-ce qu'on stabilise E ; et est-ce qu'il y a un budget API ou un GPU RCP.

## 8. Après vendredi

La liste de dimensions retenue, une fois choisie, sert d'entrée au Tier 2 : retrouver les dispositions (recherche par mots-clés contre recherche par embeddings) puis les noter sur les trois axes. La validation humaine reste à faire : trois personnes affectent environ 100 paragraphes, et on mesure l'accord (kappa de Cohen) avec l'affectation automatique.
