# FinRAG · Évaluation expérimentale

Benchmark figé `8835295871c95b8c0c42f0dcd3280e153a267faed75e02c0ad8d27ae2162b906`.
Les références reposent sur les PDF officiels et les identifiants des passages Qdrant. Les anciens cas servent au développement.

## Recherche et réponses

| Architecture | Hit@5 | MRR@5 | Toutes les preuves @5 | Correctes / 40 | Incorrectes | Refus injustifiés | Refus hors corpus / 10 | Citations invalides | Pertinence des citations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vectoriel | 37,5 % | 0,256 | 37,5 % | 19/40 | 2 | 19 | 10/10 | 0 | 66,7 % |
| Hybride original | 42,5 % | 0,276 | 35,0 % | 18/40 | 2 | 20 | 10/10 | 0 | 73,3 % |
| Hybride traduit | 65,0 % | 0,400 | 55,0 % | 27/40 | 2 | 11 | 10/10 | 0 | 77,8 % |
| Avancé original | 57,5 % | 0,400 | 47,5 % | 20/40 | 5 | 12 | 10/10 | 3 | 78,9 % |
| Avancé traduit | 65,0 % | 0,430 | 50,0 % | 22/40 | 4 | 11 | 10/10 | 3 | 83,3 % |

Hit Rate et MRR portent sur la première preuve annotée. La couverture complète exige une source par fait requis, donc plusieurs passages lorsque aucun passage ne contient toutes les données. Les annotations ne sont pas exhaustives sur les 870 passages. Recall@5 documentaire est laissé vide.
L’exactitude combine les montants et unités attendus avec les preuves citées. La revue des sources a corrigé 20 verdicts. Les vérifications complémentaires sont enregistrées à part dans le JSON. Les erreurs de fournisseur ne sont pas des refus. Les dénominateurs 40 et 10 représentent le plan d’expérience.

| Architecture | Questions avec sortie évaluée / 50 | Répondables évaluées / 40 | Hors corpus évaluées / 10 | Exactitude numérique parmi les réponses livrées | Erreurs API finales |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vectoriel | 50/50 | 40/40 | 10/10 | 90,5 % | 0 |
| Hybride original | 50/50 | 40/40 | 10/10 | 90,0 % | 0 |
| Hybride traduit | 50/50 | 40/40 | 10/10 | 93,1 % | 0 |
| Avancé original | 50/50 | 40/40 | 10/10 | 80,0 % | 0 |
| Avancé traduit | 50/50 | 40/40 | 10/10 | 84,6 % | 0 |

![Couverture et exactitude](benchmark_quality.png)

## Latence et consommation

| Architecture | Recherche méd. / P95 (s) | Total nouvelle génération méd. / P95 (s) | Total avec réutilisation méd. / P95 (s) | Appels nouveaux / réutilisés | Tokens déclarés | Coût estimé USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vectoriel | 0,034 / 0,053 | 1,371 / 7,917 | — / — | 50 / 0 | 127868 | 0,0468 |
| Hybride original | 0,039 / 0,055 | 1,408 / 5,580 | — / — | 50 / 0 | 126623 | 0,0459 |
| Hybride traduit | 0,039 / 0,054 | 1,441 / 4,034 | 0,045 / 0,059 | 25 / 25 | 64543 | 0,0241 |
| Avancé original | 3,577 / 4,036 | 5,324 / 42,697 | — / — | 50 / 0 | 135123 | 0,0490 |
| Avancé traduit | 3,665 / 4,018 | 5,364 / 31,483 | 3,637 / 3,988 | 14 / 36 | 37635 | 0,0141 |

| Composant par architecture | Vectorielle | BM25 | RRF | Reranking | Traduction en cache | Gemini, appels nouveaux |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vectoriel | 34,3 / 53,3 | — | — | — | — | 1332,9 / 7871,0 |
| Hybride original | 31,8 / 44,6 | 6,0 / 9,0 | 1,0 / 1,7 | — | — | 1359,5 / 5528,4 |
| Hybride traduit | 31,4 / 41,8 | 6,3 / 10,0 | 1,0 / 1,7 | — | 2,0 / 2,6 | 1389,4 / 3982,5 |
| Avancé original | 30,3 / 40,3 | 6,1 / 10,3 | 0,7 / 1,5 | 3538,5 / 3996,2 | — | 1539,8 / 39216,9 |
| Avancé traduit | 37,5 / 47,8 | 7,7 / 11,4 | 1,3 / 1,7 | 3611,3 / 3976,3 | 1,1 / 1,6 | 1607,4 / 27696,1 |

Traduction froide des questions françaises · 25 appels mesurés, médiane 0,908 s, P95 2,730 s et surcoût partagé de 0,00266 USD. Les questions anglaises sont transmises directement à BM25.
Les temps par composant sont donnés en millisecondes sous la forme médiane / P95. Le P95 utilise une interpolation linéaire.
Les totaux chauds additionnent le retrieval mesuré et la génération ou la réutilisation observée. Le CSV contient aussi les totaux avec le coût temporel de la traduction froide et l’estimation sans réutilisation des générations. Les délais d’appel incluent les attentes et reprises temporaires de quota observées. Le coût cumulé enregistré est estimé à 0,2701 USD, hors appels de mise au point. Les prix indiquent un tarif de référence et peuvent différer de la facturation.

![Latences comparées](benchmark_latency.png)

## RAGAS

| Architecture | Context Precision | Context Recall | Faithfulness | Answer Relevancy |
| --- | ---: | ---: | ---: | ---: |
| Vectoriel | 0,250 (6) | 0,333 (6) | 0,750 (2) | 0,940 (2) |
| Hybride original | 0,333 (6) | 0,583 (6) | 1,000 (3) | 0,932 (3) |
| Hybride traduit | 0,389 (6) | 0,833 (6) | 1,000 (5) | 0,931 (5) |
| Avancé original | 0,283 (6) | 0,500 (6) | 1,000 (3) | 0,934 (3) |
| Avancé traduit | 0,283 (6) | 0,500 (6) | 1,000 (3) | 0,934 (3) |

Les parenthèses indiquent les nombres de scores disponibles. Le sous-ensemble de huit cas a été figé avant les essais, avec un cas par catégorie et langue. Context Precision note le classement des passages pertinents et Context Recall estime la couverture des faits de la réponse de référence. Ces deux métriques sont calculables sur six références répondables au maximum. Faithfulness vérifie que les affirmations des réponses livrées sont étayées par le contexte. Answer Relevancy mesure la proximité avec la question posée.
Les refus, erreurs et scores manquants sont identifiés dans le JSON. Les moyennes sur les seuls cas communs aux cinq configurations sont enregistrées sous `paired_mean`.
Le juge est `gemini-3.5-flash-lite` via RAGAS 0.4.4, avec température 0 et une limite de 1 536 tokens. Answer Relevancy utilise une question générée par réponse et des embeddings E5 locaux avec le préfixe `query: `. Le modèle partagé avec le générateur peut favoriser des formulations ou des jugements similaires. Le coût estimé du juge est de 0,0875 USD. L’exactitude des nombres et la vérification des sources complètent ces scores.

![Scores RAGAS et couverture](benchmark_ragas.png)

## Catégories et langues

Les cellules indiquent Hit@5 / correctes / refus justifiés. Pour les cas hors corpus, Hit@5 est sans objet.

| Groupe | Vectoriel | Hybride original | Hybride traduit | Avancé original | Avancé traduit |
| --- | --- | --- | --- | --- | --- |
| extraction | 45,0 % / 12 / 0 | 45,0 % / 11 / 0 | 65,0 % / 17 / 0 | 70,0 % / 13 / 0 | 70,0 % / 13 / 0 |
| comparison | 20,0 % / 2 / 0 | 40,0 % / 4 / 0 | 70,0 % / 5 / 0 | 40,0 % / 3 / 0 | 70,0 % / 5 / 0 |
| calculation | 40,0 % / 5 / 0 | 40,0 % / 3 / 0 | 60,0 % / 5 / 0 | 50,0 % / 4 / 0 | 50,0 % / 4 / 0 |
| unanswerable | — / 0 / 10 | — / 0 / 10 | — / 0 / 10 | — / 0 / 10 | — / 0 / 10 |
| fr | 30,0 % / 9 / 5 | 25,0 % / 7 / 5 | 70,0 % / 16 / 5 | 45,0 % / 10 / 5 | 60,0 % / 12 / 5 |
| en | 45,0 % / 10 / 5 | 60,0 % / 11 / 5 | 60,0 % / 11 / 5 | 70,0 % / 10 / 5 | 70,0 % / 10 / 5 |

## Recommandation

**Hybride traduit**. L’hybride traduit retrouve toutes les preuves pour 22 cas sur 40 et répond correctement à 27 cas. L’avancé traduit obtient le meilleur MRR@5 (0,430) et une médiane de recherche CPU de 3,67 s. L’hybride traduit atteint 17/20 en extraction, 5/10 en comparaison et 5/10 en calcul. En français, la traduction fait passer l’hybride de 7 à 16 réponses correctes sur 20. Les deux variantes hybrides obtiennent 11/20 en anglais.

Le corpus couvre trois entreprises et un exercice. Les résultats par catégorie portent sur 10 à 20 questions. Les temps de recherche dépendent du matériel et le coût marginal d’une traduction à froid est partagé entre les deux variantes traduites.

[Commandes de reproduction](../../README.md#étape-5--évaluation-expérimentale-et-ragas) · [Détail du retrieval](benchmark_retrieval.json) · [Détail de la génération](benchmark_generation.json) · [Scores RAGAS](ragas_evaluation.json) · [CSV comparatif](final_comparison.csv)
