# Benchmark de test FinRAG

Le jeu `benchmark.jsonl` contient **50 questions nouvelles**, 25 en français et 25 en anglais. Il est indépendant des questions de développement des étapes 2 à 4. Son empreinte a été écrite dans `benchmark.sha256` avant le pilote. La liste `ragas_sample.json` a également été fixée avant le pilote à partir d’un ordre de hachage déterministe, avec un cas par couple catégorie-langue.

| Catégorie | Français | Anglais | Total |
| --- | ---: | ---: | ---: |
| Extraction | 10 | 10 | 20 |
| Comparaison | 5 | 5 | 10 |
| Calcul | 5 | 5 | 10 |
| Non répondable | 5 | 5 | 10 |

## Références

Les questions ont été rédigées à partir des états financiers et ventilations publiés par Apple, Amazon et Alphabet. Aucune réponse FinRAG n’a servi à établir la vérité de référence. Les exercices utilisés sont ceux clos le 28 septembre 2024 pour Apple et le 31 décembre 2024 pour Amazon et Alphabet. Les comparaisons interentreprises portent sur les exercices propres à chaque société. Les questions non répondables ciblent une période hors corpus ou un niveau de détail indisponible, comme les stocks propres à l’iPhone ou le résultat net autonome de YouTube.

Pour chaque fait attendu, le script `scripts/build_benchmark.py` vérifie le libellé, la colonne 2024 et la valeur sur la page officielle et retrouve la même ligne dans les passages Qdrant. Les extraits, numéros de pages PDF, URL et identifiants stables sont conservés. Les montants d’achats et de paiements demandés comme dépenses sont exprimés en valeur absolue. Les calculs sont recomputés avec `Decimal`. Les ratios et pourcentages à deux décimales admettent une demi-unité au dernier chiffre. Les montants entiers demandés en millions d’USD admettent les conversions exactes.

Le périmètre est limité à trois rapports et les preuves ne sont pas exhaustives à l’échelle des 870 passages. Les alternatives validées sont rattachées au même fait. Une question multi-preuves est complète si au moins une alternative de chaque groupe est présente. Un passage peut satisfaire plusieurs groupes. `reference_exhaustive` est faux pour tous les cas, ce qui rend le Recall@5 déterministe non calculable. Le Context Recall de RAGAS utilise la réponse de référence et constitue une mesure distincte. Les questions portant sur le chiffre d’affaires et la marge des services Apple, la croissance AWS, la marge opérationnelle Amazon et les rachats Alphabet, déjà utilisées lors du développement, ont été écartées comme cibles directes.

Plusieurs questions de comparaison et de calcul partagent des données de base avec des questions d’extraction. Les résultats restent liés à ce corpus et à ce jeu de formulations. Lors de la revue de génération, `review_proofs.json` répertorie les sources complémentaires vérifiées dans les PDF. Ces sources peuvent corriger un verdict de citation pour une réponse précise. L’annotation figée, les résultats de retrieval et les verdicts automatiques restent la référence de l’expérience.

## Format et reproduction

Chaque ligne contient l’identifiant, la formulation, la catégorie, la langue, la difficulté, les entreprises et périodes, la réponse de référence, les valeurs attendues et les groupes de preuves avec alternatives. Les calculs ont une formule explicite. Une question non répondable porte une justification et l’URL du rapport de référence. Les groupes de preuves et valeurs sont vides pour ces questions.

```powershell
python -X utf8 -m scripts.build_benchmark
Get-FileHash -Algorithm SHA256 data/evaluation/benchmark.jsonl
```

Le constructeur refuse d’écraser un contenu différent. `benchmark_state.sqlite` contient les mesures individuelles et les sorties Gemini réutilisables à l’identique, scindées par empreinte de protocole. `benchmark_translations.sqlite` met en cache les traductions françaises. Ces fichiers locaux sont exclus de Git et ne contiennent pas les clés API.
