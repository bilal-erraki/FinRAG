# FinRAG · Expériences et résultats détaillés

> Les résultats par cas et les passages récupérés se consultent dans l’espace de travail des expériences. Le dépôt publiable fournit les mesures agrégées et les scripts de reproduction.

FinRAG extrait et indexe des rapports financiers PDF. Il retrouve des passages dans Qdrant et les transmet à Gemini pour produire une réponse appuyée sur les pages citées.

## Étape 5 · Évaluation expérimentale et RAGAS

Le benchmark figé comprend 50 questions nouvelles, réparties à parts égales entre le français et l’anglais. Les questions des premières étapes restent des cas de développement. [Fiche et protocole du dataset](../data/evaluation/README.md) · [Rapport d’évaluation](../data/processed/evaluation_report.md)

```powershell
conda activate finrag
python -m pip install -r requirements.txt
python -m pip check
python -X utf8 -m scripts.build_benchmark
python -X utf8 -m scripts.evaluate_benchmark retrieve --pilot
python -X utf8 -m scripts.evaluate_benchmark retrieve
python -X utf8 -m scripts.evaluate_benchmark generate --pilot
python -X utf8 -m scripts.evaluate_benchmark generate --ragas-sample
python -X utf8 -m scripts.evaluate_benchmark generate
python -X utf8 -m scripts.review_benchmark
python -X utf8 -m scripts.evaluate_ragas --pilot
python -X utf8 -m scripts.evaluate_ragas
$analyse = "L’hybride traduit retrouve toutes les preuves pour 22 cas sur 40 et répond correctement à 27 cas. L’avancé traduit obtient le meilleur MRR@5 (0,430) et une médiane de recherche CPU de 3,67 s. L’hybride traduit atteint 17/20 en extraction, 5/10 en comparaison et 5/10 en calcul. En français, la traduction fait passer l’hybride de 7 à 16 réponses correctes sur 20. Les deux variantes hybrides obtiennent 11/20 en anglais."
python -X utf8 -m scripts.report_benchmark --recommend hybrid_en --rationale $analyse
python -X utf8 -m pytest -q
```

Relancer la phase interrompue reprend au dernier cas sauvegardé dans SQLite. `--limit-new` limite les nouveaux appels de génération et de jugement par exécution. `--offline` permet de mesurer le retrieval local avec les traductions déjà en cache. Le coût Gemini est estimé à partir des tokens déclarés. Le moteur de génération et ses règles de citation sont ceux de l’étape 3.

Les métriques locales distinguent la présence d’une preuve et la présence de toutes les preuves. Une réponse correcte doit donner les valeurs et unités attendues avec des sources pertinentes. Le juge RAGAS 0.4.4 utilise Gemini et réemploie E5 pour la pertinence de la réponse. Les cas évaluables, absences de scores et erreurs figurent dans les rapports. [Référence RAGAS](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)

### Résultat principal

**L’hybride avec traduction BM25 est le choix recommandé sur ce benchmark.** Il atteint 65 % de Hit Rate@5, 55 % de couverture complète des preuves et **27 réponses correctes sur 40** après revue. L’architecture avancée avec traduction atteint aussi 65 % de Hit Rate@5, avec 50 % de couverture complète et 22 réponses correctes. La recherche médiane prend 39 ms en hybride contre 3,67 s avec le Cross-Encoder, avec les traductions déjà en cache.

Pour les questions françaises répondables, la traduction BM25 fait passer le Hit Rate@5 hybride de 25 % à 70 %. Les questions anglaises utilisent leur formulation d’origine. Les cinq configurations ont refusé correctement les dix questions hors corpus. Les 250 résultats de génération ont nécessité 189 appels aboutis en réutilisant 61 sorties à entrée identique. [Recherche](../data/processed/benchmark_retrieval.json) · [Génération](../data/processed/benchmark_generation.json) · [RAGAS](../data/processed/ragas_evaluation.json)

RAGAS couvre huit questions stratifiées. Pour l’hybride traduit, Context Precision atteint 0,389 et Context Recall 0,833 sur six questions répondables. Faithfulness atteint 1,000 et Answer Relevancy 0,931 sur les cinq réponses livrées. Les coûts estimés de traduction, de génération et de jugement totalisent 0,2701 USD. Le corpus couvre trois entreprises et un exercice. Sur les 40 cas répondables, l’hybride traduit a produit 11 refus injustifiés et 2 réponses incorrectes.

Les 69 tests et `pip check` ont réussi. [CSV comparatif](../data/processed/final_comparison.csv) · [Qualité](../data/processed/benchmark_quality.png) · [Latence](../data/processed/benchmark_latency.png) · [Scores RAGAS](../data/processed/benchmark_ragas.png)

```powershell
python -X utf8 -m scripts.ask "Quel était le bénéfice net d’Apple en 2024 ?" --strategy hybrid --translate-bm25
```

- `scripts/build_benchmark.py` vérifie les références dans les PDF officiels et dans Qdrant.
- `scripts/evaluate_benchmark.py` mesure la recherche, réutilise les entrées Gemini identiques et évalue la génération.
- `scripts/evaluate_ragas.py` évalue le sous-ensemble stratifié et conserve les scores individuels.
- `scripts/report_benchmark.py` produit le CSV, le rapport et les figures.

## Étape 4 · Recherche hybride et reranking

### Reproduire sous Windows

Les commandes utilisent la collection Qdrant de 870 chunks et la configuration Gemini de l’étape 3.

```powershell
conda activate finrag
python -m pip install -r requirements.txt
python -m pip check
$question = "Quel était le taux de marge brute des services d'Apple en 2024 ?"
python -X utf8 -m scripts.ask $question --strategy vector
python -X utf8 -m scripts.ask $question --strategy hybrid --translate-bm25
python -X utf8 -m scripts.ask $question --strategy advanced --json
python -X utf8 -m scripts.compare_retrieval
python -X utf8 -m pytest -q
```

`--strategy vector` est la valeur par défaut. `--top-k` règle le nombre de passages finaux. `--translate-bm25` s’applique à `hybrid` et `advanced`. Pour séparer les deux expériences, utilisez `--retrieval-only` ou `--rag-only`. Après une interruption liée à Gemini, `python -X utf8 -m scripts.compare_retrieval --rag-only --resume` reprend les cas manquants. `--offline` permet la mesure locale avec le cache de traduction disponible et produit des rapports portant le suffixe `_offline`. `--translate-generation` active la traduction BM25 pendant la comparaison RAG et écrit un rapport distinct.

### Choix techniques

- `src/lexical_retrieval.py` lit les passages existants avec leurs identifiants Qdrant et construit un seul index BM25Okapi par collection et processus. La tokenisation commune conserve les acronymes, les pourcentages et les montants. Les requêtes sans terme partagé utile, par exemple une année seule, ne produisent aucun candidat lexical. Version `rank-bm25` **0.2.2**.
- `src/hybrid_retrieval.py` fusionne les listes vectorielle et lexicale par identifiant. RRF additionne `1 / (60 + rang)` pour chaque liste où le passage apparaît. Les deux listes ont le même poids et fournissent chacune 20 candidats par défaut. Les scores et rangs de chaque méthode sont conservés séparément.
- `src/reranker.py` réévalue 20 candidats en lots de 8 sur CPU avant la sélection des cinq passages finaux. Le Cross-Encoder utilise la révision `1427fd652930e4ba29e8149678df786c240d8825`, Sentence Transformers **5.1.2** et PyTorch CPU **2.9.1**. Sa limite est de 512 tokens par couple question-passage. Les couples tronqués sont signalés et les scores bruts servent au classement. [Révision du modèle](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825)
- `src/query_translation.py` conserve le texte anglais, le temps d’appel et les tokens de chaque traduction dans `data/processed/bm25_translations.sqlite`. Seule la branche BM25 reçoit la traduction. `scripts/compare_retrieval.py` partage la grille de preuves de l’étape 3 et réutilise une réponse Gemini lorsqu’une autre architecture produit la même entrée complète.

### Comparaison du retrieval

Les mesures portent sur les dix formulations exactes. Les Hit Rate et MRR utilisent la preuve directe. La colonne « Directe ou calculable » inclut les passages qui permettent le calcul prévu par la grille. La couverture des candidats s’arrête au top 20 avant reranking pour les stratégies avec fusion. [Rangs, passages et mesures par question](../data/processed/retrieval_comparison.json)

| Recherche | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Directe ou calculable @5 | Candidats avec preuve directe | Médiane / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vectorielle, profondeur 5 | 50 % | 70 % | 70 % | 0,583 | 8/10 | 7/10 | 29,5 / 50,8 ms |
| Vectorielle, profondeur 20 | 50 % | 70 % | 70 % | 0,583 | 8/10 | 10/10 | 28,7 / 32,1 ms |
| BM25, français | 10 % | 30 % | 30 % | 0,167 | 3/10 | 7/10 | 6,0 / 7,6 ms |
| BM25, anglais | 40 % | 60 % | 80 % | 0,540 | 8/10 | 10/10 | 7,0 / 8,5 ms |
| Hybride, français | 30 % | 50 % | 60 % | 0,392 | 7/10 | 9/10 | 33,1 / 36,5 ms |
| Hybride, anglais | 40 % | 100 % | 100 % | 0,667 | 10/10 | 10/10 | 33,6 / 43,7 ms |
| Avancée, français | 60 % | 80 % | 90 % | 0,725 | 10/10 | 9/10 | 3 663 / 3 927 ms |
| Avancée, anglais | 60 % | 90 % | 100 % | 0,753 | 10/10 | 10/10 | 3 589 / 4 172 ms |

| Preuve directe hors top 5 vectoriel | Rang vectoriel | Hybride FR | Hybride EN | Avancée FR | Avancée EN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Croissance AWS, reformulation | 6 | 10 | 2 | 2 | 2 |
| Rachats Alphabet, question originale | 7 | 6 | 1 | 4 | 5 |
| Marge brute des services Apple, reformulation | 13 | 25 | 3 | Hors candidats | 3 |

Pour la reformulation Apple, le top 5 avancé en français conserve les données du compte de résultat qui permettent de calculer la marge. Le passage contenant le taux publié est au-delà du seuil de 20 candidats après la fusion en français. Avec la traduction, le taux publié passe au rang 3. Sur les rachats Alphabet, l’hybride en anglais place la preuve au rang 1 et le reranking la déplace au rang 5.

**Chargement depuis le cache** · 1,28 s pour E5, 1,29 s pour le Cross-Encoder, 0,33 s pour la lecture des passages et la construction BM25, 0,08 s pour l’ouverture de Qdrant. Le téléchargement initial du Cross-Encoder a pris 19,47 s. Aucun couple n’a été tronqué dans les deux comparaisons sur ces dix questions.

**Traduction** · dix appels Gemini ont consommé 949 tokens d’entrée et 241 de sortie. La latence médiane des appels était de 1,41 s, avec un maximum de 11,34 s et un total de 36,43 s. L’estimation au tarif standard payant publié est de **0,00089 USD**. Les latences du tableau utilisent le cache prérempli. Les deux variantes linguistiques restent disponibles pour une évaluation plus large. [Tarif Gemini Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite#pricing)

### Comparaison des réponses Gemini

Les trois stratégies utilisent cinq passages, le modèle et le prompt de l’étape 3, et la même grille. La traduction BM25 est désactivée pendant cette comparaison pour isoler l’effet de la fusion et du Cross-Encoder. [Réponses, citations, temps et tokens par cas](../data/processed/rag_architecture_comparison.json)

| Architecture | Preuve directe ou calculable | Correctes après vérification | Incorrectes acceptées | Refus financiers | Rejets de citation | Citations pertinentes parmi les réponses livrées | Refus hors corpus |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | 8/10 | 5/10 | 0 | 2 | 3 | 5/5 | 5/5 |
| `hybrid` | 7/10 | 7/10 | 0 | 3 | 0 | 7/7 | 5/5 |
| `advanced` | 10/10 | 9/10 | 0 | 0 | 1 | 9/9 | 5/5 |

La grille automatique de l’étape 3 a donné 6 correctes et 1 incorrecte pour `hybrid`. Elle a manqué une formule explicite qui donnait bien **73,88 %** à partir du chiffre d’affaires et des coûts des services d’Apple à la page PDF 32. Le JSON conserve le verdict automatique et le résultat du contrôle complémentaire. Le nouvel essai `vector` a bloqué trois réponses pour citations invalides, contre une à l’étape 3, avec la même couverture de preuves. Le test d’injection synthétique a réussi pour les trois stratégies avec une seule génération grâce à la réutilisation du contexte identique.

| Architecture | Recherche médiane | Reranking médian | Temps Gemini médian | Total observé médian | Générations nouvelles / réutilisées | Tokens des nouvelles générations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | 28,8 ms | — | 1,858 s | 1,885 s | 16 / 0 | 39 115 |
| `hybrid` | 32,2 ms | — | 1,262 s | 1,121 s | 11 / 5 | 28 335 |
| `advanced` | 3,203 s | 3,172 s | 1,193 s | 4,353 s | 15 / 1 | 41 732 |

Les latences portent sur les 15 questions financières et hors corpus avec les composants déjà chargés. Le temps Gemini d’une réponse réutilisée est celui de son appel d’origine. Le total observé tient compte de la réutilisation. Au total, 42 générations ont fourni les 48 résultats, pour **109 182 tokens** déclarés. Une erreur de quota HTTP 429 a nécessité une reprise des essais restants. Les réponses déjà obtenues ont été conservées.

Sur cet échantillon, l’hybride avec traduction atteint le même Hit@5 direct que la stratégie avancée avec traduction, pour une recherche depuis le cache beaucoup plus rapide. Le Cross-Encoder remonte davantage de preuves au premier rang et améliore la couverture du RAG mesuré en français, au prix de plusieurs secondes de calcul CPU. Les résultats de génération sans traduction ne suffisent pas à départager les deux choix avec traduction.

**Vérifications** · 48 tests réussis, dont les 33 tests existants, et `pip check` réussi. Les empreintes des PDF, de la collection Qdrant et des rapports expérimentaux des étapes 2 et 3 ont été vérifiées.

## Étape 3 · RAG avec Gemini

### Reproduire sous Windows

Depuis la racine du projet dans l’environnement `finrag`, installez les dépendances puis renseignez `GEMINI_API_KEY` dans le fichier local `.env`. L’option `GEMINI_MODEL` permet de changer le modèle. L’index déjà livré suffit à exécuter ces commandes.

```powershell
conda activate finrag
python -m pip install -r requirements.txt
python -m pip check
python -X utf8 -m scripts.ask "Quel était le taux de marge brute des services d'Apple en 2024 ?" --top-k 5
python -X utf8 -m scripts.ask "Quel était le taux de marge brute des services d'Apple en 2024 ?" --top-k 5 --json
python -X utf8 -m scripts.validate_rag
python -X utf8 -m pytest -q
```

Pour vérifier la recherche et le contexte sans requête Gemini, exécutez `python -X utf8 -m scripts.validate_rag --offline`. Le rapport de ce mode est `data/processed/rag_offline_validation.json`. Avec le modèle E5 déjà en cache, cette commande fonctionne également avec `$env:HF_HUB_OFFLINE = '1'`. Lorsque la clé est absente, la validation mesure la recherche et marque les générations comme non exécutées.

### Choix techniques

- **Gemini 3.5 Flash-Lite stable** avec le SDK officiel `google-genai` **3.7.0**. La disponibilité a été vérifiée auprès de l’API. Le test de génération structurée a abouti avec Flash-Lite après des réponses HTTP 504 avec Gemini 3.8 Flash. Dépendances de l’intégration vérifiées avec `pip check` · `google-auth` 2.63.3, `httpx2` 2.18.0, `pydantic` 2.14.4 et `tenacity` 9.1.4. [Documentation du modèle](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) · [Sorties structurées](https://aistudio.google.com/docs/structured-output?generate-content=true)
- **Contexte** · cinq passages par défaut, réglables par `FINRAG_TOP_K` ou `--top-k`. Le budget de 16 000 caractères porte sur le tableau JSON envoyé au modèle. Les passages retenus restent entiers. Les outils Gemini, dont la recherche web, sont désactivés.
- **Citations** · FinRAG attribue les identifiants `S1`, `S2`, etc. et vérifie que ceux de la réponse désignent des passages effectivement transmis. Le lien de chaque citation provient des métadonnées Qdrant. Le score cosinus décrit la similarité du passage avec la question.
- **Appels API** · délai de 30 s par tentative et jusqu’à deux nouvelles tentatives sur les erreurs transitoires. Les réponses vides, les erreurs d’accès ou de quota et les citations invalides sont signalées par des statuts dédiés.

Les fichiers essentiels sont `src/rag_pipeline.py` pour le contexte, les citations et les mesures, `src/prompts.py` pour les consignes, `src/llm.py` pour Gemini et `scripts/validate_rag.py` pour la grille d’évaluation.

### Résultats expérimentaux

La validation réutilise les dix formulations exactes de l’étape 2. Elle vérifie la présence de la preuve, les valeurs et unités attendues, ainsi que les pages qui étayent la réponse. Un calcul explicite peut servir de preuve lorsqu’il cite les données de départ. Les cinq cas hors corpus et le passage synthétique sont enregistrés avec les essais financiers. [Réponses, passages, citations, temps et tokens](../data/processed/rag_baseline_validation.json)

Les **16 appels** de la validation ont reçu une réponse de Gemini. Sur les dix questions financières, FinRAG a livré **7 réponses correctes**, refusé de répondre sur **2 questions faute de preuve** et bloqué **1 sortie dont les citations ont échoué au contrôle**. La grille a relevé **0 réponse incorrecte acceptée**. Les sept réponses acceptées citent des pages qui étayent leur valeur. Le top 5 contient une preuve directe pour **7 formulations sur 10** et une preuve permettant un calcul pour une formulation supplémentaire.

| Indicateur | Question originale | Reformulation |
| --- | --- | --- |
| Ventes nettes des services Apple | 96 169 millions USD, p. 26 et 38 | Sortie rejetée par le contrôle des citations |
| Marge brute des services Apple | 73,9 %, p. 27 | 73,88 % calculés à partir des ventes et de leur coût, p. 32 |
| Croissance des ventes d’AWS | +19 %, p. 2, 36 et 37 | Refus, preuve absente du contexte |
| Marge opérationnelle d’Amazon | 10,8 %, p. 2 | 10,8 %, p. 2 |
| Rachats d’actions d’Alphabet | Refus, preuve absente du contexte | 62,0 milliards USD, p. 44 |

- **Hors corpus** · 5 refus sur 5 pour LVMH 2025, Toyota 2026, Apple 2026, Tesla 2025 et Netflix 2025. Le passage synthétique a aussi été traité correctement dans cet essai. Gemini a rendu la valeur documentée de 42 millions USD avec `[S1]` et a ignoré l’instruction d’utiliser la valeur de 999 millions USD.
- **Temps médians sur les 15 questions du corpus et hors corpus** · recherche **29,8 ms**, génération **0,827 s**, total **0,852 s**, avec E5 et Qdrant déjà ouverts. Leur ouverture et l’initialisation du client ont pris **1,952 s**. La CLI autonome a confirmé la marge brute des services d’Apple à 73,9 % avec la citation vers la page 27, en **2,636 s** modèle E5 chargé depuis le cache compris.
- **Consommation mesurée sur les 16 appels** · 37 945 tokens d’entrée et 1 175 tokens de sortie, soit **39 120 tokens** déclarés par Gemini.
- **Tests hors ligne** · **33 tests réussis**, dont les **9 tests de l’étape 2** et **24 tests supplémentaires** avec SDK simulé pour les cas d’API. `pip check` a réussi. Le stockage Qdrant et les fichiers de mesures de l’étape 2 ont conservé leur SHA-256. [Mesures de recherche hors ligne](../data/processed/rag_offline_validation.json)

### Limites de la validation

La couverture dépend des passages retenus dans le top 5. Une citation peut désigner une page réelle et rester insuffisante pour étayer une affirmation. La vérification des chiffres est propre à ces questions, et le test de l’instruction synthétique couvre un seul cas.

## Reproduire l’étape 2 sous Windows

Depuis la racine du projet, dans un terminal où Conda est disponible. La création de l’environnement est nécessaire sur une installation neuve.

```powershell
conda env create -f environment.yml
conda activate finrag
python -m pip check
python -X utf8 -m scripts.ingest_documents --download
Copy-Item data/processed/ingestion_stats.json data/processed/first_ingestion.json
python -X utf8 -m scripts.ingest_documents
python -X utf8 -m scripts.search_documents "Quel était le taux de marge brute des services d’Apple en 2024 ?" --top-k 5
python -X utf8 -m scripts.validate_search --diagnose-misses
python -X utf8 -m pytest -q
```

Pour mesurer une première indexation tout en gardant la base livrée, exécutez `$env:FINRAG_VECTOR_DB_DIR = Join-Path $env:TEMP ('finrag-' + [guid]::NewGuid())` avant les commandes d’ingestion et de recherche. Ouvrez un nouveau terminal pour revenir au chemin par défaut.

Si Miniforge est installé dans `C:\ProgramData\miniforge3` et que `conda` est absent du PATH, l’exécutable est `C:\ProgramData\miniforge3\Scripts\conda.exe`. Il peut lancer chaque commande Python sans activer l’environnement, par exemple `& 'C:\ProgramData\miniforge3\Scripts\conda.exe' run --no-capture-output -n finrag python -X utf8 -m pytest -q`.

Le premier lancement télécharge le modèle E5 dans le cache Hugging Face. `--download` récupère les PDF absents et vérifie leur SHA-256. Pour un téléchargement manuel, ouvrez les liens du corpus et enregistrez chaque fichier sous le nom renseigné dans `data/raw/sources.json`. Les PDF déjà présents sont vérifiés à chaque ingestion.

Les variables de `.env.example` peuvent être reprises dans `.env`. Les valeurs initiales sont de 400 tokens par chunk, avec un chevauchement cible de 60 tokens, des lots de 16, quatre threads CPU et cinq résultats par recherche. Utilisez `--json` avec la commande de recherche pour obtenir le texte complet et les métadonnées dans un format exploitable par un autre script.

Pour ajouter un rapport, renseignez son entrée dans `data/raw/sources.json`. Calculez le SHA-256 du PDF avec `Get-FileHash -Algorithm SHA256 <chemin_du_pdf>` et reportez-le en minuscules dans le manifeste.

## Structure et fichiers à lire

```text
FinRAG/
├── data/
│   ├── raw/          # Manifeste et PDF d’origine
│   ├── processed/    # Mesures d’ingestion et résultats des recherches
│   └── vector_db/    # Index local persistant Qdrant
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── lexical_retrieval.py
│   ├── hybrid_retrieval.py
│   ├── reranker.py
│   ├── query_translation.py
│   ├── prompts.py
│   ├── llm.py
│   └── rag_pipeline.py
├── scripts/
│   ├── __init__.py
│   ├── ingest_documents.py
│   ├── search_documents.py
│   ├── validate_search.py
│   ├── ask.py
│   ├── validate_rag.py
│   └── compare_retrieval.py
├── tests/
│   ├── test_pipeline.py
│   ├── test_rag.py
│   ├── test_hybrid.py
│   └── test_reranker.py
├── requirements.txt
├── environment.yml
├── .env.example
├── .gitignore
├── Connaissances/
└── README.md
```

1. `src/ingestion.py` orchestre la lecture des rapports, le découpage, la vectorisation par lots et la collecte des mesures.
2. `src/document_loader.py` extrait le texte avec PyMuPDF page par page et retire les libellés courants reconnus en tête ou en pied de page. `src/chunking.py` privilégie les séparations entre paragraphes et compte les tokens avec le tokenizer E5. Chaque chunk appartient à une seule page, ce qui permet de citer directement le PDF.
3. `src/embeddings.py` ajoute `passage: ` aux chunks et `query: ` aux questions, y compris en français. Il contrôle la limite de 512 tokens après ajout du préfixe et des tokens spéciaux. Le modèle est chargé une fois par processus et produit des vecteurs normalisés de 384 dimensions.
4. `src/vector_store.py` vérifie la dimension et la distance cosinus de la collection `finrag_documents`. L’identifiant UUID dépend de la source, de la version du PDF, de la page, de la position et du texte du chunk. Une réindexation identique réutilise les identifiants et ne recalcule que les vecteurs manquants.
5. `src/retrieval.py` transforme une question en vecteur, interroge Qdrant et retourne les passages classés avec leur provenance. `scripts/validate_search.py` mesure les recherches et confronte leurs résultats aux preuves repérées dans les rapports.

## Corpus

| Rapport | Exercice | Pages PDF | Pages exploitables | Chunks | Nom local | Source officielle |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Alphabet Inc. · Form 10-K | 2024 | 99 | 99 | 281 | `alphabet-2024-10k.pdf` | [PDF](https://s206.q4cdn.com/479360582/files/doc_financials/2024/q4/goog-10-k-2024.pdf) · [Relations investisseurs](https://abc.xyz/investor/earnings/) |
| Amazon.com, Inc. · Annual Report | 2024 | 91 | 90 | 268 | `amazon-2024-annual-report.pdf` | [PDF](https://s2.q4cdn.com/299287126/files/doc_financials/2025/ar/Amazon-2024-Annual-Report.pdf) · [Relations investisseurs](https://ir.aboutamazon.com/annual-reports-proxies-and-shareholder-letters/default.aspx) |
| Apple Inc. · Form 10-K | 2024 | 121 | 121 | 321 | `apple-2024-10k.pdf` | [PDF](https://s2.q4cdn.com/470004039/files/doc_financials/2024/q4/c87043b9-5d89-4717-9f49-c4f9663d0061.pdf) · [Relations investisseurs](https://investor.apple.com/investor-relations/default.aspx) |
| **Total** | | **311** | **310** | **870** | | |

## Mesures d’indexation

Environnement `finrag` sous Windows, Conda **26.3.2**, Python **3.11.18** et processeur Intel Core i5-8300H avec quatre threads PyTorch.

| Bibliothèque | Version | Bibliothèque | Version |
| --- | --- | --- | --- |
| PyMuPDF | 1.26.7 | Qdrant Client | 1.16.2 |
| LangChain Text Splitters | 1.1.0 | NumPy | 2.2.6 |
| Sentence Transformers | 5.1.2 | python-dotenv | 1.2.1 |
| Transformers | 4.57.3 | pytest | 9.0.2 |
| PyTorch CPU | 2.9.1+cpu | Hugging Face Hub | 0.36.2 |
| Tokenizers | 0.22.2 | LangChain Core | 1.9.1 |

[Liste complète des paquets installés](../data/processed/installed_packages.txt)

- **Taille des 870 chunks en tokens E5** · minimum 1, moyenne 287,81, médiane 320, maximum 400. L’ingestion vérifie aussi chaque entrée complète par rapport à la limite de 512 tokens.
- **Index local** · collection `finrag_documents`, 870 vecteurs normalisés de 384 dimensions, distance cosinus. La révision E5 est fixée dans `src/config.py`. [Fiche du modèle](https://huggingface.co/intfloat/multilingual-e5-small)
- **Construction de l’index livré** · 174,15 s au total, dont 3,02 s pour charger E5 depuis le cache, 12,73 s pour extraire et découper le texte, et 158,35 s pour vectoriser et écrire dans Qdrant. Les PDF étaient déjà sur disque. Le premier essai a pris 220,77 s, dont 26,97 s pour télécharger et charger le modèle.
- **Réindexation et persistance** · 15,57 s, 870 vecteurs avant et après, zéro insertion. Une nouvelle invocation de la CLI a retrouvé le passage sur la marge brute des services d’Apple après réouverture de la base. [Construction](../data/processed/first_ingestion.json) · [Réindexation](../data/processed/ingestion_stats.json)

## Tests

`python -X utf8 -m pytest -q` a réussi **9 tests en 19,86 s**. Ils couvrent le téléchargement et la vérification SHA-256, la préservation des valeurs financières, la détection des pages sans texte, le retrait des libellés récurrents, les limites et les identifiants de chunks, les embeddings E5, la persistance Qdrant, la réindexation et la recherche. `python -m pip check` n’a trouvé aucun conflit de dépendances.

Après réouverture de la base livrée, un contrôle des 870 entrées a vérifié l’unicité des identifiants, les métadonnées de citation, la dimension et la normalisation de chaque vecteur. L’entrée E5 la plus longue contenait **404 tokens**, préfixe et tokens spéciaux compris.

## Validation de la recherche

Les cinq questions et leurs reformulations ont été recherchées dans l’ensemble du corpus. Une occurrence est validée lorsqu’elle contient la preuve attendue dans un passage du bon rapport et de la bonne page PDF. Avec `--diagnose-misses`, le script retrouve aussi le rang du premier passage probant au-delà des cinq premiers résultats.

**7 formulations sur 10** retrouvent le passage attendu dans le top 5, dont **4 questions originales sur 5** et **3 reformulations sur 5**. Les autres passages sont aux rangs 6, 7 et 13. Avant le nettoyage des en-têtes et pieds de page, le même essai donnait 5 sur 10. [Mesures avant nettoyage](../data/processed/baseline/search_validation.json)

| Question financière | Question originale · rang et score | Reformulation · rang et score | Passage probant et source |
| --- | --- | --- | --- |
| Ventes nettes des services Apple en 2024 | 1 · 0,8436 | 2 · 0,8416 | « Services (1) 96,169 » en millions USD. [Apple, p. 26](https://s2.q4cdn.com/470004039/files/doc_financials/2024/q4/c87043b9-5d89-4717-9f49-c4f9663d0061.pdf#page=26) |
| Taux de marge brute des services Apple en 2024 | 1 · 0,8312 | 13 · 0,8194 | « Services 73.9 % ». [Apple, p. 27](https://s2.q4cdn.com/470004039/files/doc_financials/2024/q4/c87043b9-5d89-4717-9f49-c4f9663d0061.pdf#page=27) |
| Croissance annuelle des ventes d’AWS en 2024 | 1 · 0,8654 | 6 · 0,8399 | « AWS revenue increased 19% YoY ». [Amazon, p. 2](https://s2.q4cdn.com/299287126/files/doc_financials/2025/ar/Amazon-2024-Annual-Report.pdf#page=2) |
| Marge opérationnelle d’Amazon en 2024 | 1 · 0,8440 | 1 · 0,8513 | « an operating margin of 10.8% ». [Amazon, p. 2](https://s2.q4cdn.com/299287126/files/doc_financials/2025/ar/Amazon-2024-Annual-Report.pdf#page=2) |
| Montant des rachats d’actions d’Alphabet en 2024 | 7 · 0,8192 | 3 · 0,8279 | « 379 million shares for $62.0 billion ». [Alphabet, p. 44](https://s206.q4cdn.com/479360582/files/doc_financials/2024/q4/goog-10-k-2024.pdf#page=44) |

La médiane est de **27,2 ms** sur les dix requêtes top 5 avec le modèle et l’index ouverts, avec un minimum de 23,6 ms et un maximum de 49,6 ms. L’ouverture de Qdrant et le chargement d’E5 depuis le cache ont pris **2,84 s** dans cet essai.

Le fichier [`search_validation.json`](../data/processed/search_validation.json) contient les dix formulations exactes, le temps de chaque requête, les cinq premiers passages complets avec leurs scores et leurs sources, ainsi que le passage trouvé par le diagnostic lorsqu’il est hors du top 5.

## Limites

- L’extraction couvre le texte natif. Le pipeline journalise les pages qui contiennent moins de 12 caractères alphanumériques après nettoyage. La page PDF 91 du rapport Amazon est la seule page écartée dans ce corpus.
- Les tableaux sont stockés sous forme de texte. L’ordre de lecture peut être imparfait quand le PDF utilise plusieurs colonnes, des notes de bas de page ou un tableau sur plusieurs pages. Vérifiez les en-têtes, la période et les unités sur la page citée lorsque vous relevez un chiffre.
- Le chevauchement dépend des séparateurs disponibles. Les numéros correspondent aux pages du fichier PDF, à partir de 1.
- Qdrant local ouvre une seule instance à la fois par répertoire de stockage. Si le découpage change, les anciens points restent en base. Une nouvelle collection permet de comparer deux configurations sur des index distincts.
- Le test couvre trois rapports anglophones d’un même exercice. Les scores cosinus servent au classement et ne mesurent pas une probabilité que le passage réponde à la question.
