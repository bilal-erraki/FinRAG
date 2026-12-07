# FinRAG

FinRAG est un assistant local qui répond à des questions financières sur les rapports 2024 d’Apple, d’Amazon et d’Alphabet. Chaque réponse peut être vérifiée dans le PDF officiel, à la page indiquée.

Le principal enjeu est de retrouver les bons chiffres, unités et exercices dans des rapports longs. Une question de comparaison ou de calcul peut exiger plusieurs passages. FinRAG combine recherche sémantique et recherche par mots-clés pour réunir ces preuves avant de générer la réponse.

## Démarrage

Prérequis · Windows, Conda, Python 3.11 et une clé Gemini pour l’Assistant. La recherche et le reranking fonctionnent sur CPU. Évaluation et Documents se consultent sans clé.

Créez l’environnement depuis la racine du dépôt.

```powershell
conda env create -f environment.yml
conda activate finrag
```

Dans un environnement `finrag` existant, installez les versions du projet avec `python -m pip install -r requirements.txt`.

Pour une nouvelle copie, créez `.env` si nécessaire, renseignez `GEMINI_API_KEY`, puis téléchargez et indexez les rapports. L’ingestion valide leur SHA-256. Le premier chargement des modèles alimente le cache Hugging Face.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -X utf8 -m scripts.ingest_documents --download
```

Une installation dont l’index est déjà présent peut lancer directement l’application.

```powershell
conda activate finrag
python -m streamlit run app.py
```

Ouvrez [l’application sur localhost](http://127.0.0.1:8501).

## Interface

- **Assistant** · Questions libres, exemples, historique de session, choix Baseline, Hybrid ou Advanced, traduction BM25 et Top-K. Les citations, passages, scores, durées et tokens sont consultables par réponse. Les erreurs Gemini, citations invalides et refus sont distingués.
- **Évaluation** · Graphiques interactifs des cinq configurations, résultats par langue et catégorie, RAGAS, latence et coûts. La page lit les rapports locaux ou les agrégats publiables sans appel Gemini.
- **Documents** · Les trois rapports officiels, 311 pages dont 310 exploitables et 870 passages indexés.

Les formulations clairement anglaises passent directement à BM25. L’option de traduction concerne les stratégies hybrides. Chaque question est traitée indépendamment.

![Assistant FinRAG avec une réponse Gemini et une citation](assets/screenshots/assistant.png)

[Évaluation](assets/screenshots/evaluation.png) · [Documents](assets/screenshots/documents.png) · [Assistant sur mobile](assets/screenshots/assistant-mobile.png)

## Architecture

```mermaid
flowchart LR
    PDF[PDF officiels] --> Extract[PyMuPDF et découpage par page]
    Extract --> E5[E5 multilingue]
    E5 --> Qdrant[(Qdrant local)]
    Extract --> BM25[BM25]
    Q[Question] --> Vector[Recherche vectorielle]
    Qdrant --> Vector
    Q --> Trans[Traduction anglaise optionnelle]
    Trans --> BM25
    Vector --> RRF[Fusion RRF]
    BM25 --> RRF
    RRF --> Cross[Cross-Encoder facultatif]
    RRF --> Top[Top-K et contexte]
    Cross --> Top
    Vector --> Top
    Top --> Gemini[Gemini 3.5 Flash-Lite]
    Gemini --> Check[Validation des citations]
    Check --> App[Réponse et pages PDF]
```

**Technologies** · Python, Streamlit, Plotly, PyMuPDF, Sentence Transformers et PyTorch CPU, Qdrant, BM25Okapi, Gemini et RAGAS.

## Résultats expérimentaux

| Configuration | Hit@5 | MRR@5 | Preuves complètes @5 | Réponses correctes / 40 | Recherche médiane |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 37,5 % | 0,256 | 37,5 % | 19 | 34 ms |
| Hybrid | 42,5 % | 0,276 | 35,0 % | 18 | 39 ms |
| **Hybrid + traduction** | **65,0 %** | 0,400 | **55,0 %** | **27** | **39 ms** |
| Advanced | 57,5 % | 0,400 | 47,5 % | 20 | 3,58 s |
| Advanced + traduction | 65,0 % | **0,430** | 50,0 % | 22 | 3,67 s |

**Choix par défaut.** Hybrid + traduction retrouve toutes les preuves sur 22 questions et répond correctement à 27 questions répondables. Pour les questions françaises, la traduction fait passer l’architecture Hybrid de 7 à 16 réponses correctes sur 20. La recherche médiane de 39 ms correspond au cache de traduction chaud. À froid, la traduction prend 0,908 s en médiane.

Chaque configuration a correctement refusé les 10 questions hors corpus. Hybrid + traduction compte encore 11 refus injustifiés et 2 réponses incorrectes acceptées parmi les 40 questions répondables. RAGAS porte sur huit questions stratifiées. Pour Hybrid + traduction, Context Recall vaut 0,833 sur six cas et Faithfulness vaut 1,000 sur cinq réponses livrées.

[Rapport complet et graphiques](data/processed/evaluation_report.md) · [CSV](data/processed/final_comparison.csv) · [Méthode du benchmark](data/evaluation/README.md) · [Expériences et commandes détaillées](docs/experiences.md)

## Structure

```text
app.py                 Entrée Streamlit et navigation
ui/                    Assistant, service RAG, évaluation et documents
assets/                Styles et captures de l’application
.streamlit/            Thème et configuration du serveur local
src/                   Indexation, recherche, génération et métriques
scripts/               CLI d’ingestion, recherche et évaluation
data/raw/sources.json  Manifeste des PDF officiels et empreintes
data/processed/        Statistiques et résultats agrégés publiables
data/evaluation/       Protocole, empreinte et sélection RAGAS
docs/experiences.md    Résultats détaillés des étapes précédentes
tests/                 Tests du pipeline et de l’interface
```

## Vérifications et commandes CLI

Pour lancer tous les tests dans une nouvelle copie, reconstruisez le benchmark local après l’ingestion avec `python -X utf8 -m scripts.build_benchmark`. Le script vérifie les preuves dans les rapports et retrouve l’empreinte figée.

```powershell
python -X utf8 -m scripts.ask "Quel était le bénéfice net d’Apple en 2024 ?" --strategy hybrid --translate-bm25
python -X utf8 -m pytest -q
python -m pip check
```

Depuis l’espace de travail des expériences, `python -X utf8 -m ui.metrics` réexporte les agrégats du tableau de bord à partir des JSON existants.

## Limites et perspectives

- Le benchmark couvre trois entreprises et un exercice. Un corpus élargi permettrait de mesurer la généralisation et les comparaisons entre exercices.
- Gemini sert à la génération et au jugement RAGAS. Un juge indépendant et davantage de cas communs renforceraient la comparaison.
- Qdrant local verrouille son dossier. Streamlit sérialise la recherche entre ses sessions et ferme le client avant la génération. Exécutez les commandes CLI après les recherches actives. Un déploiement multiprocessus nécessiterait un serveur Qdrant.
- Les questions et les passages nécessaires à la génération sont envoyés à Gemini. L’historique de l’interface reste dans la session et les traductions sont conservées dans le cache SQLite local.

## Publication du dépôt

Le dépôt publiable contient le manifeste de téléchargement, les agrégats et les scripts de reproduction. Les PDF, l’index, les caches et les sorties contenant des extraits sont des fichiers locaux. Les rapports sont accessibles publiquement, et aucune licence de redistribution des copies hébergées par les émetteurs n’a été identifiée pour ce projet. [Apple](https://investor.apple.com/investor-relations/default.aspx) · [Amazon](https://ir.aboutamazon.com/annual-reports-proxies-and-shareholder-letters/default.aspx) · [Alphabet](https://abc.xyz/investor/earnings/) · [Accès public EDGAR](https://www.sec.gov/search-filings)

Après création d’un dépôt GitHub vide et accord de publication, adaptez `VOTRE_COMPTE`.

```powershell
git status --short
git commit -m "Finaliser FinRAG et son interface Streamlit"
git remote add origin https://github.com/VOTRE_COMPTE/FinRAG.git
git push -u origin main
```
