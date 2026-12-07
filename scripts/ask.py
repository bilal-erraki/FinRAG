import argparse
from dataclasses import asdict
import json

from src.config import Settings
from src.hybrid_retrieval import RAG_STRATEGIES, open_retriever
from src.llm import GeminiClient, GeminiSettings
from src.query_translation import QueryTranslator
from src.rag_pipeline import RagPipeline


MESSAGES = {
    "missing_api_key": "Renseignez GEMINI_API_KEY dans le fichier .env.",
    "authentication": "Vérifiez la clé GEMINI_API_KEY et l’accès au projet Gemini.",
    "quota": "Vérifiez les quotas, les limites de débit et la facturation du projet Gemini.",
    "model_unavailable": "Vérifiez le modèle GEMINI_MODEL et sa disponibilité pour votre projet.",
    "timeout": "Le délai d’attente de Gemini est dépassé.",
    "unavailable": "L’API Gemini est momentanément inaccessible.",
    "api_request": "L’API Gemini a rejeté la requête.",
    "empty_response": "Gemini a renvoyé une réponse vide.",
    "invalid_response": "Gemini a renvoyé une réponse structurée illisible.",
    "invalid_citations": "Les citations produites ne correspondent pas aux passages fournis.",
    "no_passages": "La recherche n’a trouvé aucun passage.",
    "context_budget": "Le passage le mieux classé dépasse le budget de contexte.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose une question à FinRAG et retrouve les pages citées.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, help="Nombre de passages finaux.")
    parser.add_argument("--strategy", choices=RAG_STRATEGIES, default="vector")
    parser.add_argument("--translate-bm25", action="store_true", help="Traduit la question en anglais pour BM25.")
    parser.add_argument("--json", action="store_true", help="Affiche la réponse et ses mesures en JSON.")
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
        with GeminiClient(GeminiSettings.from_env()) as llm:
            translator = None
            if args.translate_bm25:
                if args.strategy == "vector":
                    raise ValueError("--translate-bm25 s’applique à hybrid et advanced.")
                translator = QueryTranslator(settings.processed_dir / "bm25_translations.sqlite", llm.model,
                                             llm.translate_question)
            with open_retriever(settings, args.strategy, translator) as (retriever, setup):
                ranking = None

                def retrieve(question: str, limit: int):
                    nonlocal ranking
                    ranking = retriever.search(question, limit, args.strategy, args.translate_bm25)
                    return [entry.hit for entry in ranking.ranked]

                pipeline = RagPipeline(retrieve=retrieve, generate=llm.generate, model=llm.model, top_k=settings.top_k)
                result = pipeline.ask(args.question, args.top_k)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Erreur FinRAG : {error}\n")

    if args.json:
        data = result.as_dict()
        data.update(strategy=args.strategy, setup_seconds=setup, retrieval_components_seconds=ranking.seconds,
                    ranking=[entry.as_dict() for entry in ranking.ranked], truncated_pairs=ranking.truncated_pairs,
                    translation=asdict(ranking.translation) if ranking.translation else None)
        print(json.dumps(data, ensure_ascii=True, indent=2))
    else:
        print(result.answer or MESSAGES.get(result.error_code, "Aucune réponse disponible."))
        if result.citations:
            print("\nSources citées")
            for citation in result.citations:
                score = f"cosinus {citation.score:.4f}" if citation.score is not None else "candidat BM25"
                print(f"[{citation.id}] {citation.document}, page PDF {citation.page} | "
                      f"{score} | {citation.url}")
        if ranking.ranked:
            print("\nScores des passages récupérés")
            for passage, entry in zip(result.retrieved_passages, ranking.ranked, strict=True):
                scores = " · ".join(f"{name} {value:.4f}" for name, value in (
                    ("cosinus", entry.vector_score), ("BM25", entry.bm25_score),
                    ("RRF", entry.rrf_score), ("Cross-Encoder", entry.rerank_score),
                ) if value is not None)
                print(f"{passage.citation_id or 'hors contexte'} · {scores}")
        if ranking.translation and ranking.translation.error_code:
            print(f"Traduction indisponible ({ranking.translation.error_code}), BM25 a utilisé la question originale.")
        if ranking.truncated_pairs:
            print(f"Cross-Encoder · {ranking.truncated_pairs} couples tronqués.")
        generation = f"{result.generation_seconds:.3f} s" if result.generation_seconds is not None else "non lancée"
        print(f"{result.model_version or result.model} | recherche {result.retrieval_seconds:.3f} s | "
              f"génération {generation} | total {result.total_seconds:.3f} s")
        if result.token_usage:
            print(f"Tokens déclarés par Gemini · {result.token_usage}")
    if result.status not in {"answered", "insufficient_evidence"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
