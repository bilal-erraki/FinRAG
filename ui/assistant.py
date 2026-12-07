import streamlit as st

from src.config import Settings
from src.llm import GeminiSettings
from ui import service
from ui.service import ARCHITECTURES, Exchange
from ui.style import banner


EXAMPLES = (
    "Quel était le bénéfice net d’Apple en 2024 ?",
    "Quel était le chiffre d’affaires d’Amazon en 2024 ?",
    "Quel était le résultat opérationnel d’Alphabet en 2024 ?",
)
ERRORS = {
    "missing_api_key": "Clé Gemini manquante. Renseignez GEMINI_API_KEY dans le fichier local .env.",
    "authentication": "Gemini a rejeté l’authentification. Vérifiez GEMINI_API_KEY et les droits du projet.",
    "quota": "Le quota Gemini est atteint. Réessayez après le renouvellement de la limite de débit.",
    "model_unavailable": "Le modèle Gemini est indisponible pour ce projet. Vérifiez GEMINI_MODEL.",
    "timeout": "Gemini a dépassé le délai de réponse. Vous pouvez envoyer de nouveau la question.",
    "unavailable": "Gemini est temporairement inaccessible.",
    "api_request": "Gemini a rejeté la requête.",
    "empty_response": "Gemini a renvoyé une réponse vide.",
    "invalid_response": "La réponse structurée de Gemini est illisible.",
    "invalid_citations": "Les citations de Gemini sont invalides. Les passages récupérés restent consultables.",
    "index_missing": "Index Qdrant absent. Lancez l’ingestion locale depuis le terminal.",
    "index_busy": "L’index Qdrant est ouvert par un autre processus. Fermez la commande concurrente, puis réessayez.",
    "technical_error": "Une erreur technique a interrompu la requête. Vérifiez l’index et l’environnement FinRAG.",
}
TOKEN_LABELS = {
    "prompt_token_count": "Entrée",
    "candidates_token_count": "Sortie",
    "thoughts_token_count": "Raisonnement",
    "cached_content_token_count": "Entrée en cache",
    "total_token_count": "Total",
}


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    return (f"{seconds * 1000:.1f} ms" if seconds < 1 else f"{seconds:.2f} s").replace(".", ",")


def show_tokens(usage: dict[str, int], label: str) -> None:
    tokens = " · ".join(f"{TOKEN_LABELS.get(key, key)} {value:,}".replace(",", " ") for key, value in usage.items())
    st.caption(f"Tokens {label} · {tokens}")


def show_timings(exchange: Exchange) -> None:
    ranking, result = exchange.ranking, exchange.result
    times = ranking.seconds if ranking else {}
    search = sum(times.get(stage, 0.0) for stage in ("vector", "bm25", "rrf")) if ranking else None
    with st.expander("Temps et tokens"):
        st.table([{"Étape": name, "Durée": duration(value)} for name, value in (
            ("Traduction BM25", times.get("translation")), ("Recherche et fusion", search),
            ("Reranking", times.get("reranking")), ("Génération Gemini", result.generation_seconds if result else None),
            ("Préparation des ressources", exchange.setup_seconds), ("Total de la requête", exchange.seconds),
        )])
        if ranking and ranking.translation:
            translation = ranking.translation
            status = "cache local" if translation.cache_hit else "nouvel appel Gemini"
            if translation.error_code:
                status = "question originale utilisée"
            st.caption(f"Traduction BM25 · {status}")
            if translation.token_usage and not translation.cache_hit:
                show_tokens(translation.token_usage, "de traduction")
        if exchange.translation_skipped:
            st.caption("Question anglaise transmise directement à BM25.")
        if result:
            st.caption(f"Modèle · {result.model_version or result.model}")
            if result.token_usage:
                show_tokens(result.token_usage, "de génération")


def show_sources(exchange: Exchange) -> None:
    result, ranking = exchange.result, exchange.ranking
    if result and result.citations:
        st.markdown("**Sources citées**")
        for citation in result.citations:
            st.markdown(f"**[{citation.id}]** {citation.company} · {citation.document} · {citation.year} · "
                        f"[Page PDF {citation.page}]({citation.url})")
    if ranking and ranking.ranked:
        with st.expander(f"Passages récupérés ({len(ranking.ranked)})"):
            by_chunk = {item.hit.chunk_id: item.citation_id for item in result.retrieved_passages} if result else {}
            for position, item in enumerate(ranking.ranked, 1):
                hit = item.hit
                source_id = by_chunk.get(hit.chunk_id)
                with st.expander(f"{position}. {hit.company} · page PDF {hit.page} · {source_id or 'hors contexte'}"):
                    st.markdown(f"{hit.document} · {hit.year} · [PDF officiel, page {hit.page}]({hit.citation_url})")
                    scores = " · ".join(f"{label} {score:.4f}" for label, score in (
                        ("Similarité cosinus", item.vector_score), ("Score BM25", item.bm25_score),
                        ("Score RRF", item.rrf_score), ("Score brut du Cross-Encoder", item.rerank_score),
                    ) if score is not None)
                    st.caption(scores)
                    if item.rerank_truncated:
                        st.caption("Paire question-passage tronquée pour le Cross-Encoder.")
                    st.text(hit.text)


def show_exchange(exchange: Exchange) -> None:
    with st.chat_message("user"):
        st.text(exchange.question)
    with st.chat_message("assistant"):
        mode = " · traduction BM25" if exchange.translate else ""
        st.caption(f"{ARCHITECTURES[exchange.strategy]}{mode} · Top-{exchange.top_k}")
        result = exchange.result
        code = exchange.error_code or (result.error_code if result else None)
        if result and result.status == "answered":
            st.markdown(result.answer)
        elif result and result.status == "insufficient_evidence":
            explanations = {"no_passages": "La recherche n’a retrouvé aucun passage.",
                            "context_budget": "Les passages dépassent le budget de contexte."}
            st.warning(result.answer or explanations.get(code, "Le contexte ne suffit pas à répondre à cette question."))
        else:
            st.error(ERRORS.get(code, ERRORS["technical_error"]))
        if exchange.ranking and exchange.ranking.translation and exchange.ranking.translation.error_code:
            st.info("La traduction est indisponible. BM25 a utilisé la question originale.")
        show_sources(exchange)
        show_timings(exchange)


def render() -> None:
    banner("Assistant financier", "Interrogez les rapports 2024 d’Apple, d’Amazon et d’Alphabet, puis ouvrez les pages qui étayent la réponse.")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("strategy", "hybrid")
    st.session_state.setdefault("bm25_translation", True)
    st.session_state.setdefault("top_k", 5)
    with st.sidebar:
        st.subheader("Configuration")
        strategy = st.selectbox("Architecture", ARCHITECTURES, format_func=ARCHITECTURES.get, key="strategy")
        translate = st.toggle("Traduction anglaise pour BM25", key="bm25_translation", disabled=strategy == "vector",
                              help="S’applique à Hybrid et Advanced. La recherche vectorielle conserve la question originale.")
        try:
            limit = Settings.from_env().rerank_candidates if strategy == "advanced" else 20
        except ValueError:
            limit = 20
        if st.session_state.top_k > limit:
            st.session_state.top_k = limit
        top_k = st.number_input("Passages finaux (Top-K)", min_value=1, max_value=limit, key="top_k", step=1)
        if st.button("Effacer la conversation", icon=":material/delete_outline:", width="stretch"):
            st.session_state.history.clear()
        if not GeminiSettings.from_env().api_key:
            st.warning(ERRORS["missing_api_key"])
    st.caption("Chaque question est traitée indépendamment. L’historique reste dans cette session.")
    for exchange in st.session_state.history:
        show_exchange(exchange)

    example = None
    if not st.session_state.history:
        st.subheader("Questions à essayer")
        for column, question in zip(st.columns(3), EXAMPLES, strict=True):
            if column.button(question, width="stretch"):
                example = question

    question = (st.chat_input("Votre question sur les rapports financiers", max_chars=1200) or example or "").strip()
    if question:
        with st.spinner("Recherche des preuves et préparation de la réponse…"):
            exchange = service.ask(question, strategy, top_k, translate)
        st.session_state.history.append(exchange)
        st.rerun()


if __name__ == "__main__":
    render()
