from __future__ import annotations

from dataclasses import dataclass
import re
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

import streamlit as st

from src.config import Settings
from src.llm import GeminiClient, GeminiSettings
from src.query_translation import QueryTranslator

if TYPE_CHECKING:
    from src.hybrid_retrieval import RetrievalRun
    from src.rag_pipeline import RagResult


ARCHITECTURES = {"vector": "Baseline", "hybrid": "Hybrid", "advanced": "Advanced"}
ENGLISH_QUESTION = re.compile(
    r"^\s*(?:(?:what|which|when|where|who|how|why|calculate|compute|show|give|provide|did|does|was|were|is|are)\b"
    r"|compare\s+(?:the\b|[^\n]*\band\b))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Exchange:
    question: str
    strategy: str
    top_k: int
    translate: bool
    seconds: float
    result: RagResult | None = None
    ranking: RetrievalRun | None = None
    setup_seconds: float | None = None
    translation_skipped: bool = False
    error_code: str | None = None


@st.cache_resource
def retrieval_lock() -> Lock:
    """Sérialise l’ouverture de Qdrant et l’accès CPU dans ce processus."""
    return Lock()


def ask(question: str, strategy: str, top_k: int, translate: bool) -> Exchange:
    started = perf_counter()
    ranking = None
    setup_seconds = None
    translated = translate and strategy != "vector"
    skipped = translated and bool(ENGLISH_QUESTION.match(question))

    def complete(result: RagResult | None = None, error_code: str | None = None) -> Exchange:
        return Exchange(question, strategy, top_k, translated, perf_counter() - started,
                        result, ranking, setup_seconds, skipped, error_code)

    try:
        settings, gemini = Settings.from_env(), GeminiSettings.from_env()
        if not gemini.api_key:
            return complete(error_code="missing_api_key")
        if not (settings.vector_db_dir / "meta.json").is_file():
            return complete(error_code="index_missing")

        from src.hybrid_retrieval import open_retriever
        from src.rag_pipeline import RagPipeline

        with GeminiClient(gemini) as llm:
            translator = None
            if translated and not skipped:
                translator = QueryTranslator(settings.processed_dir / "bm25_translations.sqlite",
                                             llm.model, llm.translate_question)

            def retrieve(text: str, limit: int):
                nonlocal ranking, setup_seconds
                with retrieval_lock():
                    with open_retriever(settings, strategy, translator) as (retriever, setup):
                        setup_seconds = setup["total"]
                        ranking = retriever.search(text, limit, strategy, translator is not None)
                return [entry.hit for entry in ranking.ranked]

            pipeline = RagPipeline(retrieve=retrieve, generate=llm.generate, model=llm.model, top_k=top_k)
            result = pipeline.ask(question)
    except RuntimeError as error:
        code = "index_busy" if "already accessed" in str(error).casefold() else "technical_error"
        return complete(error_code=code)
    except Exception:
        # Les erreurs brutes des dépendances peuvent contenir des détails de requête.
        return complete(error_code="technical_error")
    return complete(result)
