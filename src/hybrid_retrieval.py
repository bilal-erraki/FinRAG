from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from time import perf_counter

from .config import Settings
from .embeddings import E5Embedder, get_embedder
from .lexical_retrieval import LexicalIndex, LexicalMatch, get_lexical_index
from .query_translation import QueryTranslator, Translation
from .reranker import Reranker, get_reranker
from .retrieval import SearchHit, search_index
from .vector_store import VectorStore, open_store


RAG_STRATEGIES = ("vector", "hybrid", "advanced")


@dataclass(frozen=True)
class RankedHit:
    hit: SearchHit
    vector_score: float | None = None
    vector_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    hybrid_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rerank_input_tokens: int | None = None
    rerank_truncated: bool | None = None

    def as_dict(self) -> dict:
        data = asdict(self)
        hit = data.pop("hit")
        return {**hit, "citation_url": self.hit.citation_url, **data}


@dataclass(frozen=True)
class RetrievalRun:
    ranked: list[RankedHit]
    candidates: list[RankedHit]
    seconds: dict[str, float]
    translation: Translation | None = None
    lexical_matches: int | None = None
    truncated_pairs: int = 0


def fuse_rankings(vector: list[SearchHit], lexical: list[LexicalMatch], constant: int = 60) -> list[RankedHit]:
    if constant < 1:
        raise ValueError("La constante RRF doit être positive.")
    by_id = {}
    for hit in vector:
        if hit.chunk_id not in by_id:
            by_id[hit.chunk_id] = RankedHit(hit, vector_score=hit.score, vector_rank=len(by_id) + 1)
    for match in lexical:
        entry = by_id.get(match.hit.chunk_id, RankedHit(match.hit))
        if entry.bm25_rank is None:
            by_id[match.hit.chunk_id] = replace(entry, bm25_score=match.score, bm25_rank=match.rank)
    fused = [replace(entry, rrf_score=sum(1 / (constant + rank) for rank in (entry.vector_rank, entry.bm25_rank)
                                          if rank is not None)) for entry in by_id.values()]
    fused.sort(key=lambda item: (-item.rrf_score, min(rank for rank in (item.vector_rank, item.bm25_rank)
                                                    if rank is not None), item.hit.chunk_id))
    return [replace(entry, hybrid_rank=rank) for rank, entry in enumerate(fused, 1)]


def rerank_candidates(question: str, candidates: list[RankedHit], reranker: Reranker, batch_size: int) -> list[RankedHit]:
    scored = reranker.score(question, [item.hit for item in candidates], batch_size)
    ranked = [replace(item, rerank_score=score.score, rerank_input_tokens=score.input_tokens,
                      rerank_truncated=score.truncated) for item, score in zip(candidates, scored, strict=True)]
    ranked.sort(key=lambda item: -item.rerank_score)
    return [replace(item, rerank_rank=rank) for rank, item in enumerate(ranked, 1)]


class Retriever:
    def __init__(self, settings: Settings, store: VectorStore, embedder: E5Embedder,
                 lexical: LexicalIndex | None = None, reranker: Reranker | None = None,
                 translator: QueryTranslator | None = None) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.lexical = lexical
        self.reranker = reranker
        self.translator = translator

    def search(self, question: str, top_k: int, strategy: str = "vector", translate: bool = False) -> RetrievalRun:
        if strategy not in (*RAG_STRATEGIES, "bm25"):
            raise ValueError("Stratégie de recherche inconnue.")
        question = question.strip()
        if not question or top_k < 1:
            raise ValueError("Indiquez une question et un top_k positif.")
        if strategy == "vector" and translate:
            raise ValueError("La traduction s’applique uniquement à BM25.")
        if strategy == "advanced" and top_k > self.settings.rerank_candidates:
            raise ValueError("top_k dépasse FINRAG_RERANK_CANDIDATES.")

        started = perf_counter()
        seconds = {}
        vector = []
        if strategy != "bm25":
            limit = top_k if strategy == "vector" else self.settings.vector_candidates
            vector = search_index(question, limit, self.store, self.embedder)
            seconds["vector"] = perf_counter() - started
        if strategy == "vector":
            ranked = [RankedHit(hit, vector_score=hit.score, vector_rank=rank) for rank, hit in enumerate(vector, 1)]
            return RetrievalRun(ranked, ranked, {**seconds, "total": perf_counter() - started})

        if self.lexical is None:
            raise RuntimeError("L’index BM25 n’est pas chargé.")
        translation = None
        if translate:
            if self.translator is None:
                raise RuntimeError("Le cache de traduction n’est pas configuré.")
            translation = self.translator.translate(question)
            seconds["translation"] = translation.seconds
        lexical_query = (translation.text or question) if translation is not None else question
        stage = perf_counter()
        limit = top_k if strategy == "bm25" else self.settings.bm25_candidates
        matches = self.lexical.search(lexical_query, limit)
        seconds["bm25"] = perf_counter() - stage
        truncated_count = 0
        if strategy == "bm25":
            ranked = candidates = [RankedHit(match.hit, bm25_score=match.score, bm25_rank=match.rank) for match in matches]
        else:
            stage = perf_counter()
            fused = fuse_rankings(vector, matches, self.settings.rrf_constant)
            seconds["rrf"] = perf_counter() - stage
            candidates = fused if strategy == "hybrid" else fused[:self.settings.rerank_candidates]
            ranked = candidates
            if strategy == "advanced":
                if self.reranker is None:
                    raise RuntimeError("Le Cross-Encoder n’est pas chargé.")
                stage = perf_counter()
                ranked = rerank_candidates(question, candidates, self.reranker, self.settings.rerank_batch_size)
                seconds["reranking"] = perf_counter() - stage
                truncated_count = sum(bool(item.rerank_truncated) for item in ranked)
        seconds["total"] = perf_counter() - started
        return RetrievalRun(ranked[:top_k], candidates, seconds, translation, len(matches), truncated_count)


@contextmanager
def open_retriever(settings: Settings, strategy: str, translator: QueryTranslator | None = None) -> Iterator[tuple[Retriever, dict]]:
    start = stage = perf_counter()
    loads = {}
    lexical = reranker = None
    if strategy != "vector":
        lexical = get_lexical_index(settings.vector_db_dir.resolve(), settings.collection)
        loads["bm25"] = perf_counter() - stage
    stage = perf_counter()
    with open_store(settings) as store:
        loads["qdrant"] = perf_counter() - stage
        stage = perf_counter()
        embedder = get_embedder(settings.device, settings.cpu_threads)
        loads["e5"] = perf_counter() - stage
        if strategy == "advanced":
            stage = perf_counter()
            reranker = get_reranker(settings.rerank_max_length, settings.cpu_threads)
            loads["reranker"] = perf_counter() - stage
        loads["total"] = perf_counter() - start
        yield Retriever(settings, store, embedder, lexical, reranker, translator), loads
