from dataclasses import dataclass

from .config import Settings
from .embeddings import E5Embedder, get_embedder
from .vector_store import VectorStore, open_store


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float | None
    text: str
    document: str
    page: int
    company: str
    year: int
    source_url: str
    publisher_url: str
    filename: str
    sha256: str
    chunk_index: int
    token_count: int

    @property
    def citation_url(self) -> str:
        return f"{self.source_url}#page={self.page}"


def search_index(question: str, top_k: int, store: VectorStore, embedder: E5Embedder) -> list[SearchHit]:
    if top_k < 1:
        raise ValueError("top_k doit être positif.")
    vector = embedder.embed_query(question)
    return [
        SearchHit(chunk_id=str(point.id), score=point.score, **point.payload)
        for point in store.query(vector, top_k)
    ]


def search_documents(question: str, top_k: int | None = None, *, settings: Settings | None = None) -> list[SearchHit]:
    settings = settings or Settings.from_env()
    with open_store(settings) as store:
        embedder = get_embedder(settings.device, settings.cpu_threads)
        return search_index(question, settings.top_k if top_k is None else top_k, store, embedder)
