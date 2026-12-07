from dataclasses import asdict, dataclass
import json
from uuid import NAMESPACE_URL, uuid5

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import PASSAGE_PREFIX, Settings
from .document_loader import DocumentPage, SourceDocument
from .embeddings import E5Embedder


@dataclass(frozen=True)
class Chunk:
    id: str
    source: SourceDocument
    page: int
    chunk_index: int
    text: str
    token_count: int

    def payload(self) -> dict:
        return {
            **asdict(self.source),
            "page": self.page,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "token_count": self.token_count,
        }


class PageChunker:
    def __init__(self, settings: Settings, embedder: E5Embedder) -> None:
        self.embedder = embedder
        self.chunk_size = settings.chunk_size
        overhead = embedder.token_count(PASSAGE_PREFIX, special_tokens=True)
        if self.chunk_size > embedder.max_seq_length - overhead:
            raise ValueError(f"Chunk size maximal avec le préfixe E5 : {embedder.max_seq_length - overhead}.")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=embedder.token_count,
            separators=["\n\n", "\n", " ", ""],
        )

    def split(self, page: DocumentPage) -> list[Chunk]:
        chunks = []
        for text in self.splitter.split_text(page.text):
            token_count = self.embedder.token_count(text)
            prefixed_count = self.embedder.token_count(PASSAGE_PREFIX + text, special_tokens=True)
            if token_count > self.chunk_size or prefixed_count > self.embedder.max_seq_length:
                raise ValueError(
                    f"Chunk hors limite à la page {page.page} de {page.source.filename}. "
                    "Réduisez FINRAG_CHUNK_SIZE."
                )
            chunk_index = len(chunks)
            identity = json.dumps(
                [page.source.source_url, page.source.sha256, page.page, chunk_index, text], ensure_ascii=False,
            )
            chunks.append(Chunk(str(uuid5(NAMESPACE_URL, identity)), page.source, page.page,
                                chunk_index, text, token_count))
        return chunks
