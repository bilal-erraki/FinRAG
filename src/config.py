from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
EMBEDDING_DIMENSION = 384
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


@dataclass(frozen=True)
class Settings:
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    vector_db_dir: Path = ROOT / "data" / "vector_db"
    collection: str = "finrag_documents"
    chunk_size: int = 400
    chunk_overlap: int = 60
    batch_size: int = 16
    device: str = "cpu"
    cpu_threads: int = 4
    top_k: int = 5
    vector_candidates: int = 20
    bm25_candidates: int = 20
    rrf_constant: int = 60
    rerank_candidates: int = 20
    rerank_batch_size: int = 8
    rerank_max_length: int = 512

    def __post_init__(self) -> None:
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Il faut 0 <= chunk_overlap < chunk_size.")
        if min(self.batch_size, self.cpu_threads, self.top_k) < 1:
            raise ValueError("batch_size, cpu_threads et top_k doivent être positifs.")
        if min(self.vector_candidates, self.bm25_candidates, self.rrf_constant,
               self.rerank_candidates, self.rerank_batch_size) < 1:
            raise ValueError("Les nombres de candidats, RRF et la taille des lots doivent être positifs.")
        if not 8 <= self.rerank_max_length <= 512:
            raise ValueError("FINRAG_RERANK_MAX_LENGTH doit être compris entre 8 et 512.")

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        return cls(
            vector_db_dir=ROOT / os.environ.get("FINRAG_VECTOR_DB_DIR", "data/vector_db"),
            collection=os.environ.get("FINRAG_COLLECTION", cls.collection),
            chunk_size=int(os.environ.get("FINRAG_CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(os.environ.get("FINRAG_CHUNK_OVERLAP", cls.chunk_overlap)),
            batch_size=int(os.environ.get("FINRAG_BATCH_SIZE", cls.batch_size)),
            device=os.environ.get("FINRAG_DEVICE", cls.device),
            cpu_threads=int(os.environ.get("FINRAG_CPU_THREADS", cls.cpu_threads)),
            top_k=int(os.environ.get("FINRAG_TOP_K", cls.top_k)),
            vector_candidates=int(os.environ.get("FINRAG_VECTOR_CANDIDATES", cls.vector_candidates)),
            bm25_candidates=int(os.environ.get("FINRAG_BM25_CANDIDATES", cls.bm25_candidates)),
            rrf_constant=int(os.environ.get("FINRAG_RRF_CONSTANT", cls.rrf_constant)),
            rerank_candidates=int(os.environ.get("FINRAG_RERANK_CANDIDATES", cls.rerank_candidates)),
            rerank_batch_size=int(os.environ.get("FINRAG_RERANK_BATCH_SIZE", cls.rerank_batch_size)),
            rerank_max_length=int(os.environ.get("FINRAG_RERANK_MAX_LENGTH", cls.rerank_max_length)),
        )
