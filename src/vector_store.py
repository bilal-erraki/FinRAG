from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .config import EMBEDDING_DIMENSION, Settings


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, *, create: bool) -> None:
        self.client = client
        self.collection = collection
        if not client.collection_exists(collection):
            if not create:
                raise ValueError(f"Collection {collection} absente. Lancez d'abord l'ingestion.")
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=EMBEDDING_DIMENSION, distance=models.Distance.COSINE),
            )
        vectors = client.get_collection(collection).config.params.vectors
        if (not isinstance(vectors, models.VectorParams)
                or vectors.size != EMBEDDING_DIMENSION or vectors.distance != models.Distance.COSINE):
            raise ValueError(f"Collection {collection} incompatible. Choisissez FINRAG_COLLECTION.")

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def missing(self, chunks: list[Chunk]) -> list[Chunk]:
        existing = self.client.retrieve(
            self.collection, ids=[chunk.id for chunk in chunks], with_payload=False, with_vectors=False,
        )
        existing_ids = {str(point.id) for point in existing}
        return [chunk for chunk in chunks if chunk.id not in existing_ids]

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.shape != (len(chunks), EMBEDDING_DIMENSION):
            raise ValueError("Les embeddings doivent correspondre aux chunks du lot et à la collection.")
        points = [
            models.PointStruct(id=chunk.id, vector=vector.tolist(), payload=chunk.payload())
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def query(self, vector: np.ndarray, limit: int) -> list[models.ScoredPoint]:
        return self.client.query_points(
            self.collection, query=vector.tolist(), limit=limit, with_payload=True,
        ).points


@contextmanager
def open_store(settings: Settings, *, create: bool = False) -> Iterator[VectorStore]:
    if not create and not (settings.vector_db_dir / "meta.json").is_file():
        raise ValueError("Index Qdrant absent. Lancez d'abord l'ingestion.")
    client = QdrantClient(path=str(settings.vector_db_dir))
    try:
        yield VectorStore(client, settings.collection, create=create)
    finally:
        client.close()
