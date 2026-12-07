import json
import logging
from statistics import mean, median
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .chunking import PageChunker
from .config import EMBEDDING_DIMENSION, MODEL_NAME, MODEL_REVISION, Settings
from .document_loader import ensure_pdf, load_pages, load_sources
from .embeddings import get_embedder
from .vector_store import open_store


logger = logging.getLogger(__name__)


def ingest_documents(settings: Settings, *, download: bool = False) -> dict:
    started = perf_counter()
    sources = load_sources(settings.raw_dir)
    files = [ensure_pdf(source, settings.raw_dir, download=download) for source in sources]
    files_ready = perf_counter()

    embedder = get_embedder(settings.device, settings.cpu_threads)
    chunker = PageChunker(settings, embedder)
    model_ready = perf_counter()

    documents = []
    chunks = []
    for source, path in zip(sources, files, strict=True):
        pages = load_pages(path, source)
        skipped = [page.page for page in pages if not page.has_text]
        document_chunks = [chunk for page in pages if page.has_text for chunk in chunker.split(page)]
        documents.append({
            "document": source.document, "company": source.company, "year": source.year,
            "filename": source.filename, "source_url": source.source_url,
            "pages": len(pages), "usable_pages": len(pages) - len(skipped),
            "skipped_pages": skipped, "chunks": len(document_chunks),
        })
        chunks.extend(document_chunks)
        logger.info("%s : %d pages, %d chunks", source.document, len(pages), len(document_chunks))
    if not chunks:
        raise ValueError("Le corpus ne contient aucun chunk indexable.")
    extracted = perf_counter()

    indexed = 0
    with open_store(settings, create=True) as store:
        vectors_before = store.count()
        for offset in range(0, len(chunks), settings.batch_size):
            batch = store.missing(chunks[offset:offset + settings.batch_size])
            if batch:
                vectors = embedder.embed_passages([chunk.text for chunk in batch], settings.batch_size)
                store.upsert(batch, vectors)
                indexed += len(batch)
        vectors_after = store.count()
    finished = perf_counter()

    lengths = [chunk.token_count for chunk in chunks]
    stats = {
        "documents": documents,
        "document_count": len(documents),
        "page_count": sum(item["pages"] for item in documents),
        "usable_page_count": sum(item["usable_pages"] for item in documents),
        "chunk_count": len(chunks),
        "chunk_tokens": {"min": min(lengths), "mean": mean(lengths), "median": median(lengths), "max": max(lengths)},
        "embedding_model": MODEL_NAME,
        "embedding_revision": MODEL_REVISION,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "model_max_tokens": embedder.max_seq_length,
        "device": settings.device,
        "cpu_threads": settings.cpu_threads,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "batch_size": settings.batch_size,
        "collection": settings.collection,
        "vectors_before": vectors_before,
        "vectors_inserted": indexed,
        "vectors_after": vectors_after,
        "seconds": {
            "verify_or_download_pdfs": files_ready - started,
            "load_model": model_ready - files_ready,
            "extract_and_split": extracted - model_ready,
            "embed_and_index": finished - extracted,
            "total": finished - started,
        },
    }
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    stats_path = settings.processed_dir / "ingestion_stats.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=settings.processed_dir, delete=False) as file:
        temp_path = Path(file.name)
    try:
        temp_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp_path.replace(stats_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return stats
