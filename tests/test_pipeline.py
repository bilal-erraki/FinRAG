from dataclasses import asdict
from hashlib import file_digest
import io
import json

import numpy as np
import pymupdf
import pytest

from src import document_loader
from src.chunking import PageChunker
from src.config import EMBEDDING_DIMENSION, PASSAGE_PREFIX, Settings
from src.document_loader import DocumentPage, SourceDocument, clean_page_text, clean_text, ensure_pdf, load_pages
from src.embeddings import get_embedder
from src.ingestion import ingest_documents
from src.retrieval import search_documents
from src.vector_store import open_store


@pytest.fixture
def sample(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    path = raw_dir / "sample.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 60), "Net sales of cloud services reached $12.50 million, up 8.2%.")
        pdf.new_page().insert_text((50, 60), "Agricultural inventory consists of wheat and vegetable seeds.")
        pdf.new_page().insert_text((50, 60), "3")
        pdf.save(path)
    with path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    source = SourceDocument(
        path.name, "Sample Form 10-K", "Sample Inc.", 2024,
        "https://example.org/annual.pdf", "https://example.org/reports", digest,
    )
    (raw_dir / "sources.json").write_text(json.dumps([asdict(source)]), encoding="utf-8")
    return source, Settings(raw_dir=raw_dir, processed_dir=tmp_path / "processed", vector_db_dir=tmp_path / "db")


def test_cleanup_preserves_financial_data():
    assert clean_text(" \t€\u202f1,290.50\u00a0 million\r\n(−4.6 %)\n\n\n US$\t0.25\u00ad\x01 ") == (
        "€ 1,290.50 million\n(−4.6 %)\n\nUS$ 0.25"
    )


def test_extract_pages_and_metadata(sample, caplog):
    source, settings = sample
    pages = load_pages(settings.raw_dir / source.filename, source)
    assert [page.page for page in pages] == [1, 2, 3]
    assert all(page.source == source for page in pages)
    assert "$12.50 million, up 8.2%" in pages[0].text
    assert not pages[2].has_text
    assert "page PDF 3" in caplog.text


def test_remove_running_labels_from_page_edges(sample):
    source, _ = sample
    text = "Table of Contents Sample Inc.\n\nNet sales $12.50 million\n\nSample Inc. | 2024 Form 10-K | 3"
    assert clean_page_text(text, source) == "Net sales $12.50 million"
    assert clean_page_text("Table of Contents Sample Inc.", source) == ""
    assert clean_page_text("Net sales $12.50 million\n2024 | 3", source).endswith("2024 | 3")


def test_download_verifies_contents(sample, monkeypatch):
    source, settings = sample
    path = settings.raw_dir / source.filename
    content = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError, match="PDF manquant"):
        ensure_pdf(source, settings.raw_dir)
    monkeypatch.setattr(document_loader, "urlopen", lambda *args, **kwargs: io.BytesIO(b"not a PDF"))
    with pytest.raises(ValueError, match="pas un PDF"):
        ensure_pdf(source, settings.raw_dir, download=True)
    assert not path.exists()
    assert not list(settings.raw_dir.glob("*.part"))
    monkeypatch.setattr(document_loader, "urlopen", lambda *args, **kwargs: io.BytesIO(content))
    assert ensure_pdf(source, settings.raw_dir, download=True).read_bytes() == content
    path.write_bytes(content + b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_pdf(source, settings.raw_dir, download=True)
    assert path.read_bytes() == content + b"changed"


def test_chunk_token_limits_and_stable_ids(sample):
    source, settings = sample
    embedder = get_embedder(settings.device, settings.cpu_threads)
    chunker = PageChunker(settings, embedder)
    page = DocumentPage(source, 7, ("Operating income reached €12.75 million in 2024. " * 110 + "\n\n") * 2)
    chunks = chunker.split(page)
    assert len(chunks) > 1
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert chunks == chunker.split(page)
    for chunk in chunks:
        assert 0 < chunk.token_count <= 400
        assert embedder.token_count(PASSAGE_PREFIX + chunk.text, special_tokens=True) <= embedder.max_seq_length
        assert chunk.payload()["page"] == 7
        assert chunk.payload()["source_url"] == source.source_url
    assert {chunk.id for chunk in chunks}.isdisjoint(chunk.id for chunk in chunker.split(DocumentPage(source, 8, page.text)))


def test_chunk_overlap_and_configuration(sample):
    source, _ = sample
    embedder = get_embedder()
    settings = Settings(chunk_size=40, chunk_overlap=12)
    text = " ".join(f"profit {number:03d}" for number in range(100))
    chunks = PageChunker(settings, embedder).split(DocumentPage(source, 1, text))
    assert len(chunks) > 1
    first_tail = chunks[0].text.split()[-3:]
    assert " ".join(first_tail) in chunks[1].text
    with pytest.raises(ValueError, match="chunk_overlap"):
        Settings(chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError, match="préfixe E5"):
        PageChunker(Settings(chunk_size=embedder.max_seq_length), embedder)


def test_real_embeddings_are_normalized_and_bound():
    embedder = get_embedder()
    vectors = embedder.embed_passages(["European bond yields", "Revenue growth"], batch_size=2)
    query = embedder.embed_query("Quel est le taux de croissance du chiffre d’affaires ?")
    assert vectors.shape == (2, EMBEDDING_DIMENSION)
    assert query.shape == (EMBEDDING_DIMENSION,)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1], atol=1e-5)
    assert np.linalg.norm(query) == pytest.approx(1.0, abs=1e-5)
    assert not np.array_equal(embedder.embed_query("Revenue growth"), vectors[1])
    with pytest.raises(ValueError, match="limite E5"):
        embedder.embed_query("revenue " * 600)
    with pytest.raises(ValueError, match="contenir du texte"):
        embedder.embed_query("  ")


def test_ingest_reopen_search_and_reindex(sample):
    source, settings = sample
    initial = ingest_documents(settings)
    assert initial["document_count"] == 1
    assert initial["page_count"] == 3
    assert initial["documents"][0]["skipped_pages"] == [3]
    assert initial["vectors_before"] == 0
    assert initial["chunk_count"] == initial["vectors_inserted"] == initial["vectors_after"] == 2

    hits = search_documents("Quel chiffre d'affaires a été réalisé dans les services cloud ?", 2, settings=settings)
    assert len(hits) == 2
    assert hits[0].score > hits[1].score
    assert hits[0].page == 1
    assert hits[0].document == source.document
    assert hits[0].company == source.company
    assert hits[0].year == source.year
    assert hits[0].citation_url == source.source_url + "#page=1"
    assert "$12.50 million" in hits[0].text

    repeated = ingest_documents(settings)
    assert repeated["vectors_inserted"] == 0
    assert repeated["vectors_before"] == repeated["vectors_after"] == 2
    with open_store(settings) as store:
        assert store.count() == 2
    assert search_documents("Quel chiffre d'affaires a été réalisé dans les services cloud ?", 1, settings=settings)[0] == hits[0]


def test_search_requires_an_index(tmp_path):
    with pytest.raises(ValueError, match="Index Qdrant absent"):
        search_documents("Quel est le chiffre d’affaires ?", settings=Settings(vector_db_dir=tmp_path / "db"))
