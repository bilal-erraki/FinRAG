from dataclasses import replace
from unittest.mock import Mock

import pytest

from scripts import compare_retrieval
from scripts.validate_search import CASES
from src.config import Settings
from src.hybrid_retrieval import RankedHit, RetrievalRun, Retriever, fuse_rankings
from src.lexical_retrieval import LexicalIndex, LexicalMatch, tokenize
from src.llm import GeminiOutput, Generation, TranslationResponse
from src.query_translation import QueryTranslator
from src.retrieval import SearchHit


@pytest.fixture
def passages():
    texts = ("Apple Services gross margin 73.9%", "Amazon AWS revenue and cloud usage", "Alphabet share repurchase program",
             "Cash and equivalents 2024", "Research and development expense")
    return [SearchHit(
        chunk_id=str(i), score=None, text=text, document="2024 Form 10-K", page=i,
        company="Example", year=2024, source_url="https://example.org/file.pdf", publisher_url="https://example.org",
        filename="test.pdf", sha256="fixture", chunk_index=0, token_count=len(text.split()),
    ) for i, text in enumerate(texts, 1)]


def test_financial_tokenization():
    assert tokenize("L’AWS, R&D, FY2024 et 10-K · 73,9 % · $96,169") == [
        "aws", "r&d", "fy2024", "10-k", "73.9%", "$96169",
    ]


def test_bm25_ranks_matches_and_keeps_payload(passages):
    index = LexicalIndex([*passages, passages[0]])
    ranked = index.search("Quelle marge brute des Services à 73,9 % en 2024 ?", 20)
    assert len(index.hits) == len(passages)
    assert [(result.hit.chunk_id, result.rank) for result in ranked] == [("1", 1)]
    assert ranked[0].hit is passages[0] and ranked[0].score > 0


@pytest.mark.parametrize("query", ["2024 en quelle année ?", "in 2024", "unsupportedterm 2024", ""])
def test_bm25_ignores_empty_matches_and_year_alone(passages, query):
    assert LexicalIndex(passages).search(query, 5) == []
    assert LexicalIndex([]).search(query, 5) == []


def test_rank_fusion_scores_ranks_and_deduplication(passages):
    a, b, c, *_ = passages
    dense_a, dense_b = replace(a, score=0.9), replace(b, score=0.8)
    fused = fuse_rankings([dense_a, dense_a, dense_b], [LexicalMatch(b, 2000, 1), LexicalMatch(c, 50, 2),
                                                       LexicalMatch(b, 1000, 3)])
    assert [row.hit.chunk_id for row in fused] == ["2", "1", "3"]
    assert fused[0].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert (fused[0].vector_rank, fused[0].bm25_rank, fused[0].hybrid_rank) == (2, 1, 1)
    assert fused[0].hit is dense_b and fused[0].bm25_score == 2000
    assert fused[2].vector_score is None and fused[2].as_dict()["citation_url"].endswith("#page=3")
    assert [row.hit for row in fuse_rankings([dense_a, dense_b], [])] == [dense_a, dense_b]


def test_retrieval_strategies(passages, monkeypatch):
    vector = [replace(hit, score=0.8) for hit in passages[:3]]
    search = Mock(side_effect=lambda query, limit, *_: vector[:limit])
    monkeypatch.setattr("src.hybrid_retrieval.search_index", search)
    lex = LexicalIndex(passages)
    settings = Settings(vector_candidates=3, bm25_candidates=2, rerank_candidates=2)
    retriever = Retriever(settings, object(), object(), lex)
    assert [entry.hit for entry in retriever.search("Amazon", 2).ranked] == vector[:2]
    assert [match.hit.chunk_id for match in retriever.search("AWS", 2, "bm25").ranked] == ["2"]
    assert retriever.search("AWS", 2, "hybrid").ranked[0].hit.chunk_id == "2"
    with pytest.raises(ValueError, match="uniquement"):
        retriever.search("AWS", 2, "vector", True)
    with pytest.raises(ValueError, match="stratégie|Stratégie"):
        retriever.search("AWS", 2, "unsupported")
    with pytest.raises(ValueError, match="FINRAG_RERANK_CANDIDATES"):
        retriever.search("AWS", 3, "advanced")
    with pytest.raises(RuntimeError, match="Cross-Encoder"):
        retriever.search("AWS", 2, "advanced")


def test_translation_cache_reuses_content_and_retries_failed_requests(tmp_path):
    generate = Mock(side_effect=[TranslationResponse(error_code="timeout"),
                                 TranslationResponse("What were AWS sales?", "model-version", {"total_token_count": 15})])
    path = tmp_path / "cache.sqlite"
    client = QueryTranslator(path, "model", generate)
    assert client.translate("Quel était le chiffre d’affaires d’AWS ?").error_code == "timeout"
    created = client.translate("Quel était le chiffre d’affaires d’AWS ?")
    cached = QueryTranslator(path, "model").translate("Quel était le chiffre d’affaires d’AWS ?")
    assert cached.cache_hit and not created.cache_hit and generate.call_count == 2
    assert cached.text == created.text and cached.token_usage == {"total_token_count": 15}
    assert cached.api_seconds == created.api_seconds
    assert QueryTranslator(path, "other-model").translate("Quel était le chiffre d’affaires d’AWS ?").text is None


def test_translation_applies_only_to_bm25_and_handles_absence(passages, monkeypatch, tmp_path):
    vector = [replace(hit, score=0.7) for hit in passages[:2]]
    dense = Mock(return_value=vector)
    monkeypatch.setattr("src.hybrid_retrieval.search_index", dense)
    path = tmp_path / "cache.sqlite"
    translator = QueryTranslator(path, "model", Mock(return_value=TranslationResponse("AWS cloud")))
    question = "Recherche lexicale introuvable en français"
    retriever = Retriever(Settings(), object(), object(), LexicalIndex(passages), translator=translator)
    result = retriever.search(question, 2, "hybrid", True)
    assert result.translation.text == "AWS cloud" and result.ranked[0].hit.chunk_id == "2"
    assert dense.call_args.args[0] == question
    retriever.translator = QueryTranslator(path, "model")
    fallback = retriever.search("Another uncovered query", 2, "hybrid", True)
    assert fallback.translation.error_code == "translation_cache_miss" and fallback.lexical_matches == 0
    assert [entry.hit for entry in fallback.ranked] == vector


def test_benchmark_reuses_only_exact_generation_inputs(passages, monkeypatch):
    class SameRetriever:
        def search(self, question, k, strategy, translation):
            order = passages[:2] if strategy != "advanced" else list(reversed(passages[:2]))
            ranked = [RankedHit(hit) for hit in order]
            return RetrievalRun(ranked, ranked, {})

    case = CASES[0]
    monkeypatch.setattr(compare_retrieval, "validation_questions", lambda: [(case.question, "originale", "financial", case, 0)])
    llm = Mock(model="gemini-test")
    llm.generate.return_value = Generation(output=GeminiOutput(
        status="insufficient_evidence", answer="Information insuffisante.", citation_ids=[],
    ), usage={"total_token_count": 10})
    report = compare_retrieval.compare_answers(SameRetriever(), llm, {}, False, False)
    assert llm.generate.call_count == 2
    assert report["architectures"]["hybrid"]["summary"]["reused_results"] == 1
    assert report["architectures"]["hybrid"]["summary"]["actual_token_usage"] == {}
    assert report["architectures"]["advanced"]["summary"]["actual_token_usage"] == {"total_token_count": 10}
    llm.generate.reset_mock()
    resumed = compare_retrieval.compare_answers(SameRetriever(), llm, {}, False, False, previous=report)
    llm.generate.assert_not_called()
    assert resumed["architectures"] == report["architectures"]


def test_formula_review_preserves_the_original_grade_and_requires_evidence():
    assessment = {"verdict": "incorrect", "expected_value_and_unit": True, "calculation_evidence_citation_ids": ["S3"]}
    row = {"evaluation": assessment, "answer": "La marge est de ((96 169 − 25 119) / 96 169) * 100, soit 73,88 % [S3].",
           "citations": [{"id": "S3"}]}
    assert compare_retrieval.review_answer(row)["verdict"] == "correct"
    assert assessment["verdict"] == "incorrect"
    assert compare_retrieval.review_answer({**row, "citations": [{"id": "S1"}]})["verdict"] == "incorrect"
