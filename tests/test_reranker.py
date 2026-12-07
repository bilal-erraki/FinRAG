from unittest.mock import Mock

import pytest

from src.hybrid_retrieval import RankedHit, rerank_candidates
from src.reranker import PairScore, Reranker, get_reranker
from src.retrieval import SearchHit


def passage(identifier: str) -> SearchHit:
    return SearchHit(identifier, 0.85, f"Passage {identifier}", "2024 Form 10-K", 2, "Example", 2024,
                     "https://example.org/file.pdf", "https://example.org", "test.pdf", "", 0, 10)


def test_cross_encoder_batch_and_truncation_metadata():
    tokenizer = Mock(return_value={"length": [32, 80]})
    model = Mock(tokenizer=tokenizer)
    model.predict.return_value = [-3.5, 2.8]
    a, b = passage("a"), passage("b")
    reranker = Reranker(model, max_length=64)
    result = reranker.score("Question", [a, b], batch_size=2)
    assert result == [PairScore(-3.5, 32, False), PairScore(2.8, 80, True)]
    assert tokenizer.call_args.kwargs["truncation"] is False
    model.predict.assert_called_once_with([("Question", a.text), ("Question", b.text)], batch_size=2,
                                          show_progress_bar=False)
    assert reranker.score("Question", [], 2) == []


def test_reranking_preserves_original_ranks_and_stable_ties():
    before = [RankedHit(passage(identifier), vector_rank=i, hybrid_rank=i, rrf_score=1 / (60 + i))
              for i, identifier in enumerate("abc", 1)]
    reranker = Mock()
    reranker.score.return_value = [PairScore(-2.0, 10, False), PairScore(1.0, 513, True), PairScore(1.0, 40, False)]
    result = rerank_candidates("Question", before, reranker, 8)
    assert [(row.hit.chunk_id, row.hybrid_rank, row.rerank_rank) for row in result] == [("b", 2, 1), ("c", 3, 2), ("a", 1, 3)]
    assert result[0].rerank_truncated and result[0].vector_rank == 2 and result[0].hit is before[1].hit
    assert result[0].rrf_score == before[1].rrf_score


def test_reranker_rejects_length_beyond_model_limit():
    with pytest.raises(ValueError):
        get_reranker(max_length=513)
