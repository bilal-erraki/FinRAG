from contextlib import contextmanager
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.llm import GeminiSettings
from ui import service
from ui.metrics import PROCESSED, PUBLIC_SUMMARY, read_aggregates, read_json


APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(GeminiSettings, "from_env", classmethod(lambda cls: cls(api_key="cle-fictive")))
    result = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not result.exception
    return result


def test_navigation_and_dashboard_never_use_gemini(app, monkeypatch):
    def unexpected_gemini(*args, **kwargs):
        pytest.fail("Le tableau de bord doit lire les résultats locaux.")

    monkeypatch.setattr(service, "GeminiClient", unexpected_gemini)
    app.switch_page("ui/evaluation.py").run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["65 %", "27/40", "55 %", "39 ms"]
    assert len(app.get("plotly_chart")) == 1
    app.selectbox[0].set_value("Langue").run()
    app.selectbox[1].set_value("fr").run()
    assert any("20 questions répondables et 5 questions hors corpus" in text.value for text in app.caption)
    app.switch_page("ui/documents.py").run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["3", "311", "310", "870"]
    assert len([button for button in app.get("link_button") if button.proto.label == "PDF officiel"]) == 3
    app.switch_page("ui/assistant.py").run()
    assert len(app.chat_input) == 1


def test_sidebar_controls_are_independent(app):
    assert app.selectbox(key="strategy").value == "hybrid"
    assert app.toggle(key="bm25_translation").value is True
    assert app.number_input(key="top_k").value == 5
    app.selectbox(key="strategy").set_value("vector").run()
    assert app.toggle(key="bm25_translation").proto.disabled
    app.selectbox(key="strategy").set_value("advanced").run()
    assert not app.toggle(key="bm25_translation").proto.disabled
    app.toggle(key="bm25_translation").set_value(False).run()
    app.number_input(key="top_k").set_value(3).run()
    assert app.selectbox(key="strategy").value == "advanced"
    assert app.toggle(key="bm25_translation").value is False
    assert app.number_input(key="top_k").value == 3


def test_missing_key_is_a_technical_error(app, monkeypatch):
    monkeypatch.setattr(GeminiSettings, "from_env", classmethod(lambda cls: cls()))
    app.chat_input[0].set_value("Quel est le bénéfice d’Apple ?").run()
    assert not app.exception
    assert any("Clé Gemini manquante" in message.value for message in app.error)
    assert len(app.chat_message) == 2


@pytest.mark.parametrize("status,code,error", [("api_error", "quota", "quota Gemini"),
                                               ("invalid_citations", "invalid_citations", "citations de Gemini sont invalides"),
                                               ("insufficient_evidence", "no_passages", None)])
def test_provider_citations_and_refusal_are_distinct(app, monkeypatch, status, code, error):
    from src.rag_pipeline import RagResult

    def ask(question, strategy, top_k, translate):
        result = RagResult(question, status, "gemini-test", [], 0.04, 0.2, error_code=code)
        return service.Exchange(question, strategy, top_k, translate, 0.2, result)

    monkeypatch.setattr(service, "ask", ask)
    app.chat_input[0].set_value("Question de test").run()
    assert not app.exception
    if error:
        assert any(error in message.value for message in app.error)
        assert not app.warning
    else:
        assert any("aucun passage" in message.value for message in app.warning)
        assert not app.error


def test_answer_citations_and_session_history(app, monkeypatch):
    from src.hybrid_retrieval import RankedHit, RetrievalRun
    from src.rag_pipeline import Citation, Passage, RagResult
    from src.retrieval import SearchHit

    calls = []

    def ask(question, strategy, top_k, translate):
        calls.append((question, strategy, top_k, translate))
        url = "https://example.org/official.pdf"
        hit = SearchHit("a", 0.8, "Résultat net 100", "Form 10-K", 32, "Apple Inc.", 2024, url, url, "apple.pdf", "sha", 1, 5)
        citation = Citation("S1", hit.company, hit.year, hit.document, hit.page, hit.citation_url, hit.score)
        result = RagResult(question, "answered", "gemini-test", [Passage(hit, "S1")], 0.04, 0.2,
                           answer="100 millions USD [S1]", citations=[citation], token_usage={"total_token_count": 123})
        ranking = RetrievalRun([RankedHit(hit, vector_score=0.8, bm25_score=3.2, rrf_score=0.032)], [], {"vector": 0.03})
        return service.Exchange(question, strategy, top_k, translate, 0.2, result, ranking)

    monkeypatch.setattr(service, "ask", ask)
    app.chat_input[0].set_value("Quel montant ?").run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert any("100 millions USD [S1]" in element.value for element in app.markdown)
    assert any("Apple Inc." in element.value and "official.pdf#page=32" in element.value for element in app.markdown)
    assert any("Similarité cosinus" in element.value and "Score BM25" in element.value for element in app.caption)
    assert any("123" in element.value for element in app.caption)
    app.switch_page("ui/documents.py").run()
    app.switch_page("ui/assistant.py").run()
    assert len(app.chat_message) == 2
    assert calls == [("Quel montant ?", "hybrid", 5, True)]
    app.button[0].click().run()
    assert not app.chat_message


def test_public_aggregate_matches_read_only_results(tmp_path):
    path = PROCESSED / PUBLIC_SUMMARY
    public = read_json(path)
    assert public == read_aggregates(PROCESSED)
    (tmp_path / PUBLIC_SUMMARY).write_bytes(path.read_bytes())
    assert read_aggregates(tmp_path) == public
    assert len(public["architectures"]) == 5
    assert public["ragas_sample_size"] == 8


def test_french_imperative_compare_is_not_routed_as_english():
    assert service.ENGLISH_QUESTION.match("Compare Apple and Amazon in 2024.")
    assert not service.ENGLISH_QUESTION.match("Compare Apple et Amazon en 2024.")


def test_generation_runs_after_qdrant_close(monkeypatch, tmp_path):
    from src.config import Settings
    from src import hybrid_retrieval
    from src.hybrid_retrieval import RankedHit, RetrievalRun
    from src.llm import GeminiOutput, Generation
    from src.retrieval import SearchHit

    (tmp_path / "meta.json").touch()
    settings = Settings(vector_db_dir=tmp_path, processed_dir=tmp_path)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(GeminiSettings, "from_env", classmethod(lambda cls: cls(api_key="cle-fictive")))
    opened = []
    query_url = "https://example.org/annual.pdf"
    hit = SearchHit("a", .8, "Net income 100", "Form 10-K", 32, "Apple Inc.", 2024,
                    query_url, query_url, "apple.pdf", "sha", 1, 5)

    class Client:
        model = "gemini-test"

        def __init__(self, settings):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def generate(self, prompt):
            assert not opened
            return Generation(GeminiOutput(status="answered", answer="100 [S1]", citation_ids=["S1"]))

        def translate_question(self, question):
            pytest.fail("Une question anglaise doit passer directement à BM25.")

    class Retriever:
        def search(self, question, top_k, strategy, translate):
            assert opened == [strategy]
            assert top_k == 5
            assert not translate
            return RetrievalRun([RankedHit(hit, vector_score=.8)], [], {"vector": .04})

    @contextmanager
    def open_retriever(settings, strategy, translator):
        assert not opened and translator is None
        opened.append(strategy)
        try:
            yield Retriever(), {"total": 0.02}
        finally:
            opened.pop()

    monkeypatch.setattr(service, "GeminiClient", Client)
    monkeypatch.setattr(hybrid_retrieval, "open_retriever", open_retriever)
    for strategy in service.ARCHITECTURES:
        response = service.ask("What was Apple's net income?", strategy, 5, True)
        assert response.result.status == "answered"
        assert response.translation_skipped == (strategy != "vector")
