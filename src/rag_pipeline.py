from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import json
import re
from time import perf_counter

from .llm import Generation
from .prompts import format_prompt
from .retrieval import SearchHit


MAX_CONTEXT_CHARS = 16_000
CITATION_ID = re.compile(r"S[1-9][0-9]*")
INLINE_CITATION = re.compile(r"\[S[1-9][0-9]*(?:\s*,\s*S[1-9][0-9]*)*\]")
UNFORMATTED_CITATION = re.compile(r"\[\s*[sS]\s*\d")
URL_PATTERN = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)


@dataclass(frozen=True)
class Passage:
    hit: SearchHit
    citation_id: str | None = None


@dataclass(frozen=True)
class Citation:
    id: str
    company: str
    year: int
    document: str
    page: int
    url: str
    score: float | None


@dataclass(frozen=True)
class RagResult:
    question: str
    status: str
    model: str
    retrieved_passages: list[Passage]
    retrieval_seconds: float
    total_seconds: float
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)
    generation_seconds: float | None = None
    model_version: str | None = None
    token_usage: dict[str, int] | None = None
    error_code: str | None = None
    http_status: int | None = None

    def as_dict(self) -> dict:
        data = asdict(self)
        data["retrieved_passages"] = [
            {**asdict(passage.hit), "citation_id": passage.citation_id, "citation_url": passage.hit.citation_url}
            for passage in self.retrieved_passages
        ]
        return data


def build_context(hits: list[SearchHit], max_chars: int = MAX_CONTEXT_CHARS) -> tuple[str, list[Passage]]:
    if max_chars < 2:
        raise ValueError("Le budget de contexte doit être d’au moins deux caractères.")
    items = []
    passages = []
    chars = 2  # Crochets extérieurs du tableau JSON.
    for hit in hits:
        citation_id = f"S{len(items) + 1}"
        item = json.dumps({
            "id": citation_id, "company": hit.company, "year": hit.year,
            "document": hit.document, "pdf_page": hit.page, "text": hit.text,
        }, ensure_ascii=False, separators=(",", ":"))
        additional_chars = len(item) + bool(items)
        if chars + additional_chars > max_chars:
            passages.extend(Passage(omitted) for omitted in hits[len(items):])
            break
        chars += additional_chars
        items.append(item)
        passages.append(Passage(hit=hit, citation_id=citation_id))
    return "[" + ",".join(items) + "]", passages


class RagPipeline:
    def __init__(
        self, *, retrieve: Callable[[str, int], list[SearchHit]],
        generate: Callable[[str], Generation] | None, model: str,
        top_k: int = 5, max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        self.retrieve = retrieve
        self.generate = generate
        self.model = model
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    def ask(self, question: str, top_k: int | None = None) -> RagResult:
        started = perf_counter()
        question = question.strip()
        limit = self.top_k if top_k is None else top_k
        if not question:
            raise ValueError("La question doit contenir du texte.")
        if limit < 1:
            raise ValueError("top_k doit être positif.")

        hits = self.retrieve(question, limit)
        retrieval_seconds = perf_counter() - started
        context, passages = build_context(hits, self.max_context_chars)
        by_id = {passage.citation_id: passage.hit for passage in passages if passage.citation_id is not None}
        common = dict(question=question, model=self.model, retrieved_passages=passages,
                      retrieval_seconds=retrieval_seconds)
        if not by_id:
            code = "context_budget" if hits else "no_passages"
            return RagResult(status="insufficient_evidence", error_code=code,
                             total_seconds=perf_counter() - started, **common)
        if self.generate is None:
            return RagResult(status="not_run", total_seconds=perf_counter() - started, **common)

        prompt = format_prompt(question, context)
        generation_started = perf_counter()
        generation = self.generate(prompt)
        generation_seconds = perf_counter() - generation_started
        common.update(generation_seconds=generation_seconds if generation.error_code != "missing_api_key" else None,
                      model_version=generation.model_version, token_usage=generation.usage,
                      http_status=generation.http_status)

        output = generation.output
        if output is None:
            code = generation.error_code or "empty_response"
            status = code if code in {"empty_response", "invalid_response", "invalid_citations"} else "api_error"
            return RagResult(status=status, error_code=code, total_seconds=perf_counter() - started, **common)

        answer = output.answer.strip()
        if not answer:
            return RagResult(status="empty_response", error_code="empty_response",
                             total_seconds=perf_counter() - started, **common)
        inline_ids = list(dict.fromkeys(
            citation_id for group in INLINE_CITATION.findall(answer) for citation_id in CITATION_ID.findall(group)
        ))
        output_ids = set(output.citation_ids)
        valid_policy = bool(inline_ids) if output.status == "answered" else not inline_ids
        if (not valid_policy or set(inline_ids) != output_ids or not output_ids.issubset(by_id)
                or UNFORMATTED_CITATION.search(INLINE_CITATION.sub("", answer)) or URL_PATTERN.search(answer)):
            return RagResult(status="invalid_citations", error_code="invalid_citations",
                             total_seconds=perf_counter() - started, **common)

        citations = []
        for citation_id in inline_ids:
            hit = by_id[citation_id]
            citations.append(Citation(id=citation_id, company=hit.company, year=hit.year, document=hit.document,
                                      page=hit.page, url=hit.citation_url, score=hit.score))
        return RagResult(status=output.status, answer=answer, citations=citations,
                         total_seconds=perf_counter() - started, **common)
