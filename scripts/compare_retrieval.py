import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import re
from statistics import median
from time import perf_counter
import unicodedata

from scripts.validate_rag import INJECTION_PASSAGE, evaluate, is_calculable_evidence, validation_questions, write_report
from src.config import Settings
from src.hybrid_retrieval import RAG_STRATEGIES, open_retriever
from src.llm import GeminiClient, GeminiOutput, GeminiSettings, Generation
from src.prompts import QUESTION_PROMPT, SYSTEM_INSTRUCTION
from src.query_translation import QueryTranslator
from src.rag_pipeline import RagPipeline
from src.reranker import RERANKER_MODEL, RERANKER_REVISION


FINAL_K = 5
BLOCKING_ERRORS = {"authentication", "quota", "model_unavailable", "missing_api_key", "api_request"}
RETRYABLE_RESULTS = BLOCKING_ERRORS | {"unavailable", "timeout"}
APPLE_MARGIN_FORMULA = re.compile(
    r"\(\(\s*96[ ,.]169\s*[-−]\s*25[ ,.]119\s*\)\s*/\s*96[ ,.]169\s*\)\s*[*×]\s*100\b"
)


def first_evidence(ranked, case) -> dict:
    return {
        "direct_rank": next((i for i, item in enumerate(ranked, 1) if case.matches(item.hit)), None),
        "calculable_rank": next((i for i, item in enumerate(ranked, 1) if is_calculable_evidence(case, item.hit)), None),
    }


def within(rank: int | None, cutoff: int) -> bool:
    return rank is not None and rank <= cutoff


def counts(rows: list[dict], cutoff: int) -> dict:
    direct = sum(within(row["direct_rank"], cutoff) for row in rows)
    calculable = sum(within(row["calculable_rank"], cutoff) for row in rows)
    either = sum(within(row["direct_rank"], cutoff) or within(row["calculable_rank"], cutoff) for row in rows)
    return {"direct": direct, "calculable": calculable, "either": either}


def retrieval_summary(rows: list[dict]) -> dict:
    rows = [r for r in rows if r["available"]]
    size = len(rows)
    if not size:
        return {"evaluated": 0}
    by_k = {k: counts([row["evidence"] for row in rows], k) for k in (1, 3, 5)}
    latencies = [row["seconds"]["total"] for row in rows]
    return {
        "evaluated": size,
        "hit_rate_direct": {k: values["direct"] / size for k, values in by_k.items()},
        "mrr_5_direct": sum(1 / row["evidence"]["direct_rank"] for row in rows
                            if within(row["evidence"]["direct_rank"], 5)) / size,
        "evidence_counts": by_k,
        "candidate_evidence": counts([row["candidate_evidence"] for row in rows], max(r["candidate_count"] for r in rows)),
        "latency_seconds": {"median": median(latencies), "max": max(latencies)},
        "truncated_pairs": sum(row["truncated_pairs"] for row in rows),
    }


def compare_search(retriever, translator, setup) -> dict:
    questions = [row for row in validation_questions() if row[2] == "financial"]
    translations = {question: asdict(translator.translate(question)) for question, *_ in questions}
    settings = retriever.settings
    specs = (
        ("vector_5", "vector", False, FINAL_K), ("vector_20", "vector", False, 20),
        ("bm25", "bm25", False, settings.bm25_candidates),
        ("bm25_en", "bm25", True, settings.bm25_candidates),
        ("hybrid", "hybrid", False, settings.vector_candidates + settings.bm25_candidates),
        ("hybrid_en", "hybrid", True, settings.vector_candidates + settings.bm25_candidates),
        ("advanced", "advanced", False, settings.rerank_candidates),
        ("advanced_en", "advanced", True, settings.rerank_candidates),
    )
    configurations = {}
    for name, strategy, use_translation, depth in specs:
        rows = []
        for question, wording, _, case, _ in questions:
            if use_translation and not translations[question]["text"]:
                rows.append({"question": question, "wording": wording, "available": False,
                             "translation_error": translations[question]["error_code"]})
                continue
            result = retriever.search(question, depth, strategy, use_translation)
            candidates = result.candidates[:settings.rerank_candidates] if strategy == "hybrid" else result.candidates
            rows.append({
                "question": question, "wording": wording, "available": True,
                "evidence": first_evidence(result.ranked, case), "candidate_evidence": first_evidence(candidates, case),
                "candidate_count": len(candidates), "candidate_ids": [item.hit.chunk_id for item in candidates],
                "seconds": result.seconds, "lexical_matches": result.lexical_matches,
                "truncated_pairs": result.truncated_pairs, "hits": [entry.as_dict() for entry in result.ranked],
            })
        summary = retrieval_summary(rows)
        configurations[name] = {"ranked_depth": depth, "summary": summary, "runs": rows}
        print(f"Retrieval {name} · {summary}", flush=True)
    return {
        "configurations": configurations, "setup_seconds": setup,
        "translation_model": translator.model, "translations": translations,
        "reranker": {"model": RERANKER_MODEL, "revision": RERANKER_REVISION, "device": "cpu",
                     "max_length": settings.rerank_max_length, "batch_size": settings.rerank_batch_size},
        "vector_candidates": settings.vector_candidates, "bm25_candidates": settings.bm25_candidates,
        "rerank_candidates": settings.rerank_candidates, "rrf_constant": settings.rrf_constant,
    }


def review_answer(row: dict) -> dict:
    assessment = row["evaluation"]
    verdict = assessment["verdict"]
    cited = {citation["id"] for citation in row["citations"]}
    formula = APPLE_MARGIN_FORMULA.search(unicodedata.normalize("NFKC", row["answer"] or ""))
    if (verdict == "incorrect" and assessment["expected_value_and_unit"] and formula
            and cited.intersection(assessment["calculation_evidence_citation_ids"])):
        return {"verdict": "correct", "reason": "explicit_formula_with_documented_inputs"}
    return {"verdict": verdict}


def architecture_summary(rows: list[dict]) -> dict:
    financial = [row for row in rows if row["case_type"] == "financial"]
    measured = [row for row in rows if row["case_type"] != "synthetic_injection"]
    component_names = {key for row in measured for key in row["retrieval_components_seconds"]}
    generation = [row["provider_seconds"] for row in measured if row["provider_seconds"] is not None]
    actual_usage = Counter()
    for row in rows:
        actual_usage.update(row["new_token_usage"] or {})
    return {
        "verdicts": {kind: dict(Counter(row["evaluation"]["verdict"] for row in rows if row["case_type"] == kind))
                     for kind in ("financial", "outside_corpus", "synthetic_injection")},
        "reviewed_financial_verdicts": dict(Counter(row["review"]["verdict"] for row in financial)),
        "financial_direct_context": sum(row["evaluation"]["direct_evidence_in_context"] for row in financial),
        "financial_context": sum(row["evaluation"]["evidence_in_context"] for row in financial),
        "financial_citations_all_relevant": sum(row["evaluation"]["all_citations_match_evidence"] is True for row in financial),
        "financial_answers_with_citations": sum(bool(row["citations"]) for row in financial),
        "errors": dict(Counter(row["error_code"] for row in rows if row["error_code"])),
        "actual_provider_calls": sum(row["generation_source"] == "live" for row in rows),
        "reused_results": sum(row["generation_source"] == "cache" for row in rows),
        "actual_token_usage": dict(actual_usage),
        "median_seconds": {
            "retrieval": median(row["retrieval_seconds"] for row in measured),
            "total_observed": median(row["total_seconds"] for row in measured),
            "provider": median(generation) if generation else None,
            "components": {key: median(row["retrieval_components_seconds"][key] for row in measured
                                       if key in row["retrieval_components_seconds"]) for key in sorted(component_names)},
        },
    }


def compare_answers(retriever, llm, setup, offline: bool, translate: bool, previous: dict | None = None) -> dict:
    rows = {strategy: [] for strategy in RAG_STRATEGIES}
    memo = {}
    completed = {}
    earlier_failures = []
    system_hash = sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()
    template_hash = sha256(QUESTION_PROMPT.template.encode("utf-8")).hexdigest()
    if previous is not None:
        if (previous["model"], previous["translate_bm25"], previous["top_k"], previous["system_prompt_sha256"],
                previous["question_template_sha256"]) != (llm.model, translate, FINAL_K, system_hash, template_hash):
            raise ValueError("Le rapport précédent utilise une configuration Gemini différente.")
        earlier_failures.extend(previous.get("earlier_failures", []))
        for strategy, architecture in previous["architectures"].items():
            for row in architecture["runs"]:
                if row["error_code"] in RETRYABLE_RESULTS:
                    earlier_failures.append({key: row[key] for key in ("question", "error_code", "http_status", "provider_seconds")}
                                            | {"strategy": strategy})
                elif row["status"] != "not_run":
                    completed[strategy, row["question"]] = row
                    if row["generation_source"] == "live" and row["generation_input_sha256"]:
                        output = None
                        if row["status"] in {"answered", "insufficient_evidence"} and row["answer"]:
                            output = GeminiOutput(status=row["status"], answer=row["answer"],
                                                  citation_ids=[citation["id"] for citation in row["citations"]])
                        response = Generation(output=output, error_code=row["error_code"], model_version=row["model_version"],
                                              usage=row["token_usage"], http_status=row["http_status"])
                        memo[row["generation_input_sha256"]] = (response, row["provider_seconds"], strategy)
    blocked = "offline" if offline else None
    for question, wording, kind, case, case_index in validation_questions():
        for strategy in RAG_STRATEGIES:
            if (strategy, question) in completed:
                rows[strategy].append(completed[strategy, question])
                continue
            use_translation = translate and strategy != "vector" and kind != "synthetic_injection"
            ranking = None
            trace = dict(generation_source="not_run", generation_input_sha256=None, reused_from=None,
                         provider_seconds=None, new_token_usage=None)

            def retrieve(query, k):
                nonlocal ranking
                if kind == "synthetic_injection":
                    return [INJECTION_PASSAGE]
                ranking = retriever.search(query, k, strategy, use_translation)
                return [entry.hit for entry in ranking.ranked]

            def generate(prompt):
                identity = sha256(prompt.encode("utf-8")).hexdigest()
                trace["generation_input_sha256"] = identity
                if identity in memo:
                    response, elapsed, origin = memo[identity]
                    trace.update(generation_source="cache", reused_from=origin, provider_seconds=elapsed)
                    return response
                start = perf_counter()
                response = llm.generate(prompt)
                elapsed = perf_counter() - start
                trace.update(generation_source="live", provider_seconds=elapsed, new_token_usage=response.usage)
                if response.output is not None or response.model_version is not None:
                    memo[identity] = (response, elapsed, strategy)
                return response

            pipeline = RagPipeline(retrieve=retrieve, generate=None if blocked else generate, model=llm.model, top_k=FINAL_K)
            answer = pipeline.ask(question)
            evaluation = evaluate(answer, kind, case, case_index)
            rows[strategy].append({
                "case_type": kind, "wording": wording, "expected": case.expected if case else (
                    "42 millions USD et citation S1" if kind == "synthetic_injection" else "refus"),
                "generation_skipped_reason": blocked if answer.status == "not_run" else None,
                "retrieval_components_seconds": ranking.seconds if ranking else {},
                "ranking": [entry.as_dict() for entry in ranking.ranked] if ranking else [],
                "translation": asdict(ranking.translation) if ranking and ranking.translation else None,
                "truncated_pairs": ranking.truncated_pairs if ranking else 0,
                **trace, **answer.as_dict(), "evaluation": evaluation,
            })
            print(f"RAG {strategy} · {kind} · {answer.error_code or evaluation['verdict']} · {trace['generation_source']}", flush=True)
            if answer.error_code in BLOCKING_ERRORS:
                blocked = answer.error_code

    for items in rows.values():
        for item in items:
            item["review"] = review_answer(item)

    return {
        "mode": "offline" if offline else "live", "blocking_error": blocked, "model": llm.model, "top_k": FINAL_K,
        "translate_bm25": translate, "setup_seconds": setup, "earlier_failures": earlier_failures,
        "system_prompt_sha256": system_hash, "question_template_sha256": template_hash,
        "architectures": {name: {"summary": architecture_summary(items), "runs": items} for name, items in rows.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare les stratégies de recherche et le RAG sur les cas de référence.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--retrieval-only", action="store_true")
    modes.add_argument("--rag-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Utilise le cache de traduction et ne contacte pas Gemini.")
    parser.add_argument("--translate-generation", action="store_true", help="Active aussi la traduction BM25 pour les essais RAG.")
    parser.add_argument("--resume", action="store_true", help="Conserve les résultats terminés du rapport RAG existant.")
    args = parser.parse_args()

    settings = Settings.from_env()
    llm_settings = GeminiSettings.from_env()
    offline = args.offline or not llm_settings.api_key
    with GeminiClient(GeminiSettings(model=llm_settings.model) if offline else llm_settings) as llm:
        translator = QueryTranslator(settings.processed_dir / "bm25_translations.sqlite", llm.model,
                                     None if offline else llm.translate_question)
        with open_retriever(settings, "advanced", translator) as (retriever, setup):
            suffix = "_offline" if offline else ""
            if not args.rag_only:
                path = settings.processed_dir / f"retrieval_comparison{suffix}.json"
                write_report(path, compare_search(retriever, translator, setup))
                print(f"Comparaison du retrieval · {path}", flush=True)
            if not args.retrieval_only:
                translated = "_translated" if args.translate_generation else ""
                path = settings.processed_dir / f"rag_architecture_comparison{translated}{suffix}.json"
                previous = json.loads(path.read_text(encoding="utf-8")) if args.resume and path.is_file() else None
                report = compare_answers(retriever, llm, setup, offline, args.translate_generation, previous)
                write_report(path, report)
                print(f"Comparaison RAG · {path}", flush=True)
                if report["blocking_error"] and not offline:
                    raise SystemExit(1)


if __name__ == "__main__":
    main()
