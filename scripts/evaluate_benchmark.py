import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import zip_longest
import json
from pathlib import Path
from time import perf_counter, sleep

from scripts.validate_rag import write_report
from src.config import MODEL_NAME, MODEL_REVISION, Settings
from src.evaluation.answers import grade_answer
from src.evaluation.benchmark import (
    ARCHITECTURES, DATA, PILOT, TOP_K, Checkpoint, cost, evidence, freeze_key, latency, load_benchmark,
    stratified_sample, sum_tokens,
)
from src.hybrid_retrieval import open_retriever
from src.llm import GeminiClient, GeminiOutput, GeminiSettings, Generation
from src.prompts import QUESTION_PROMPT, SYSTEM_INSTRUCTION
from src.query_translation import PROMPT_VERSION, QueryTranslator, Translation
from src.rag_pipeline import RagPipeline
from src.reranker import RERANKER_MODEL, RERANKER_REVISION
from src.retrieval import SearchHit


API_BLOCKERS = {"authentication", "quota", "model_unavailable", "missing_api_key", "api_request"}
RETRYABLE = API_BLOCKERS | {"unavailable", "timeout"}


def audit_settings(settings: Settings, llm_settings: GeminiSettings, digest: str) -> dict:
    return {
        "dataset_sha256": digest, "top_k": TOP_K, "gemini_model": llm_settings.model,
        "system_prompt_sha256": sha256(SYSTEM_INSTRUCTION.encode()).hexdigest(),
        "question_template_sha256": sha256(QUESTION_PROMPT.template.encode()).hexdigest(),
        "generation_schema_sha256": freeze_key(GeminiOutput.model_json_schema()),
        "generation_parameters": {"max_output_tokens": 1024, "response_mime_type": "application/json", "sampling": "SDK defaults"},
        "translation_prompt_sha256": PROMPT_VERSION,
        "embedding": {"name": MODEL_NAME, "revision": MODEL_REVISION, "device": settings.device},
        "reranker": {"name": RERANKER_MODEL, "revision": RERANKER_REVISION, "device": "cpu"},
        "retrieval_parameters": {key: getattr(settings, key) for key in (
            "collection", "vector_candidates", "bm25_candidates", "rrf_constant", "rerank_candidates",
            "rerank_batch_size", "rerank_max_length", "cpu_threads")},
        "collection_sha256": sha256((settings.vector_db_dir / "collection" / settings.collection / "storage.sqlite").read_bytes()).hexdigest(),
        "versions": {p: version(p) for p in ("google-genai", "ragas", "rank-bm25", "sentence-transformers", "qdrant-client", "torch")},
    }


def wait_on_quota(call, attempt_limit: int = 2):
    for i in range(attempt_limit):
        result = call()
        if getattr(result, "error_code", None) != "quota" or i == attempt_limit - 1:
            return result
        print("Quota Gemini · nouvelle tentative après 62 s.", flush=True)
        sleep(62)


class TranslationRouter:
    def __init__(self, cases: list[dict], translator: QueryTranslator) -> None:
        self.is_english = {row["question"]: row["language"] == "en" for row in cases}
        self.translator = translator
        self.blocked = None

    def translate(self, question: str) -> Translation:
        if self.is_english[question]:
            return Translation(question, False, 0.0)
        if self.blocked:
            cached = QueryTranslator(self.translator.path, self.translator.model).translate(question)
            return cached if cached.text else Translation(None, False, 0.0, error_code=self.blocked)
        return self.translator.translate(question)


def retrieval_by_group(rows: list[dict], cases: dict, group: str) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[cases[row["id"]][group]].append(row)
    return {key: retrieval_summary(value, cases) for key, value in grouped.items()}


def retrieval_summary(rows: list[dict], cases: dict) -> dict:
    available = [row for row in rows if row["available"]]
    searchable = [row for row in available if cases[row["id"]]["answerable"]]
    n = len(searchable)
    ranks = [row["evidence"]["best_rank"] for row in searchable]
    complete = [row["evidence"]["all_rank"] for row in searchable]
    calculations = [row for row in searchable if cases[row["id"]]["category"] == "calculation"]
    exhaustive = [row for row in searchable if cases[row["id"]]["reference_exhaustive"]]
    components = sorted({key for row in available for key in row["seconds"]})
    return {
        "tested": len(available), "answerable_evaluated": n,
        "hit_rate": {str(k): sum(rank is not None and rank <= k for rank in ranks) / n if n else None for k in (1, 3, 5)},
        "mrr_5": sum(1 / rank for rank in ranks if rank is not None) / n if n else None,
        "all_proofs_5": sum(rank is not None for rank in complete) / n if n else None,
        "annotated_recall_5": sum(row["evidence"]["groups_found"] / row["evidence"]["groups_required"]
                                 for row in exhaustive) / len(exhaustive) if exhaustive else None,
        "exhaustive_rows": len(exhaustive),
        "calculation_proofs_5": sum(row["evidence"]["all_rank"] is not None for row in calculations),
        "calculations_evaluated": len(calculations),
        "candidate_all_proofs": sum(row["candidate_evidence"]["all_rank"] is not None for row in searchable),
        "candidate_any_proof": sum(row["candidate_evidence"]["best_rank"] is not None for row in searchable),
        "truncated_pairs": sum(row["truncated_pairs"] for row in available),
        "latency_seconds": {key: latency(row["seconds"].get(key) for row in available) for key in components},
    }


def export_retrieval(db: Checkpoint, cases: list[dict], metadata: dict, path: Path, setup: dict) -> None:
    case_map = {row["id"]: row for row in cases}
    translations = db.rows("translation")
    cold = [row for row in translations.values() if row["route"] == "gemini" and row["api_seconds"] is not None]
    tokens = sum_tokens(row["token_usage"] for row in cold)
    all_rows = db.rows("retrieval")
    configurations = {}
    for name in ARCHITECTURES:
        rows = [row for row in all_rows.values() if row["architecture"] == name]
        configurations[name] = {"runs": rows, "summary": retrieval_summary(rows, case_map),
                                "missing_ids": sorted(set(case_map) - {row["id"] for row in rows if row["available"]}),
                                "by_category": retrieval_by_group(rows, case_map, "category"),
                                "by_language": retrieval_by_group(rows, case_map, "language")}
    write_report(path, {"configuration": metadata, "setup_seconds": setup, "configurations": configurations,
                        "translation": {"records": translations, "without_cache_seconds": latency(r["api_seconds"] for r in cold),
                                        "tokens": tokens, "estimated_cost_usd": cost(tokens, flash_lite=metadata["gemini_model"] == "gemini-3.5-flash-lite")}})


def run_retrieval(cases: list[dict], selected: list[dict], settings: Settings, gemini: GeminiSettings, metadata: dict,
                  db: Checkpoint, output: Path, no_api: bool) -> None:
    setup = db.get("meta", "retrieval_setup") or {}
    try:
        with GeminiClient(GeminiSettings(model=gemini.model) if no_api else gemini) as llm:
            translate = (lambda q: wait_on_quota(lambda: llm.translate_question(q))) if not no_api and gemini.api_key else None
            router = TranslationRouter(cases, QueryTranslator(DATA / "benchmark_translations.sqlite", llm.model, translate))
            with open_retriever(settings, "advanced", router) as (retriever, load_times):
                if not setup:
                    setup = load_times
                    db.put("meta", "retrieval_setup", setup)
                for case in selected:
                    qid, question = case["id"], case["question"]
                    translation = db.get("translation", qid)
                    if not translation or not translation["text"]:
                        translated = router.translate(question)
                        translation = {**asdict(translated), "route": "already_english" if case["language"] == "en" else "gemini"}
                        db.put("translation", qid, translation)
                        if translated.error_code in API_BLOCKERS:
                            router.blocked = translated.error_code
                    for name, (strategy, use_translation) in ARCHITECTURES.items():
                        key = f"{qid}/{name}"
                        previous = db.get("retrieval", key)
                        if previous and previous["available"]:
                            continue
                        if use_translation and not translation["text"]:
                            db.put("retrieval", key, {"id": qid, "architecture": name, "available": False,
                                                     "error_code": translation["error_code"]})
                            continue
                        run = retriever.search(question, TOP_K, strategy, use_translation)
                        candidates = run.candidates[:settings.rerank_candidates] if strategy == "hybrid" else run.candidates
                        seconds = dict(run.seconds)
                        if use_translation and case["language"] == "en":
                            seconds.pop("translation", None)
                        db.put("retrieval", key, {
                            "id": qid, "architecture": name, "available": True, "seconds": seconds,
                            "evidence": evidence(case, [r.hit.chunk_id for r in run.ranked]),
                            "candidate_evidence": evidence(case, [r.hit.chunk_id for r in candidates]),
                            "candidate_ids": [r.hit.chunk_id for r in candidates], "truncated_pairs": run.truncated_pairs,
                            "hits": [r.as_dict() for r in run.ranked],
                        })
                    print(f"Retrieval {qid} terminé", flush=True)
    finally:
        export_retrieval(db, cases, metadata, output, setup)


def response_summary(rows: list[dict], cases: dict) -> dict:
    expected = [row for row in rows if cases[row["id"]]["answerable"]]
    impossible = [row for row in rows if not cases[row["id"]]["answerable"]]
    verdicts = Counter(row["evaluation"]["verdict"] for row in rows)
    numeric = [row["evaluation"]["values_correct"] for row in expected if "values_correct" in row["evaluation"]]
    reviewed = Counter(row.get("review", row["evaluation"])["verdict"] for row in rows)
    delivered = sum(row["status"] == "answered" for row in rows)
    citations = sum(row["evaluation"].get("citations_total", 0) for row in rows)
    relevant = sum(row.get("review", {}).get("citations_relevant", row["evaluation"].get("citations_relevant", 0)) for row in rows)
    api_rows = [row for row in rows if row["generation_source"] == "live"]
    tokens = sum_tokens(row["token_usage"] for row in api_rows)
    observed = [row for row in rows if row["status"] not in {"api_error", "not_run"}]
    return {
        "evaluated": len(observed), "answerable_evaluated": sum(r in expected for r in observed),
        "unanswerable_evaluated": sum(r in impossible for r in observed), "api_errors": verdicts["generation_error"],
        "automatic_verdicts": dict(verdicts), "reviewed_verdicts": dict(reviewed), "delivered": delivered,
        "numeric_correct": sum(value is True for value in numeric), "numeric_evaluable": sum(value is not None for value in numeric),
        "citations_relevant": relevant, "citations_total": citations,
        "generation_live": len(api_rows), "generation_reused": sum(row["generation_source"] == "cache" for row in rows),
        "new_tokens": tokens, "unreused_equivalent_tokens": sum_tokens(row["token_usage"] for row in observed),
        "generation_seconds": latency(row["provider_seconds"] for row in api_rows),
        "cache_replay_seconds": latency(row["generation_seconds"] for row in rows if row["generation_source"] == "cache"),
        "total_warm_fresh_seconds": latency(row["total_warm_seconds"] for row in api_rows),
        "total_warm_reused_seconds": latency(row["total_warm_seconds"] for row in rows if row["generation_source"] == "cache"),
        "total_cold_translation_fresh_seconds": latency(row["total_cold_translation_seconds"] for row in api_rows),
    }


def export_generation(db: Checkpoint, cases: list[dict], metadata: dict, output: Path) -> None:
    case_map = {row["id"]: row for row in cases}
    review_path = DATA / "generation_reviews.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {}
    if reviews and reviews["dataset_sha256"] != metadata["dataset_sha256"]:
        raise ValueError("Les corrections sont rattachées à une autre version du benchmark.")
    rows_by_architecture = defaultdict(list)
    for key, row in db.rows("generation").items():
        row["evaluation"] = grade_answer(case_map[row["id"]], row)
        review = reviews.get("reviews", {}).get(key)
        if (review and row["status"] == "answered"
                and review["answer_sha256"] == sha256(row["answer"].encode("utf-8")).hexdigest()):
            row["review"] = review
        rows_by_architecture[row["architecture"]].append(row)
    configurations = {}
    for name in ARCHITECTURES:
        rows = rows_by_architecture[name]
        summaries = {}
        for axis in ("category", "language"):
            groups = defaultdict(list)
            for row in rows:
                groups[case_map[row["id"]][axis]].append(row)
            summaries[f"by_{axis}"] = {key: response_summary(group, case_map) for key, group in groups.items()}
        configurations[name] = {"runs": rows, "summary": response_summary(rows, case_map),
                                "missing_ids": sorted(set(case_map) - {row["id"] for row in rows
                                                     if row["status"] != "not_run" and row["error_code"] not in RETRYABLE}),
                                **summaries}
    write_report(output, {"configuration": metadata, "configurations": configurations,
                          "api_attempt_errors": list(db.rows("generation_error").values())})


def run_generation(cases: list[dict], selected: list[dict], gemini: GeminiSettings, metadata: dict,
                   db: Checkpoint, output: Path, no_api: bool, limit_new: int | None) -> None:
    newly_requested = 0
    allowed = {"chunk_id", "score", "text", "document", "page", "company", "year", "source_url", "publisher_url",
               "filename", "sha256", "chunk_index", "token_count"}
    try:
        with GeminiClient(GeminiSettings(model=gemini.model) if no_api else gemini) as llm:
            for case in selected:
                qid = case["id"]
                for name, (_, translate) in ARCHITECTURES.items():
                    key = f"{qid}/{name}"
                    previous = db.get("generation", key)
                    if previous and previous["status"] != "not_run" and previous["error_code"] not in RETRYABLE:
                        continue
                    retrieval = db.get("retrieval", key)
                    if not retrieval or not retrieval["available"]:
                        continue
                    hits = [SearchHit(**{key: value for key, value in row.items() if key in allowed}) for row in retrieval["hits"]]
                    trace = {"generation_source": "not_run", "provider_seconds": None, "input_sha256": None, "reused_from": None}

                    def generate(prompt: str):
                        nonlocal newly_requested
                        identity = freeze_key([gemini.model, metadata["system_prompt_sha256"], metadata["generation_parameters"],
                                               metadata["generation_schema_sha256"], prompt])
                        trace["input_sha256"] = identity
                        saved = db.get("generation_input", identity)
                        if saved:
                            payload = saved["result"]
                            if payload["output"]:
                                payload["output"] = GeminiOutput.model_validate(payload["output"])
                            trace.update(generation_source="cache", provider_seconds=saved["provider_seconds"], reused_from=saved["origin"])
                            return Generation(**payload)
                        started = perf_counter()
                        response = wait_on_quota(lambda: llm.generate(prompt))
                        elapsed = perf_counter() - started
                        trace.update(generation_source="live", provider_seconds=elapsed)
                        newly_requested += 1
                        if response.output is not None or response.model_version is not None:
                            data = asdict(response)
                            data["output"] = response.output.model_dump() if response.output else None
                            db.put("generation_input", identity, {"result": data, "provider_seconds": elapsed, "origin": key})
                        return response

                    pipeline = RagPipeline(retrieve=lambda *_: hits, generate=None if no_api or not gemini.api_key else generate,
                                           model=gemini.model, top_k=TOP_K)
                    result = pipeline.ask(case["question"]).as_dict()
                    cold = db.get("translation", qid) if translate else None
                    local_seconds = retrieval["seconds"]["total"]
                    observed = result["status"] != "not_run"
                    total_warm = local_seconds + max(0, result["total_seconds"] - result["retrieval_seconds"]) if observed else None
                    cold_api = cold["api_seconds"] if cold else None
                    evaluation = grade_answer(case, result)
                    if result["error_code"] in RETRYABLE:
                        db.put("generation_error", f"{key}/{len(db.rows('generation_error')) + 1}",
                               {"id": qid, "architecture": name, "code": result["error_code"], "http_status": result["http_status"]})
                    db.put("generation", key, {
                        **result, **trace, "id": qid, "architecture": name, "evaluation": evaluation,
                        "retrieval_components_seconds": retrieval["seconds"], "total_warm_seconds": total_warm,
                        "total_cold_translation_seconds": total_warm + cold_api - retrieval["seconds"].get("translation", 0)
                        if total_warm is not None and cold_api is not None else None,
                    })
                    print(f"Génération {key} · {evaluation['verdict']} · {trace['generation_source']}", flush=True)
                    if result["error_code"] in API_BLOCKERS or (limit_new and newly_requested >= limit_new):
                        return
    finally:
        export_generation(db, cases, metadata, output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FinRAG figé, mesures avec reprise automatique.")
    parser.add_argument("phase", choices=("retrieve", "generate"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", action="store_true", help="Exécute quatre cas présélectionnés.")
    selection.add_argument("--ragas-sample", action="store_true", help="Priorise les huit cas stratifiés pour RAGAS.")
    parser.add_argument("--offline", action="store_true", help="N'exécute aucun nouvel appel Gemini.")
    parser.add_argument("--limit-new", type=int, help="Nombre maximum de nouveaux appels logiques de génération.")
    args = parser.parse_args()
    if args.limit_new is not None and args.limit_new < 1:
        parser.error("--limit-new doit être positif.")

    cases, digest = load_benchmark()
    settings, gemini = Settings.from_env(), GeminiSettings.from_env()
    metadata = audit_settings(settings, gemini, digest)
    db = Checkpoint(DATA / "benchmark_state.sqlite", freeze_key(metadata))
    sample = stratified_sample(cases)
    if args.phase == "retrieve":
        write_report(DATA / "ragas_sample.json", {"dataset_sha256": digest, "ids": sample, "selection": "one_per_language_and_category"})
    selected_ids = PILOT if args.pilot else sample if args.ragas_sample else None
    selected = [case for case in cases if selected_ids is None or case["id"] in selected_ids]
    if args.phase == "generate" and selected_ids is None:
        strata = defaultdict(list)
        for case in selected:
            strata[case["category"], case["language"]].append(case)
        selected = [case for layer in zip_longest(*strata.values()) for case in layer if case is not None]
    output = settings.processed_dir / f"benchmark_{'retrieval' if args.phase == 'retrieve' else 'generation'}.json"
    if args.phase == "retrieve":
        run_retrieval(cases, selected, settings, gemini, metadata, db, output, args.offline)
    else:
        run_generation(cases, selected, gemini, metadata, db, output, args.offline, args.limit_new)


if __name__ == "__main__":
    main()
