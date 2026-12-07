import json
from pathlib import Path


PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
REPORT_FILES = ("benchmark_retrieval.json", "benchmark_generation.json", "ragas_evaluation.json")
PUBLIC_SUMMARY = "evaluation_summary.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate_results(directory: Path = PROCESSED) -> dict:
    """Projette les résultats existants sans passages, questions ou sorties d’API."""
    retrieval, generation, ragas = (read_json(directory / name) for name in REPORT_FILES)
    hashes = {report["configuration"]["dataset_sha256"] for report in (retrieval, generation, ragas)}
    if len(hashes) != 1 or generation.get("blocking_error") or ragas.get("blocking_error"):
        raise ValueError("Rapports incompatibles ou incomplets.")

    architectures = {}
    for name, config in retrieval["configurations"].items():
        gen = generation["configurations"][name]
        groups = {}
        for axis in ("by_language", "by_category"):
            groups[axis] = {}
            for group, metrics in config[axis].items():
                group_gen = gen[axis][group]
                groups[axis][group] = {
                    "hit_5": metrics["hit_rate"]["5"], "mrr_5": metrics["mrr_5"],
                    "all_proofs_5": metrics["all_proofs_5"],
                    "answerable": group_gen["answerable_evaluated"], "unanswerable": group_gen["unanswerable_evaluated"],
                    "verdicts": group_gen["reviewed_verdicts"],
                }
        temperatures = config["by_language"]["fr"]["latency_seconds"]
        architectures[name] = {**groups, "components": config["summary"]["latency_seconds"],
                               "french_translation_cached": temperatures.get("translation"),
                               "generation": gen["summary"]["generation_seconds"],
                               "ragas": ragas["configurations"][name]["summary"]["metrics"]}
    translation = retrieval["translation"]
    return {
        "dataset_sha256": hashes.pop(),
        "architectures": architectures,
        "translation": {key: translation[key] for key in ("without_cache_seconds", "tokens", "estimated_cost_usd")},
        "ragas_sample_size": len(ragas["sample_ids"]), "ragas_version": ragas["configuration"]["ragas"],
        "ragas_judge": ragas["configuration"]["judge_model"], "ragas_usage": ragas["judge_usage"],
    }


def read_aggregates(directory: Path = PROCESSED) -> dict:
    if all((directory / name).exists() for name in REPORT_FILES):
        return aggregate_results(directory)
    return read_json(directory / PUBLIC_SUMMARY)


if __name__ == "__main__":
    summary = aggregate_results()
    (PROCESSED / PUBLIC_SUMMARY).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
