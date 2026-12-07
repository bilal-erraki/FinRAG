"""Applique les références alternatives contrôlées, sans modifier le benchmark ni rappeler Gemini."""

from copy import deepcopy
from hashlib import sha256
import json

import pymupdf

from scripts.build_benchmark import FACTS, ISSUERS, find_line
from scripts.evaluate_benchmark import audit_settings, export_generation
from scripts.validate_rag import write_report
from src.config import Settings
from src.document_loader import clean_text
from src.evaluation.answers import grade_answer
from src.evaluation.benchmark import DATA, Checkpoint, freeze_key, load_benchmark
from src.llm import GeminiSettings


def main():
    settings, gemini = Settings.from_env(), GeminiSettings.from_env()
    cases, digest = load_benchmark()
    metadata = audit_settings(settings, gemini, digest)
    db = Checkpoint(DATA / "benchmark_state.sqlite", freeze_key(metadata))
    generations = db.rows("generation")
    by_case = {case["id"]: case for case in cases}
    proof = json.loads((DATA / "review_proofs.json").read_text(encoding="utf-8"))
    passages = {p["chunk_id"]: p for row in generations.values() for p in row["retrieved_passages"]}
    alternatives = {}
    for fact_id, annotations in proof.items():
        _, filename, _ = ISSUERS[fact_id[0]]
        _, amount, _, column = FACTS[fact_id]
        with pymupdf.open(settings.raw_dir / filename) as pdf:
            for annotation in annotations:
                chunk = passages.get(annotation["chunk_id"])
                if chunk is None:
                    continue
                page = annotation["page"]
                if chunk["page"] != page or chunk["filename"] != filename:
                    raise ValueError(f"Source alternative incohérente pour {fact_id}, page {page}.")
                excerpt = find_line(chunk["text"], annotation["label"], amount, column)
                official = clean_text(pdf[page - 1].get_text(sort=True))
                if not excerpt or not find_line(official, annotation["label"], amount, column):
                    raise ValueError(f"Source alternative introuvable pour {fact_id}, page {page}.")
                alternatives.setdefault(fact_id, []).append({**annotation, "excerpt": excerpt, "source_url": chunk["citation_url"]})
    reviews = {}
    for key, row in generations.items():
        if row["status"] != "answered":
            continue
        original = grade_answer(by_case[row["id"]], row)
        case = deepcopy(by_case[row["id"]])
        cited_ids = {item["chunk_id"] for item in row["retrieved_passages"] if item["citation_id"] in {c["id"] for c in row["citations"]}}
        additions = []
        for group in case["proof_groups"]:
            confirmed = [alt for alt in alternatives.get(group["fact_id"], []) if alt["chunk_id"] in cited_ids]
            additions.extend(confirmed)
            group["alternatives"].extend(confirmed)
        if additions:
            reviewed = grade_answer(case, row)
            if reviewed["verdict"] != original["verdict"] or reviewed["citations_relevant"] > original["citations_relevant"]:
                reviews[key] = {"answer_sha256": sha256(row["answer"].encode("utf-8")).hexdigest(), "verdict": reviewed["verdict"],
                                "previous_verdict": original["verdict"],
                                "reason": "preuves alternatives contrôlées après le gel du benchmark",
                                "citations_relevant": reviewed["citations_relevant"], "verified_evidence": additions}
    write_report(DATA / "generation_reviews.json", {"dataset_sha256": digest, "reviews": reviews})
    export_generation(db, cases, metadata, settings.processed_dir / "benchmark_generation.json")
    corrected = sum(row["verdict"] != row["previous_verdict"] for row in reviews.values())
    print(f"Revue des sources · {len(reviews)} validations supplémentaires, dont {corrected} verdicts corrigés.")


if __name__ == "__main__":
    main()
