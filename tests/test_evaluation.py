from copy import deepcopy
from hashlib import sha256

import pytest

from scripts.evaluate_benchmark import retrieval_summary, wait_on_quota
from scripts.evaluate_ragas import metric_summary
from src.evaluation.answers import grade_answer, numeric_checks
from src.evaluation.benchmark import BENCHMARK, Checkpoint, evidence, latency, load_benchmark, stratified_sample


@pytest.fixture
def benchmark():
    return load_benchmark()[0]


def test_dataset_counts_proof_groups_and_prespecified_sample(benchmark):
    assert len(benchmark) == 50 and len({r["question"] for r in benchmark}) == 50
    assert sum(row["language"] == "fr" for row in benchmark) == 25
    assert sum(row["answerable"] for row in benchmark) == 40
    assert len(stratified_sample(benchmark)) == 8
    selected = {row["id"]: row for row in benchmark}
    strata = {(selected[qid]["category"], selected[qid]["language"]) for qid in stratified_sample(benchmark)}
    assert len(strata) == 8
    for row in benchmark:
        assert bool(row["proof_groups"]) == row["answerable"]
        assert not row["reference_exhaustive"]
        assert bool(row["formula"]) == (row["category"] == "calculation")
        for group in row["proof_groups"]:
            assert all(p["page"] > 0 and p["source_url"].endswith(f"#page={p['page']}") for p in group["alternatives"])


def test_tampered_benchmark_rejected(tmp_path):
    path = tmp_path / BENCHMARK.name
    path.write_bytes(BENCHMARK.read_bytes())
    path.with_suffix(".sha256").write_text(sha256(path.read_bytes()).hexdigest(), encoding="ascii")
    assert load_benchmark(path)[0]
    path.write_bytes(path.read_bytes().replace(b"Apple", b"Fake", 1))
    with pytest.raises(ValueError, match="SHA-256"):
        load_benchmark(path)


def test_some_and_all_evidence_with_alternatives(benchmark):
    case = next(row for row in benchmark if row["id"] == "P01")
    apple, alphabet = case["proof_groups"]
    first = apple["alternatives"][1]["chunk_id"]
    second = alphabet["alternatives"][0]["chunk_id"]
    assert evidence(case, ["unrelated", first])["best_rank"] == 2
    assert evidence(case, ["unrelated", first])["all_rank"] is None
    assert evidence(case, [first, "unrelated", first, second])["all_rank"] == 4


@pytest.mark.parametrize("text,language", [
    ("93 736 millions de dollars [S1]", "fr"), ("93,736 milliards USD", "fr"),
    ("$93.736 billion", "en"), ("93,736 million U.S. dollars [S1]", "en"),
    ("USD 93,736 million", "en"), ("93,736 USD million", "en"), ("$93.736B", "en"), ("$93,736M", "en"),
])
def test_numeric_equivalents(text, language):
    case = {"language": language, "expected_values": [{"value": "93736", "unit": "USD_million", "tolerance": "0"}]}
    assert numeric_checks(text, case)[0]["match"] is not None


@pytest.mark.parametrize("text", ["93 736 %", "93 736 millions EUR", "93736", "93 736 millions de dollars canadiens"])
def test_invalid_units_do_not_match(text):
    case = {"language": "fr", "expected_values": [{"value": "93736", "unit": "USD_million", "tolerance": "0"}]}
    assert numeric_checks(text, case)[0]["match"] is None


def test_numeric_ratio_tolerance_and_joint_unit():
    ratio = {"language": "en", "expected_values": [{"value": "0.87", "unit": "ratio", "tolerance": "0.005"}]}
    assert numeric_checks("86.73%", ratio)[0]["match"]
    assert not numeric_checks("87x", ratio)[0]["match"]
    compare = {"language": "en", "expected_values": [{"value": n, "unit": "USD_million", "tolerance": "0"} for n in ("1000", "2000")]}
    assert all(result["match"] for result in numeric_checks("1,000 and 2,000 million USD [S1]", compare))


def test_generation_proof_is_necessary_and_api_error_is_not_a_refusal(benchmark):
    case = next(row for row in benchmark if row["id"] == "D02")
    passage = case["proof_groups"][0]["alternatives"][0]
    response = {"status": "answered", "answer": "Apple reported $93.736 billion [S1].", "citations": [{"id": "S1"}],
                "retrieved_passages": [{"citation_id": "S1", "chunk_id": passage["chunk_id"]}]}
    assert grade_answer(case, response)["verdict"] == "correct"
    wrong = deepcopy(response)
    wrong["retrieved_passages"][0]["chunk_id"] = "irrelevant"
    assert grade_answer(case, wrong)["verdict"] == "incorrect_accepted"
    assert grade_answer(case, {"status": "insufficient_evidence"})["verdict"] == "unjustified_refusal"
    out = next(row for row in benchmark if not row["answerable"])
    assert grade_answer(out, {"status": "insufficient_evidence"})["verdict"] == "correct_refusal"
    assert grade_answer(out, {"status": "api_error"})["verdict"] == "generation_error"


def test_recall_is_only_calculated_on_exhaustive_references(benchmark):
    c = next(row for row in benchmark if row["id"] == "P01")
    ids = [g["alternatives"][0]["chunk_id"] for g in c["proof_groups"]]
    r = {"id": c["id"], "available": True, "seconds": {"total": 0.1}, "evidence": evidence(c, ids[:1]),
         "candidate_evidence": evidence(c, ids), "truncated_pairs": 0}
    summary = retrieval_summary([r], {c["id"]: c})
    assert summary["hit_rate"]["5"] == 1 and summary["all_proofs_5"] == 0
    assert summary["candidate_all_proofs"] == 1 and summary["annotated_recall_5"] is None
    assert retrieval_summary([r], {c["id"]: {**c, "reference_exhaustive": True}})["annotated_recall_5"] == 0.5


def test_metric_missing_excluded_and_true_zero_kept():
    rows = [{"score": 0.0, "reason": None, "eligible": True}, {"score": 1.0, "reason": None, "eligible": True},
            {"score": None, "reason": "quota", "eligible": True}, {"score": None, "reason": "refused", "eligible": False}]
    result = metric_summary(rows)
    assert result == {"mean": 0.5, "scored": 2, "total": 4, "eligible": 3, "missing": {"quota": 1, "refused": 1}}
    assert latency([None])["median"] is None and latency([1.0, 2.0])["p95"] == pytest.approx(1.95)


def test_checkpoint_resume_and_namespace(tmp_path):
    db = tmp_path / "state.sqlite"
    Checkpoint(db, "frozen").put("generation", "D01/vector", {"status": "answered"})
    resumed = Checkpoint(db, "frozen")
    assert resumed.get("generation", "D01/vector") == {"status": "answered"}
    assert Checkpoint(db, "new_prompt").rows("generation") == {}
    resumed.put("generation", "D01/vector", {"status": "corrected"})
    assert resumed.rows("generation") == {"D01/vector": {"status": "corrected"}}


def test_quota_wrapper_accepts_native_sdk_response():
    from google.genai.types import GenerateContentResponse

    native = GenerateContentResponse()
    assert wait_on_quota(lambda: native) is native
