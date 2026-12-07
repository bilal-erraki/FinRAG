from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import median, quantiles

from src.config import ROOT


DATA = ROOT / "data" / "evaluation"
BENCHMARK = DATA / "benchmark.jsonl"
TOP_K = 5
ARCHITECTURES = {"vector": ("vector", False), "hybrid": ("hybrid", False),
                 "hybrid_en": ("hybrid", True), "advanced": ("advanced", False),
                 "advanced_en": ("advanced", True)}
PILOT = ("D01", "P02", "C01", "N02")
SAMPLE_SEED = "finrag-v5/ragas/stratified/v1"
PRICES_USD = {"input_per_million": 0.30, "output_per_million": 2.50}


def freeze_key(data) -> str:
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def load_benchmark(path: Path = BENCHMARK) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if path.with_suffix(".sha256").read_text(encoding="ascii").split()[0] != digest:
        raise ValueError("Le SHA-256 du benchmark ne correspond pas à la version figée.")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    counts = Counter(row["category"] for row in rows)
    if counts != {"extraction": 20, "comparison": 10, "calculation": 10, "unanswerable": 10}:
        raise ValueError("Répartition du benchmark incorrecte.")
    for key in ("id", "question"):
        if len({row[key].strip().casefold() for row in rows}) != len(rows):
            raise ValueError(f"Doublons dans {key}.")
    for row in rows:
        answerable = row["category"] != "unanswerable"
        if (row["answerable"] != answerable or bool(row["proof_groups"]) != answerable
                or bool(row["expected_values"]) != answerable):
            raise ValueError(f"Références incohérentes pour {row['id']}.")
        if any(not group["alternatives"] for group in row["proof_groups"]):
            raise ValueError(f"Groupe de preuves vide pour {row['id']}.")
    return rows, digest


def stratified_sample(rows: list[dict]) -> list[str]:
    strata = defaultdict(list)
    for row in rows:
        strata[row["category"], row["language"]].append(row["id"])
    return [min(stratum, key=lambda qid: freeze_key([SAMPLE_SEED, qid])) for _, stratum in sorted(strata.items())]


def evidence(case: dict, passage_ids: list[str]) -> dict:
    ranks = {chunk: i for i, chunk in reversed(list(enumerate(passage_ids, 1)))}
    group_ranks = {}
    for group in case["proof_groups"]:
        matching = [ranks[alt["chunk_id"]] for alt in group["alternatives"] if alt["chunk_id"] in ranks]
        group_ranks[group["fact_id"]] = min(matching, default=None)
    found = [rank for rank in group_ranks.values() if rank is not None]
    return {"best_rank": min(found, default=None), "all_rank": max(found) if found and len(found) == len(group_ranks) else None,
            "group_ranks": group_ranks, "groups_found": len(found), "groups_required": len(group_ranks)}


def latency(values) -> dict:
    items = [value for value in values if value is not None]
    if not items:
        return {"n": 0, "median": None, "p95": None}
    return {"n": len(items), "median": median(items), "p95": quantiles(items, n=100, method="inclusive")[94]
            if len(items) > 1 else items[0]}


def sum_tokens(records) -> dict:
    counts = Counter()
    for record in records:
        counts.update(record or {})
    return dict(counts)


def cost(tokens: dict, *, flash_lite: bool = True) -> float | None:
    if not tokens or not flash_lite or "prompt_token_count" not in tokens:
        return None
    input_tokens = tokens["prompt_token_count"]
    output_tokens = tokens.get("total_token_count", input_tokens + tokens.get("candidates_token_count", 0)) - input_tokens
    return (input_tokens * PRICES_USD["input_per_million"] + output_tokens * PRICES_USD["output_per_million"]) / 1_000_000


class Checkpoint:
    """Chaque écriture est une transaction SQLite, y compris les réponses exactes mises en cache."""

    def __init__(self, path: Path, namespace: str) -> None:
        self.path, self.namespace = path, namespace
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS records (namespace TEXT, phase TEXT, id TEXT, payload TEXT, "
                       "PRIMARY KEY (namespace, phase, id))")

    def get(self, phase: str, key: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM records WHERE namespace=? AND phase=? AND id=?",
                             (self.namespace, phase, key)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, phase: str, key: str, payload: dict) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?)",
                       (self.namespace, phase, key, json.dumps(payload, ensure_ascii=False, allow_nan=False)))

    def rows(self, phase: str) -> dict[str, dict]:
        with closing(sqlite3.connect(self.path)) as db:
            return {key: json.loads(payload) for key, payload in db.execute(
                "SELECT id,payload FROM records WHERE namespace=? AND phase=? ORDER BY rowid", (self.namespace, phase)
            )}
