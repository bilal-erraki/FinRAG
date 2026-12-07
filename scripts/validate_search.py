import argparse
from dataclasses import asdict, dataclass
import json
import re
from statistics import median
from time import perf_counter

from src.config import Settings
from src.embeddings import get_embedder
from src.retrieval import SearchHit, search_index
from src.vector_store import open_store


@dataclass(frozen=True)
class SearchCase:
    question: str
    paraphrase: str
    expected: str
    filename: str
    pages: tuple[int, ...]
    evidence: str

    def matches(self, hit: SearchHit) -> bool:
        return (hit.filename == self.filename and hit.page in self.pages
                and re.search(self.evidence, hit.text, re.IGNORECASE) is not None)


CASES = (
    SearchCase(
        "Quelles étaient les ventes nettes des services d’Apple en 2024 ?",
        "Quel chiffre d’affaires Apple a-t-elle tiré de ses prestations de services en 2024 ?",
        "96 169 millions USD", "apple-2024-10k.pdf", (26, 32, 38),
        r"\bServices\s+(?:\(1\)\s+)?\$?\s*96,169\b",
    ),
    SearchCase(
        "Quel était le taux de marge brute des services d’Apple en 2024 ?",
        "Chez Apple, quel pourcentage des ventes de services restait après leurs coûts directs en 2024 ?",
        "73,9 %", "apple-2024-10k.pdf", (27,), r"\bServices\s+73\.9\s*%",
    ),
    SearchCase(
        "De quel pourcentage les ventes d’AWS ont-elles augmenté chez Amazon en 2024 ?",
        "À quel rythme le chiffre d’affaires de la branche cloud Amazon Web Services a-t-il progressé en 2024 ?",
        "+19 % sur un an", "amazon-2024-annual-report.pdf", (2, 36, 37),
        r"\bAWS\s+(?:(?:revenue|sales)\s+increased\s+19\s*%|13\s+19\b)",
    ),
    SearchCase(
        "Quelle était la marge opérationnelle d’Amazon en 2024 ?",
        "Quel taux de rentabilité d’exploitation Amazon a-t-elle indiqué pour 2024 ?",
        "10,8 %", "amazon-2024-annual-report.pdf", (2,), r"\boperating\s+margin\s+of\s+10\.8\s*%",
    ),
    SearchCase(
        "Combien Alphabet a-t-elle dépensé pour racheter ses actions en 2024 ?",
        "Quel montant Alphabet a-t-elle consacré à l’acquisition de ses propres titres en 2024 ?",
        "62,0 milliards USD", "alphabet-2024-10k.pdf", (36, 44, 82, 83), r"\$\s*62\.0\s+billion",
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mesure la recherche sur cinq questions et leurs reformulations.")
    parser.add_argument(
        "--diagnose-misses", action="store_true",
        help="Mesure aussi le rang des passages attendus hors du top_k.",
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    start = perf_counter()
    runs = []
    misses = []
    with open_store(settings) as store:
        embedder = get_embedder(settings.device, settings.cpu_threads)
        startup_seconds = perf_counter() - start
        for case in CASES:
            for wording, question in (("originale", case.question), ("reformulation", case.paraphrase)):
                start = perf_counter()
                hits = search_index(question, settings.top_k, store, embedder)
                elapsed = perf_counter() - start
                rank = next((i for i, hit in enumerate(hits, 1) if case.matches(hit)), None)
                run = {
                    "question": question, "wording": wording, "expected": case.expected,
                    "first_relevant_rank": rank, "seconds": elapsed,
                    "hits": [{**asdict(hit), "citation_url": hit.citation_url} for hit in hits],
                }
                runs.append(run)
                if rank is None:
                    misses.append((case, run))
                print(f"Rang {str(rank):>4} | {elapsed:.3f} s | {question}")

        depth = store.count() if args.diagnose_misses and misses else 0
        if depth > settings.top_k:
            for case, run in misses:
                start = perf_counter()
                hits = search_index(run["question"], depth, store, embedder)
                elapsed = perf_counter() - start
                match = next(((rank, hit) for rank, hit in enumerate(hits, 1) if case.matches(hit)), None)
                run["diagnostic"] = {"depth": depth, "seconds": elapsed, "rank": None, "hit": None}
                if match:
                    rank, hit = match
                    run["diagnostic"].update(rank=rank, hit={**asdict(hit), "citation_url": hit.citation_url})
                    print(f"Rang hors top {settings.top_k} : {rank} | {run['question']}")

    found = sum(run["first_relevant_rank"] is not None for run in runs)
    data = {
        "top_k": settings.top_k, "startup_seconds": startup_seconds,
        "median_search_seconds": median(run["seconds"] for run in runs),
        "hit_count": found, "query_count": len(runs), "runs": runs,
    }
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    path = settings.processed_dir / "search_validation.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Passage attendu dans le top {settings.top_k} pour {found}/{len(runs)} requêtes. Détails : {path}")


if __name__ == "__main__":
    main()
