import argparse
from dataclasses import asdict
import json
from time import perf_counter

from src.retrieval import search_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Recherche sémantique dans les rapports indexés.")
    parser.add_argument("question", help="Question financière à rechercher.")
    parser.add_argument("--top-k", type=int, help="Nombre de passages à retourner.")
    parser.add_argument("--json", action="store_true", help="Écrit les résultats au format JSON.")
    args = parser.parse_args()

    start = perf_counter()
    try:
        hits = search_documents(args.question, args.top_k)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Erreur de recherche : {error}\n")
    elapsed = perf_counter() - start

    if args.json:
        data = [{**asdict(hit), "citation_url": hit.citation_url} for hit in hits]
        print(json.dumps({"seconds": elapsed, "hits": data}, ensure_ascii=True, indent=2))
        return
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit.score:.4f} | {hit.document} | page PDF {hit.page}")
        print(f"{hit.citation_url}\n{hit.text}\n")
    print(f"{len(hits)} résultat(s) en {elapsed:.3f} s, ouverture de l'index et chargement du modèle inclus.")


if __name__ == "__main__":
    main()
