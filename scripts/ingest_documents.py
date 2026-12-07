import argparse
import logging

from src.config import Settings
from src.ingestion import ingest_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexe les rapports financiers listés dans le manifeste.")
    parser.add_argument("--download", action="store_true", help="Télécharge les PDF manquants.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = Settings.from_env()
        stats = ingest_documents(settings, download=args.download)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Erreur d'ingestion : {error}\n")
    print(f"{stats['document_count']} documents, {stats['page_count']} pages, {stats['chunk_count']} chunks.")
    print(f"{stats['vectors_inserted']} nouveaux vecteurs, {stats['vectors_after']} en base.")
    print(f"Durée : {stats['seconds']['total']:.2f} s. Mesures : {settings.processed_dir / 'ingestion_stats.json'}")


if __name__ == "__main__":
    main()
