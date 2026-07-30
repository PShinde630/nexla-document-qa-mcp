"""Command-line entry point for rebuilding the document index."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from document_qa.config import Settings
from document_qa.ingestion_service import IngestionService


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    os.environ.setdefault("HF_HOME", str(Path(".model-cache").resolve()))
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    settings = Settings.from_env()
    print("Starting document ingestion...")
    report = IngestionService(settings).run()
    print("\nIngestion completed successfully.")
    print(f"Documents: {report.documents}")
    print(f"Pages: {report.pages}")
    print(f"Chunks: {report.chunks}")
    print(f"Embeddings: {report.embeddings}")
    print(f"Stored records: {report.stored_records}")
    print(f"Collection: {report.collection_name}")
    print(f"Database: {settings.chroma_dir.resolve()}")


if __name__ == "__main__":
    main()
