"""CLI for inspecting semantic retrieval from the persistent index."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from document_qa.config import Settings
from document_qa.embeddings import SentenceTransformerEmbedder
from document_qa.retrieval_service import RetrievalService
from document_qa.vector_store import ChromaVectorStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search indexed PDF chunks using a natural-language question."
    )
    parser.add_argument("question", help="Question or search request.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load the embedding model only from the local cache.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override the configured number of final results.",
    )
    parser.add_argument(
        "--text-characters",
        type=int,
        default=700,
        help="Maximum text characters displayed per result.",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _build_parser().parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be greater than zero.")
    if args.text_characters <= 0:
        raise SystemExit("--text-characters must be greater than zero.")

    os.environ.setdefault("HF_HOME", str(Path(".model-cache").resolve()))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    settings = Settings.from_env()
    context_k = args.limit or settings.retrieval_context_k
    candidate_k = max(settings.retrieval_candidate_k, context_k)
    service = RetrievalService(
        SentenceTransformerEmbedder(settings.embedding_model),
        ChromaVectorStore(settings.chroma_dir, settings.chroma_collection),
        candidate_k=candidate_k,
        context_k=context_k,
        min_relevance_score=settings.retrieval_min_score,
    )
    results = service.retrieve(args.question)

    print("=" * 80)
    print("SEMANTIC SEARCH")
    print("=" * 80)
    print(f"Question: {args.question}")
    print(f"Results: {len(results)}")
    for result in results:
        text = result.text[: args.text_characters]
        if len(result.text) > args.text_characters:
            text += "..."
        print("\n" + "-" * 80)
        print(f"{result.source_id}")
        print("-" * 80)
        print(f"Score: {result.relevance_score:.4f}")
        print(f"Document: {result.document_name}")
        print(f"Page: {result.page_number}")
        print(f"Chunk ID: {result.chunk_id}")
        print("Text:")
        print(text)


if __name__ == "__main__":
    main()
