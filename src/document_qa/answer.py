"""CLI for asking grounded questions against the indexed PDFs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from document_qa.config import ConfigurationError, Settings
from document_qa.embeddings import SentenceTransformerEmbedder
from document_qa.llm import GeminiAnswerGenerator
from document_qa.query_service import QueryService
from document_qa.retrieval_service import RetrievalService
from document_qa.vector_store import ChromaVectorStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Answer a question using evidence from the indexed PDFs."
    )
    parser.add_argument("question", help="Question to answer.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load the embedding model only from the local cache.",
    )
    parser.add_argument(
        "--excerpt-characters",
        type=int,
        default=300,
        help="Maximum characters shown for each cited passage.",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _build_parser().parse_args()
    if args.excerpt_characters <= 0:
        raise SystemExit("--excerpt-characters must be greater than zero.")

    os.environ.setdefault("HF_HOME", str(Path(".model-cache").resolve()))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    try:
        settings = Settings.from_env()
        if settings.llm_provider != "gemini":
            raise ConfigurationError(
                "The answer command currently requires LLM_PROVIDER=gemini."
            )
        if not settings.gemini_api_key:
            raise ConfigurationError("GEMINI_API_KEY is not configured.")

        retriever = RetrievalService(
            SentenceTransformerEmbedder(settings.embedding_model),
            ChromaVectorStore(
                settings.chroma_dir,
                settings.chroma_collection,
            ),
            candidate_k=settings.retrieval_candidate_k,
            context_k=settings.retrieval_context_k,
            min_relevance_score=settings.retrieval_min_score,
        )
        generator = GeminiAnswerGenerator(
            settings.gemini_api_key,
            settings.gemini_model,
        )
        result = QueryService(
            retriever,
            generator,
            excerpt_characters=args.excerpt_characters,
        ).query(args.question)
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print("=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(result.answer)
    print("\n" + "=" * 80)
    print("SOURCES")
    print("=" * 80)
    if not result.sources:
        print("No sources cited because the indexed evidence was insufficient.")
        return
    for source in result.sources:
        print(f"\n[{source.source_id}] {source.document}, page {source.page}")
        print(source.excerpt)


if __name__ == "__main__":
    main()
