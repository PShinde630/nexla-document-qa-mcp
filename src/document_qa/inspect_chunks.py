"""CLI for inspecting PDF extraction and chunk boundaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from document_qa.chunker import chunk_pages
from document_qa.config import Settings
from document_qa.embeddings import SentenceTransformerEmbedder
from document_qa.models import DocumentChunk
from document_qa.pdf_parser import PdfExtractionError, extract_pdf_pages


def _word_count(text: str) -> int:
    return len(text.split())


def _overlap_words(
    previous: DocumentChunk | None,
    current: DocumentChunk,
    *,
    maximum: int,
) -> list[str]:
    if previous is None or previous.page_number != current.page_number:
        return []

    previous_words = previous.text.split()
    current_words = current.text.split()
    upper_bound = min(maximum, len(previous_words), len(current_words))
    for size in range(upper_bound, 0, -1):
        if previous_words[-size:] == current_words[:size]:
            return current_words[:size]
    return []


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect extracted text and chunks for one PDF."
    )
    parser.add_argument("pdf", type=Path, help="Path to the PDF to inspect.")
    parser.add_argument(
        "--page",
        type=int,
        default=1,
        help="One-based page number whose text and chunks should be displayed.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Show document and per-page counts without printing chunk contents.",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _build_parser().parse_args()
    settings = Settings.from_env()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)

    try:
        pages = extract_pdf_pages(args.pdf)
    except PdfExtractionError as exc:
        raise SystemExit(str(exc)) from exc

    chunks = chunk_pages(
        pages,
        tokenizer=embedder.tokenizer,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    page_chunks = [chunk for chunk in chunks if chunk.page_number == args.page]
    selected_page = next(
        (page for page in pages if page.page_number == args.page),
        None,
    )

    print("=" * 80)
    print(f"DOCUMENT: {args.pdf.name}")
    print(f"EXTRACTED PAGES: {len(pages)}")
    print(f"TOTAL CHUNKS: {len(chunks)}")
    print(f"CHUNK SIZE LIMIT: {settings.chunk_size_tokens} model tokens")
    print(f"OVERLAP LIMIT: {settings.chunk_overlap_tokens} model tokens")
    print("=" * 80)
    print("PER-PAGE SUMMARY")
    for page in pages:
        count = sum(chunk.page_number == page.page_number for chunk in chunks)
        print(
            f"Page {page.page_number:>2}: "
            f"extracted_words={_word_count(page.text):>4}, chunks={count}"
        )

    if args.summary_only:
        return
    if selected_page is None:
        available = ", ".join(str(page.page_number) for page in pages)
        raise SystemExit(
            f"Page {args.page} has no extractable text. Available pages: {available}"
        )

    print("\n" + "=" * 80)
    print(
        f"EXTRACTED PAGE TEXT: page {args.page} "
        f"({_word_count(selected_page.text)} words)"
    )
    print("=" * 80)
    print(selected_page.text)

    print("\n" + "=" * 80)
    print(f"CHUNKS FOR PAGE {args.page}: {len(page_chunks)}")
    print("=" * 80)
    previous: DocumentChunk | None = None
    for chunk in page_chunks:
        overlap = _overlap_words(
            previous,
            chunk,
            maximum=settings.chunk_overlap_tokens,
        )
        token_count = len(
            embedder.tokenizer.encode(chunk.text, add_special_tokens=True)
        )
        print(
            f"\n--- CHUNK {chunk.chunk_index} | "
            f"words={_word_count(chunk.text)} | "
            f"tokens={token_count} | "
            f"overlap_with_previous={len(overlap)} | "
            f"id={chunk.chunk_id[:12]} ---"
        )
        if overlap:
            print(f"OVERLAP TEXT: {' '.join(overlap)}")
            print("-" * 80)
        print(chunk.text)
        previous = chunk


if __name__ == "__main__":
    main()
