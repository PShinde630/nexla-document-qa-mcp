"""CLI for validating token-safe chunks and their real embedding vectors."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from document_qa.chunker import chunk_pages
from document_qa.config import Settings
from document_qa.embeddings import SentenceTransformerEmbedder
from document_qa.pdf_parser import discover_pdfs, extract_documents


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect BGE token counts, vectors, and semantic similarity."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load the embedding model only from the existing local cache.",
    )
    parser.add_argument(
        "--preview-values",
        type=int,
        default=8,
        help="Number of values to show from the first chunk vector.",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _build_parser().parse_args()
    if args.preview_values <= 0:
        raise SystemExit("--preview-values must be greater than zero.")
    os.environ.setdefault("HF_HOME", str(Path(".model-cache").resolve()))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    settings = Settings.from_env()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    pdfs = discover_pdfs(settings.data_dir)
    pages = extract_documents(pdfs)
    chunks = chunk_pages(
        pages,
        tokenizer=embedder.tokenizer,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )

    token_counts = [
        len(embedder.tokenizer.encode(chunk.text, add_special_tokens=True))
        for chunk in chunks
    ]
    vectors = np.asarray(
        embedder.embed_documents([chunk.text for chunk in chunks]),
        dtype=np.float32,
    )
    norms = np.linalg.norm(vectors, axis=1)

    examples = [
        "knowledge graphs improve factual language generation",
        "structured external knowledge helps models produce correct facts",
        "the weather forecast predicts heavy rain tomorrow",
    ]
    example_vectors = np.asarray(embedder.embed_documents(examples))
    related_score = float(example_vectors[0] @ example_vectors[1])
    unrelated_score = float(example_vectors[0] @ example_vectors[2])

    first = chunks[0]
    preview = ", ".join(
        f"{value:.6f}" for value in vectors[0][: args.preview_values]
    )

    print("=" * 80)
    print("EMBEDDING INSPECTION")
    print("=" * 80)
    print(f"Model: {settings.embedding_model}")
    print(f"Model token limit: {embedder.max_sequence_length}")
    print(f"Configured chunk limit: {settings.chunk_size_tokens}")
    print(f"Configured overlap: {settings.chunk_overlap_tokens}")
    print(f"Documents: {len(pdfs)}")
    print(f"Pages: {len(pages)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Token range including special tokens: {min(token_counts)}-{max(token_counts)}")
    print(
        "Chunks over model limit: "
        f"{sum(count > embedder.max_sequence_length for count in token_counts)}"
    )
    print(f"Embedding matrix shape: {vectors.shape}")
    print(f"All values finite: {bool(np.isfinite(vectors).all())}")
    print(f"Vector norm range: {norms.min():.6f}-{norms.max():.6f}")

    print("\nFIRST CHUNK VECTOR")
    print(f"Document: {first.document_name}")
    print(f"Page: {first.page_number}")
    print(f"Chunk ID: {first.chunk_id}")
    print(f"Token count: {token_counts[0]}")
    print(f"First {args.preview_values} of {vectors.shape[1]} values: [{preview}]")

    print("\nSEMANTIC SIMILARITY CHECK")
    print(f"Related sentences: {related_score:.4f}")
    print(f"Unrelated sentences: {unrelated_score:.4f}")
    print(
        "Result: "
        + (
            "PASS - related meaning is closer."
            if related_score > unrelated_score
            else "FAIL - related meaning was not ranked closer."
        )
    )


if __name__ == "__main__":
    main()
