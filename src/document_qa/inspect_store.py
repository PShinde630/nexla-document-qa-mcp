"""Read-only CLI for inspecting records persisted in ChromaDB."""

from __future__ import annotations

import argparse
import sys

import chromadb
import numpy as np

from document_qa.config import Settings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect a few records from the persistent Chroma collection."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of stored records to display.",
    )
    parser.add_argument(
        "--text-characters",
        type=int,
        default=500,
        help="Maximum number of text characters displayed per record.",
    )
    parser.add_argument(
        "--vector-values",
        type=int,
        default=8,
        help="Number of leading embedding values displayed per record.",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _build_parser().parse_args()
    if args.limit <= 0:
        raise SystemExit("--limit must be greater than zero.")
    if args.text_characters <= 0:
        raise SystemExit("--text-characters must be greater than zero.")
    if args.vector_values <= 0:
        raise SystemExit("--vector-values must be greater than zero.")

    settings = Settings.from_env()
    client = chromadb.PersistentClient(path=str(settings.chroma_dir.resolve()))
    try:
        collection = client.get_collection(settings.chroma_collection)
    except Exception as exc:
        raise SystemExit(
            f"Collection '{settings.chroma_collection}' is unavailable: {exc}"
        ) from exc

    total = collection.count()
    if total == 0:
        raise SystemExit(f"Collection '{settings.chroma_collection}' is empty.")

    result = collection.get(
        limit=min(args.limit, total),
        include=["documents", "metadatas", "embeddings"],
    )
    ids = result["ids"]
    documents = result["documents"] or []
    metadatas = result["metadatas"] or []
    embeddings = result["embeddings"]

    print("=" * 80)
    print("CHROMADB INSPECTION")
    print("=" * 80)
    print(f"Database: {settings.chroma_dir.resolve()}")
    print(f"Collection: {settings.chroma_collection}")
    print(f"Total records: {total}")
    print(f"Showing: {len(ids)}")

    for number, (chunk_id, text, metadata, embedding) in enumerate(
        zip(ids, documents, metadatas, embeddings, strict=True),
        start=1,
    ):
        vector = np.asarray(embedding, dtype=np.float32)
        preview = ", ".join(
            f"{value:.6f}" for value in vector[: args.vector_values]
        )
        text_preview = text[: args.text_characters]
        if len(text) > args.text_characters:
            text_preview += "..."

        print("\n" + "-" * 80)
        print(f"RECORD {number}")
        print("-" * 80)
        print(f"Chunk ID: {chunk_id}")
        print(f"Document ID: {metadata['document_id']}")
        print(f"Document: {metadata['document_name']}")
        print(f"Page: {metadata['page_number']}")
        print(f"Chunk index: {metadata['chunk_index']}")
        print(f"Embedding dimension: {vector.size}")
        print(f"Embedding norm: {np.linalg.norm(vector):.6f}")
        print(
            f"First {min(args.vector_values, vector.size)} values: [{preview}]"
        )
        print("Text:")
        print(text_preview)


if __name__ == "__main__":
    main()
