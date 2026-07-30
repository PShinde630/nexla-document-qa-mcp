"""Persistent ChromaDB storage for document chunks and embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from document_qa.models import DocumentChunk, RetrievedSource


class VectorStoreError(RuntimeError):
    """Raised when vector data cannot be stored or queried safely."""


class ChromaVectorStore:
    """Manage one local cosine-similarity ChromaDB collection."""

    def __init__(self, path: Path, collection_name: str) -> None:
        if not collection_name.strip():
            raise ValueError("collection_name cannot be empty.")

        self.path = path.resolve()
        self.collection_name = collection_name.strip()
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            self._client = chromadb.PersistentClient(path=str(self.path))
            self._collection = self._get_or_create_collection()
        except Exception as exc:
            raise VectorStoreError(f"Unable to open ChromaDB: {exc}") from exc

    def _get_or_create_collection(self) -> Collection:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def reset_collection(self) -> None:
        """Delete and recreate only this vector store's managed collection."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception as exc:
            # Chroma raises when the collection does not exist. Other collections
            # must never be touched while recovering this managed collection.
            if "does not exist" not in str(exc).lower():
                raise VectorStoreError(
                    f"Unable to reset collection '{self.collection_name}': {exc}"
                ) from exc
        self._collection = self._get_or_create_collection()

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
        *,
        batch_size: int = 64,
    ) -> int:
        """Persist chunks and their matching embeddings in deterministic batches."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                "Chunk and embedding counts must match "
                f"({len(chunks)} chunks, {len(embeddings)} embeddings)."
            )
        if not chunks:
            raise VectorStoreError("Cannot store an empty chunk collection.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        dimensions = {len(vector) for vector in embeddings}
        if len(dimensions) != 1 or 0 in dimensions:
            raise VectorStoreError(
                "All embeddings must have one consistent non-zero dimension."
            )

        try:
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embeddings = embeddings[start : start + batch_size]
                self._collection.upsert(
                    ids=[chunk.chunk_id for chunk in batch_chunks],
                    documents=[chunk.text for chunk in batch_chunks],
                    embeddings=[list(vector) for vector in batch_embeddings],
                    metadatas=[
                        {
                            "document_id": chunk.document_id,
                            "document_name": chunk.document_name,
                            "page_number": chunk.page_number,
                            "chunk_index": chunk.chunk_index,
                        }
                        for chunk in batch_chunks
                    ],
                )
        except Exception as exc:
            raise VectorStoreError(f"Unable to store document chunks: {exc}") from exc
        return len(chunks)

    def query(
        self,
        query_embedding: Sequence[float],
        *,
        n_results: int,
    ) -> list[RetrievedSource]:
        """Return nearest chunks with trusted metadata and cosine relevance."""
        if not query_embedding:
            raise VectorStoreError("Query embedding cannot be empty.")
        if n_results <= 0:
            raise ValueError("n_results must be greater than zero.")
        if self.count == 0:
            raise VectorStoreError("The ChromaDB collection is empty.")

        result_count = min(n_results, self.count)
        try:
            result = self._collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=result_count,
                include=["documents", "metadatas", "distances"],
            )
            ids = result["ids"][0]
            documents = (result["documents"] or [[]])[0]
            metadatas = (result["metadatas"] or [[]])[0]
            distances = (result["distances"] or [[]])[0]
        except Exception as exc:
            raise VectorStoreError(f"Unable to query document chunks: {exc}") from exc

        sources: list[RetrievedSource] = []
        for rank, (chunk_id, text, metadata, distance) in enumerate(
            zip(ids, documents, metadatas, distances, strict=True),
            start=1,
        ):
            sources.append(
                RetrievedSource(
                    source_id=f"S{rank}",
                    chunk_id=chunk_id,
                    document_name=str(metadata["document_name"]),
                    page_number=int(metadata["page_number"]),
                    text=text,
                    relevance_score=max(-1.0, min(1.0, 1.0 - float(distance))),
                )
            )
        return sources
