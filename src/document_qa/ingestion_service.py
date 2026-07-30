"""Orchestration for rebuilding the persistent document vector index."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from document_qa.chunker import Tokenizer, chunk_pages
from document_qa.config import Settings
from document_qa.embeddings import SentenceTransformerEmbedder
from document_qa.models import ExtractedPage, IngestionReport
from document_qa.pdf_parser import discover_pdfs, extract_documents
from document_qa.vector_store import ChromaVectorStore


class Embedder(Protocol):
    @property
    def tokenizer(self) -> Tokenizer: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    @property
    def count(self) -> int: ...

    def reset_collection(self) -> None: ...

    def upsert_chunks(self, chunks, embeddings, *, batch_size: int = 64) -> int: ...


class IngestionService:
    """Build a complete index from the PDFs currently present in `data_dir`."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        pdf_discoverer: Callable[[Path], list[Path]] = discover_pdfs,
        page_extractor: Callable[[Sequence[Path]], list[ExtractedPage]] = extract_documents,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or SentenceTransformerEmbedder(
            settings.embedding_model
        )
        self.vector_store = vector_store or ChromaVectorStore(
            settings.chroma_dir,
            settings.chroma_collection,
        )
        self.pdf_discoverer = pdf_discoverer
        self.page_extractor = page_extractor

    def run(self) -> IngestionReport:
        pdfs = self.pdf_discoverer(self.settings.data_dir)
        pages = self.page_extractor(pdfs)
        chunks = chunk_pages(
            pages,
            tokenizer=self.embedder.tokenizer,
            chunk_size_tokens=self.settings.chunk_size_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        if not chunks:
            raise RuntimeError("Document processing produced no chunks.")

        embeddings = self.embedder.embed_documents(
            [chunk.text for chunk in chunks]
        )

        # Preserve the previous valid collection until all expensive preprocessing
        # has succeeded.
        self.vector_store.reset_collection()
        stored = self.vector_store.upsert_chunks(chunks, embeddings)
        if self.vector_store.count != len(chunks):
            raise RuntimeError(
                "Stored record count does not match generated chunk count."
            )

        return IngestionReport(
            documents=len(pdfs),
            pages=len(pages),
            chunks=len(chunks),
            embeddings=len(embeddings),
            stored_records=stored,
            collection_name=self.settings.chroma_collection,
        )
