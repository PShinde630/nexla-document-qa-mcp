"""Typed models used across the document Q&A pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    document_id: str
    document_name: str
    document_path: Path
    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str


@dataclass(frozen=True, slots=True)
class RetrievedSource:
    source_id: str
    chunk_id: str
    document_name: str
    page_number: int
    text: str
    relevance_score: float


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    answer: str
    cited_source_ids: tuple[str, ...]
    insufficient_evidence: bool = False


@dataclass(frozen=True, slots=True)
class SourceCitation:
    source_id: str
    document: str
    page: int
    excerpt: str


@dataclass(frozen=True, slots=True)
class QueryResult:
    answer: str
    sources: tuple[SourceCitation, ...]


@dataclass(frozen=True, slots=True)
class IngestionReport:
    documents: int
    pages: int
    chunks: int
    embeddings: int
    stored_records: int
    collection_name: str
