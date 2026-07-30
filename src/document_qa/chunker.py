"""Paragraph-aware, page-bounded, tokenizer-aware document chunking."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from typing import Protocol

from document_qa.models import DocumentChunk, ExtractedPage


class Tokenizer(Protocol):
    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        verbose: bool = True,
    ) -> list[int]: ...

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str: ...


class ChunkingError(ValueError):
    """Raised when chunking configuration is invalid."""


def _paragraphs(text: str) -> list[str]:
    return [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]


def _chunk_id(page: ExtractedPage, chunk_index: int, text: str) -> str:
    value = f"{page.document_id}|{page.page_number}|{chunk_index}|{text}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _clean_decoded_text(text: str) -> str:
    text = re.sub(r"\s*##", "", text)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_page(
    page: ExtractedPage,
    *,
    tokenizer: Tokenizer,
    chunk_size_tokens: int = 450,
    overlap_tokens: int = 60,
) -> list[DocumentChunk]:
    """Split a page into chunks whose content fits the embedding tokenizer."""
    if chunk_size_tokens <= 0:
        raise ChunkingError("chunk_size_tokens must be greater than zero.")
    if overlap_tokens < 0:
        raise ChunkingError("overlap_tokens cannot be negative.")
    if overlap_tokens >= chunk_size_tokens:
        raise ChunkingError("overlap_tokens must be smaller than chunk_size_tokens.")
    if not page.text.strip():
        return []

    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    segments: list[list[int]] = []
    for paragraph in _paragraphs(page.text):
        tokens = tokenizer.encode(
            paragraph,
            add_special_tokens=False,
            verbose=False,
        )
        segments.extend(
            tokens[index : index + chunk_size_tokens]
            for index in range(0, len(tokens), chunk_size_tokens)
        )

    token_chunks: list[list[int]] = []
    current: list[int] = []
    for segment in segments:
        candidate = current + separator + segment if current else segment
        if current and len(candidate) > chunk_size_tokens:
            token_chunks.append(current)
            available = max(chunk_size_tokens - len(segment) - len(separator), 0)
            overlap = current[-min(overlap_tokens, available) :] if available else []
            current = overlap + separator + segment if overlap else segment
        else:
            current = candidate
    if current:
        token_chunks.append(current)

    chunks: list[DocumentChunk] = []
    for index, token_ids in enumerate(token_chunks):
        text = _clean_decoded_text(
            tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        )
        if not text:
            continue
        chunks.append(
            DocumentChunk(
                chunk_id=_chunk_id(page, index, text),
                document_id=page.document_id,
                document_name=page.document_name,
                page_number=page.page_number,
                chunk_index=index,
                text=text,
            )
        )
    return chunks


def chunk_pages(
    pages: Iterable[ExtractedPage],
    *,
    tokenizer: Tokenizer,
    chunk_size_tokens: int = 450,
    overlap_tokens: int = 60,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for page in pages:
        chunks.extend(
            chunk_page(
                page,
                tokenizer=tokenizer,
                chunk_size_tokens=chunk_size_tokens,
                overlap_tokens=overlap_tokens,
            )
        )
    return chunks
