"""Application service for grounded document questions."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Protocol

from document_qa.models import (
    GeneratedAnswer,
    QueryResult,
    RetrievedSource,
    SourceCitation,
)
from document_qa.retrieval_service import InsufficientEvidenceError

logger = logging.getLogger(__name__)


class SourceRetriever(Protocol):
    def retrieve(self, question: str) -> list[RetrievedSource]: ...


class GroundedAnswerGenerator(Protocol):
    def generate(
        self,
        question: str,
        sources: Sequence[RetrievedSource],
    ) -> GeneratedAnswer: ...


class QueryServiceError(RuntimeError):
    """Raised when a generated answer cannot be mapped to trusted sources."""


class QueryService:
    """Coordinate retrieval, answer generation, and trusted citation mapping."""

    def __init__(
        self,
        retriever: SourceRetriever,
        generator: GroundedAnswerGenerator,
        *,
        excerpt_characters: int = 300,
    ) -> None:
        if excerpt_characters <= 0:
            raise ValueError("excerpt_characters must be greater than zero.")
        self.retriever = retriever
        self.generator = generator
        self.excerpt_characters = excerpt_characters

    def query(self, question: str) -> QueryResult:
        try:
            sources = self.retriever.retrieve(question)
        except InsufficientEvidenceError:
            return self._insufficient_result()
        generated = self.generator.generate(question, sources)
        return self._result_from_generation(generated, sources)

    async def query_async(self, question: str) -> QueryResult:
        """Run retrieval and generation without blocking an async MCP server."""
        import asyncio

        logger.info("Query service: starting asynchronous retrieval")
        try:
            sources = await asyncio.to_thread(self.retriever.retrieve, question)
        except InsufficientEvidenceError:
            return self._insufficient_result()
        logger.info(
            "Query service: retrieval complete with %d sources",
            len(sources),
        )
        generate_async = getattr(self.generator, "generate_async", None)
        if generate_async is None:
            generated = await asyncio.to_thread(
                self.generator.generate,
                question,
                sources,
            )
        else:
            generated = await generate_async(question, sources)
        logger.info(
            "Query service: generation complete with %d cited source IDs",
            len(generated.cited_source_ids),
        )
        return self._result_from_generation(generated, sources)

    @staticmethod
    def _insufficient_result() -> QueryResult:
        return QueryResult(
            answer=(
                "The indexed documents do not contain enough information "
                "to answer this question."
            ),
            sources=(),
        )

    def _result_from_generation(
        self,
        generated: GeneratedAnswer,
        sources: Sequence[RetrievedSource],
    ) -> QueryResult:
        if generated.insufficient_evidence:
            return QueryResult(answer=generated.answer, sources=())

        source_map = {source.source_id: source for source in sources}
        citations: list[SourceCitation] = []
        seen: set[str] = set()
        for source_id in generated.cited_source_ids:
            if source_id in seen:
                continue
            source = source_map.get(source_id)
            if source is None:
                raise QueryServiceError(
                    f"Answer referenced unknown source ID: {source_id}"
                )
            seen.add(source_id)
            citations.append(
                SourceCitation(
                    source_id=source.source_id,
                    document=source.document_name,
                    page=source.page_number,
                    excerpt=self._excerpt(source.text),
                )
            )

        if not citations:
            raise QueryServiceError("A grounded answer must cite at least one source.")
        logger.info(
            "Query service: mapped %d trusted citations",
            len(citations),
        )
        return QueryResult(answer=generated.answer, sources=tuple(citations))

    def _excerpt(self, text: str) -> str:
        normalized = re.sub(r"\s+", " ", text).strip()
        if len(normalized) <= self.excerpt_characters:
            return normalized
        return normalized[: self.excerpt_characters].rstrip() + "..."
