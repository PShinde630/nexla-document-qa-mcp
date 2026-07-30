"""Semantic retrieval over the persistent document chunk collection."""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from document_qa.models import RetrievedSource

logger = logging.getLogger(__name__)


class QueryEmbedder(Protocol):
    def embed_query(self, question: str) -> list[float]: ...


class SearchableVectorStore(Protocol):
    def query(
        self,
        query_embedding: Sequence[float],
        *,
        n_results: int,
    ) -> list[RetrievedSource]: ...


class RetrievalError(ValueError):
    """Raised when a retrieval request is invalid or produces no evidence."""


class InsufficientEvidenceError(RetrievalError):
    """Raised when no retrieved passage meets the evidence quality floor."""


class RetrievalService:
    """Embed questions and select relevant, non-duplicate document chunks."""

    def __init__(
        self,
        embedder: QueryEmbedder,
        vector_store: SearchableVectorStore,
        *,
        candidate_k: int = 12,
        context_k: int = 6,
        max_question_characters: int = 2_000,
        min_relevance_score: float = 0.60,
    ) -> None:
        if candidate_k <= 0 or context_k <= 0:
            raise ValueError("Retrieval limits must be greater than zero.")
        if context_k > candidate_k:
            raise ValueError("context_k cannot exceed candidate_k.")
        if max_question_characters <= 0:
            raise ValueError("max_question_characters must be greater than zero.")
        if not 0.0 <= min_relevance_score <= 1.0:
            raise ValueError("min_relevance_score must be between 0 and 1.")
        self.embedder = embedder
        self.vector_store = vector_store
        self.candidate_k = candidate_k
        self.context_k = context_k
        self.max_question_characters = max_question_characters
        self.min_relevance_score = min_relevance_score

    def retrieve(self, question: str) -> list[RetrievedSource]:
        started = time.perf_counter()
        question = question.strip()
        if not question:
            raise RetrievalError("Question cannot be empty.")
        if len(question) > self.max_question_characters:
            raise RetrievalError(
                "Question exceeds the maximum supported length of "
                f"{self.max_question_characters} characters."
            )

        logger.info("Retrieval: embedding question")
        query_embedding = self.embedder.embed_query(question)
        logger.info(
            "Retrieval: searching %d Chroma candidates",
            self.candidate_k,
        )
        collection_wide = self._is_collection_wide_question(question)
        result_limit = (
            max(self.candidate_k, 30) if collection_wide else self.candidate_k
        )
        candidates = self.vector_store.query(
            query_embedding,
            n_results=result_limit,
        )
        unique_candidates = [
            candidate
            for candidate in self._deduplicate(candidates)
            if candidate.relevance_score >= self.min_relevance_score
            and not self._is_likely_references(candidate.text)
        ]
        if not unique_candidates:
            raise InsufficientEvidenceError(
                "No relevant document evidence met the minimum threshold."
            )
        selected = self._select_context(question, unique_candidates)
        if not selected:
            raise RetrievalError("No relevant document evidence was retrieved.")
        results = [
            replace(source, source_id=f"S{index}")
            for index, source in enumerate(selected, start=1)
        ]
        logger.info(
            "Retrieval: selected %d sources in %.2fs",
            len(results),
            time.perf_counter() - started,
        )
        return results

    def _select_context(
        self,
        question: str,
        candidates: Sequence[RetrievedSource],
    ) -> list[RetrievedSource]:
        collection_wide = self._is_collection_wide_question(question)
        context_limit = max(self.context_k, 10) if collection_wide else self.context_k
        if not self._is_comparison_question(question):
            return list(candidates[:context_limit])

        document_count = len(
            {candidate.document_name for candidate in candidates}
        )
        if document_count < 2:
            return list(candidates[:context_limit])

        logger.info(
            "Retrieval: applying comparison-aware document diversity"
        )
        per_document_limit = (
            2 if collection_wide else max(1, math.ceil(context_limit / 2))
        )
        selected: list[RetrievedSource] = []
        skipped: list[RetrievedSource] = []
        document_counts: dict[str, int] = {}

        for candidate in candidates:
            count = document_counts.get(candidate.document_name, 0)
            if count >= per_document_limit:
                skipped.append(candidate)
                continue
            selected.append(candidate)
            document_counts[candidate.document_name] = count + 1
            if len(selected) == context_limit:
                return selected

        for candidate in skipped:
            selected.append(candidate)
            if len(selected) == context_limit:
                break
        return selected

    @staticmethod
    def _is_comparison_question(question: str) -> bool:
        normalized = re.sub(r"\s+", " ", question).strip().casefold()
        return bool(
            re.search(
                r"\b(compare|comparison|contrast|versus|vs\.?|across|both)\b",
                normalized,
            )
            or re.search(
                r"\b(these|the indexed)\s+(papers|documents)\b",
                normalized,
            )
            or re.search(r"\b(differences|similarities|different techniques)\b", normalized)
        )

    @staticmethod
    def _is_collection_wide_question(question: str) -> bool:
        normalized = re.sub(r"\s+", " ", question).strip().casefold()
        return bool(
            re.search(
                r"\b(across|all)\s+(the\s+)?(indexed\s+)?(papers|documents)\b",
                normalized,
            )
            or re.search(
                r"\b(the indexed|these)\s+(papers|documents)\b",
                normalized,
            )
        )

    @staticmethod
    def _is_likely_references(text: str) -> bool:
        normalized = re.sub(r"\s+", " ", text).casefold()
        if re.search(r"\breferences\b", normalized[:160]):
            return True
        years = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", normalized))
        citation_markers = normalized.count(" et al") + normalized.count(
            "proceedings of"
        )
        return years >= 5 or (years >= 4 and citation_markers >= 2)

    @staticmethod
    def _deduplicate(
        candidates: Sequence[RetrievedSource],
    ) -> list[RetrievedSource]:
        selected: list[RetrievedSource] = []
        seen_chunk_ids: set[str] = set()
        seen_text: set[str] = set()
        for source in candidates:
            normalized = re.sub(r"\s+", " ", source.text).strip().casefold()
            if source.chunk_id in seen_chunk_ids or normalized in seen_text:
                continue
            seen_chunk_ids.add(source.chunk_id)
            seen_text.add(normalized)
            selected.append(source)
        return selected
