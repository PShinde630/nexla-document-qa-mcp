from __future__ import annotations

import pytest

from document_qa.models import GeneratedAnswer, RetrievedSource
from document_qa.query_service import QueryService, QueryServiceError


def _source(source_id: str, document: str, page: int, text: str) -> RetrievedSource:
    return RetrievedSource(
        source_id=source_id,
        chunk_id=f"chunk-{source_id}",
        document_name=document,
        page_number=page,
        text=text,
        relevance_score=0.9,
    )


class FakeRetriever:
    def __init__(self, sources: list[RetrievedSource]) -> None:
        self.sources = sources

    def retrieve(self, question: str) -> list[RetrievedSource]:
        return self.sources


class FakeGenerator:
    def __init__(self, answer: GeneratedAnswer) -> None:
        self.answer = answer

    def generate(
        self,
        question: str,
        sources: list[RetrievedSource],
    ) -> GeneratedAnswer:
        return self.answer


def test_maps_only_cited_sources_in_generated_order() -> None:
    sources = [
        _source("S1", "first.pdf", 2, "First source"),
        _source("S2", "second.pdf", 7, " Second\n\n source text "),
        _source("S3", "third.pdf", 4, "Third source"),
    ]
    generated = GeneratedAnswer("Answer [S2] [S1]", ("S2", "S1", "S2"))

    result = QueryService(
        FakeRetriever(sources),
        FakeGenerator(generated),
    ).query("question")

    assert result.answer == "Answer [S2] [S1]"
    assert [source.source_id for source in result.sources] == ["S2", "S1"]
    assert result.sources[0].document == "second.pdf"
    assert result.sources[0].page == 7
    assert result.sources[0].excerpt == "Second source text"


def test_insufficient_evidence_returns_no_sources() -> None:
    generated = GeneratedAnswer("Not enough evidence.", (), True)
    result = QueryService(
        FakeRetriever([_source("S1", "first.pdf", 2, "Text")]),
        FakeGenerator(generated),
    ).query("question")

    assert result.answer == "Not enough evidence."
    assert result.sources == ()


def test_rejects_unknown_source_id() -> None:
    generated = GeneratedAnswer("Answer", ("S9",))
    service = QueryService(
        FakeRetriever([_source("S1", "first.pdf", 2, "Text")]),
        FakeGenerator(generated),
    )

    with pytest.raises(QueryServiceError, match="unknown source ID: S9"):
        service.query("question")


def test_rejects_grounded_answer_without_citations() -> None:
    generated = GeneratedAnswer("Answer", ())
    service = QueryService(
        FakeRetriever([_source("S1", "first.pdf", 2, "Text")]),
        FakeGenerator(generated),
    )

    with pytest.raises(QueryServiceError, match="must cite"):
        service.query("question")


def test_truncates_normalized_excerpt() -> None:
    generated = GeneratedAnswer("Answer", ("S1",))
    result = QueryService(
        FakeRetriever([_source("S1", "first.pdf", 2, "one  two three")]),
        FakeGenerator(generated),
        excerpt_characters=7,
    ).query("question")

    assert result.sources[0].excerpt == "one two..."


def test_default_excerpt_limit_is_300_characters() -> None:
    generated = GeneratedAnswer("Answer", ("S1",))
    result = QueryService(
        FakeRetriever([_source("S1", "first.pdf", 2, "x" * 400)]),
        FakeGenerator(generated),
    ).query("question")

    assert result.sources[0].excerpt == ("x" * 300) + "..."
