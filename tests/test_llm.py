from types import SimpleNamespace

import pytest

from document_qa.llm import GeminiAnswerGenerator, GenerationError
from document_qa.models import RetrievedSource


def source(source_id: str, document: str = "paper.pdf") -> RetrievedSource:
    return RetrievedSource(
        source_id=source_id,
        chunk_id=f"chunk-{source_id}",
        document_name=document,
        page_number=2,
        text=f"Evidence from {source_id}.",
        relevance_score=0.8,
    )


class FakeModels:
    def __init__(self, response) -> None:
        self.response = response
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeClient:
    def __init__(self, response) -> None:
        self.models = FakeModels(response)


def generator(response) -> tuple[GeminiAnswerGenerator, FakeClient]:
    client = FakeClient(response)
    return (
        GeminiAnswerGenerator("test-key", "test-model", client=client),
        client,
    )


def test_generate_returns_validated_grounded_answer() -> None:
    answer_generator, client = generator(
        SimpleNamespace(
            parsed={
                "answer": "The method uses evidence [S1].",
                "cited_source_ids": ["S1", "S1"],
                "insufficient_evidence": False,
            }
        )
    )

    result = answer_generator.generate("How does it work?", [source("S1")])

    assert result.answer == "The method uses evidence [S1]."
    assert result.cited_source_ids == ("S1",)
    assert result.insufficient_evidence is False
    call = client.models.calls[0]
    assert call["model"] == "test-model"
    assert "How does it work?" in call["contents"]
    assert "[S1]" in call["contents"]
    assert "Document: paper.pdf" in call["contents"]
    assert "Page: 2" in call["contents"]
    assert call["config"].temperature == 0
    assert "do not need to compare themselves" in call["contents"]


def test_generate_accepts_insufficient_evidence_response() -> None:
    answer_generator, _ = generator(
        SimpleNamespace(
            text='{"answer":"Not enough information.","cited_source_ids":[],'
            '"insufficient_evidence":true}'
        )
    )

    result = answer_generator.generate("Unknown?", [source("S1")])

    assert result.insufficient_evidence is True
    assert result.cited_source_ids == ()


def test_generate_rejects_unknown_source_ids() -> None:
    answer_generator, _ = generator(
        SimpleNamespace(
            parsed={
                "answer": "Invented citation [S9].",
                "cited_source_ids": ["S9"],
                "insufficient_evidence": False,
            }
        )
    )

    with pytest.raises(GenerationError, match="unknown source IDs"):
        answer_generator.generate("Question?", [source("S1")])


def test_generate_rejects_source_list_not_attached_to_answer() -> None:
    answer_generator, _ = generator(
        SimpleNamespace(
            parsed={
                "answer": "A claim without an inline citation.",
                "cited_source_ids": ["S1"],
                "insufficient_evidence": False,
            }
        )
    )

    with pytest.raises(GenerationError, match="not attached"):
        answer_generator.generate("Question?", [source("S1")])


def test_generate_accepts_grouped_inline_citations() -> None:
    answer_generator, _ = generator(
        SimpleNamespace(
            parsed={
                "answer": "A synthesized claim [S1, S2].",
                "cited_source_ids": ["S1", "S2"],
                "insufficient_evidence": False,
            }
        )
    )

    result = answer_generator.generate(
        "Question?",
        [source("S1"), source("S2")],
    )

    assert result.cited_source_ids == ("S1", "S2")


@pytest.mark.parametrize(
    "payload",
    [
        {
            "answer": "No evidence.",
            "cited_source_ids": ["S1"],
            "insufficient_evidence": True,
        },
        {
            "answer": "Unsupported answer.",
            "cited_source_ids": [],
            "insufficient_evidence": False,
        },
    ],
)
def test_generate_rejects_inconsistent_citation_state(payload) -> None:
    answer_generator, _ = generator(SimpleNamespace(parsed=payload))

    with pytest.raises(GenerationError):
        answer_generator.generate("Question?", [source("S1")])


def test_generate_rejects_malformed_response() -> None:
    answer_generator, _ = generator(SimpleNamespace(text="not json"))

    with pytest.raises(GenerationError, match="malformed JSON"):
        answer_generator.generate("Question?", [source("S1")])


def test_generate_wraps_api_failure() -> None:
    answer_generator, _ = generator(RuntimeError("network unavailable"))

    with pytest.raises(GenerationError, match="network unavailable"):
        answer_generator.generate("Question?", [source("S1")])


def test_generate_rejects_missing_inputs() -> None:
    answer_generator, _ = generator(SimpleNamespace(parsed={}))

    with pytest.raises(GenerationError, match="Question cannot be empty"):
        answer_generator.generate(" ", [source("S1")])
    with pytest.raises(GenerationError, match="At least one"):
        answer_generator.generate("Question?", [])


def test_rejects_invalid_request_limits() -> None:
    with pytest.raises(ValueError, match="request_timeout_seconds"):
        GeminiAnswerGenerator(
            "test-key",
            "test-model",
            client=FakeClient(SimpleNamespace()),
            request_timeout_seconds=0,
        )
    with pytest.raises(ValueError, match="retry_attempts"):
        GeminiAnswerGenerator(
            "test-key",
            "test-model",
            client=FakeClient(SimpleNamespace()),
            retry_attempts=0,
        )
