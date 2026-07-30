import pytest

from document_qa.models import RetrievedSource
from document_qa.retrieval_service import RetrievalError, RetrievalService


class FakeEmbedder:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def embed_query(self, question: str) -> list[float]:
        self.questions.append(question)
        return [0.25, 0.75]


class FakeStore:
    def __init__(self, results: list[RetrievedSource]) -> None:
        self.results = results
        self.calls: list[tuple[list[float], int]] = []

    def query(self, query_embedding, *, n_results: int):
        self.calls.append((list(query_embedding), n_results))
        return self.results[:n_results]


def source(
    chunk_id: str,
    text: str,
    *,
    document: str = "paper.pdf",
    page: int = 1,
    score: float = 0.8,
) -> RetrievedSource:
    return RetrievedSource(
        source_id="temporary",
        chunk_id=chunk_id,
        document_name=document,
        page_number=page,
        text=text,
        relevance_score=score,
    )


def test_retrieve_embeds_question_and_limits_context() -> None:
    embedder = FakeEmbedder()
    store = FakeStore(
        [
            source("c1", "first", score=0.9),
            source("c2", "second", score=0.8),
            source("c3", "third", score=0.7),
        ]
    )
    service = RetrievalService(
        embedder,
        store,
        candidate_k=3,
        context_k=2,
    )

    results = service.retrieve("  What is KGLM?  ")

    assert embedder.questions == ["What is KGLM?"]
    assert store.calls == [([0.25, 0.75], 3)]
    assert [result.chunk_id for result in results] == ["c1", "c2"]
    assert [result.source_id for result in results] == ["S1", "S2"]


def test_retrieve_removes_duplicate_ids_and_text() -> None:
    store = FakeStore(
        [
            source("c1", "Repeated evidence"),
            source("c1", "Repeated evidence"),
            source("c2", "  repeated   EVIDENCE "),
            source("c3", "Distinct evidence", document="other.pdf"),
        ]
    )
    service = RetrievalService(
        FakeEmbedder(),
        store,
        candidate_k=4,
        context_k=4,
    )

    results = service.retrieve("question")

    assert [result.chunk_id for result in results] == ["c1", "c3"]
    assert [result.source_id for result in results] == ["S1", "S2"]
    assert results[1].document_name == "other.pdf"


def test_comparison_question_selects_document_diverse_context() -> None:
    store = FakeStore(
        [
            source("a1", "A one", document="a.pdf", score=0.95),
            source("a2", "A two", document="a.pdf", score=0.94),
            source("a3", "A three", document="a.pdf", score=0.93),
            source("a4", "A four", document="a.pdf", score=0.92),
            source("b1", "B one", document="b.pdf", score=0.91),
            source("b2", "B two", document="b.pdf", score=0.90),
        ]
    )
    service = RetrievalService(
        FakeEmbedder(),
        store,
        candidate_k=6,
        context_k=4,
    )

    results = service.retrieve("Compare paper A versus paper B.")

    assert [result.chunk_id for result in results] == ["a1", "a2", "b1", "b2"]


def test_focused_question_preserves_global_relevance_order() -> None:
    store = FakeStore(
        [
            source("a1", "A one", document="a.pdf", score=0.95),
            source("a2", "A two", document="a.pdf", score=0.94),
            source("a3", "A three", document="a.pdf", score=0.93),
            source("b1", "B one", document="b.pdf", score=0.92),
        ]
    )
    service = RetrievalService(
        FakeEmbedder(),
        store,
        candidate_k=4,
        context_k=3,
    )

    results = service.retrieve("What is the purpose of method A?")

    assert [result.chunk_id for result in results] == ["a1", "a2", "a3"]


def test_rejects_candidates_below_relevance_floor() -> None:
    service = RetrievalService(
        FakeEmbedder(),
        FakeStore([source("c1", "Unrelated", score=0.59)]),
        min_relevance_score=0.60,
    )

    with pytest.raises(RetrievalError, match="minimum threshold"):
        service.retrieve("question")


def test_filters_citation_dense_reference_chunks() -> None:
    references = (
        "References. Smith et al. 2018. Proceedings of ACL. "
        "Jones et al. 2019. Proceedings of EMNLP. Brown 2020. White 2021."
    )
    service = RetrievalService(
        FakeEmbedder(),
        FakeStore(
            [
                source("refs", references, score=0.95),
                source("evidence", "Supported finding.", score=0.80),
            ]
        ),
        candidate_k=2,
        context_k=2,
    )

    results = service.retrieve("What finding is supported?")

    assert [result.chunk_id for result in results] == ["evidence"]


def test_detects_reference_list_from_dense_years() -> None:
    references = (
        "Smith. 2016. First work. Jones. 2017. Second work. "
        "Brown. 2018. Third work. White. 2019. Fourth work. "
        "Green. 2020. Fifth work."
    )

    assert RetrievalService._is_likely_references(references) is True
    assert (
        RetrievalService._is_likely_references(
            "Results from 2018 and 2019 are compared in this experiment."
        )
        is False
    )


def test_collection_wide_question_expands_and_balances_context() -> None:
    candidates = [
        source(
            f"{document}-{index}",
            f"Evidence {document} {index}",
            document=f"{document}.pdf",
            score=0.90 - (index * 0.01),
        )
        for document in ("a", "b", "c", "d", "e")
        for index in range(3)
    ]
    service = RetrievalService(
        FakeEmbedder(),
        FakeStore(candidates),
        candidate_k=12,
        context_k=6,
    )

    results = service.retrieve(
        "Across all indexed papers, what limitations are discussed?"
    )

    assert len(results) == 10
    counts: dict[str, int] = {}
    for result in results:
        counts[result.document_name] = counts.get(result.document_name, 0) + 1
    assert counts == {
        "a.pdf": 2,
        "b.pdf": 2,
        "c.pdf": 2,
        "d.pdf": 2,
        "e.pdf": 2,
    }


@pytest.mark.parametrize("question", ["", "   "])
def test_retrieve_rejects_empty_question(question: str) -> None:
    service = RetrievalService(
        FakeEmbedder(),
        FakeStore([source("c1", "text")]),
    )

    with pytest.raises(RetrievalError, match="cannot be empty"):
        service.retrieve(question)


def test_retrieve_rejects_excessively_long_question() -> None:
    service = RetrievalService(
        FakeEmbedder(),
        FakeStore([source("c1", "text")]),
        max_question_characters=10,
    )

    with pytest.raises(RetrievalError, match="maximum supported length"):
        service.retrieve("x" * 11)


def test_retrieve_rejects_empty_results() -> None:
    service = RetrievalService(FakeEmbedder(), FakeStore([]))

    with pytest.raises(RetrievalError, match="No relevant"):
        service.retrieve("question")


@pytest.mark.parametrize(
    ("candidate_k", "context_k"),
    [(0, 1), (1, 0), (2, 3)],
)
def test_invalid_retrieval_limits_are_rejected(
    candidate_k: int,
    context_k: int,
) -> None:
    with pytest.raises(ValueError):
        RetrievalService(
            FakeEmbedder(),
            FakeStore([]),
            candidate_k=candidate_k,
            context_k=context_k,
        )


def test_invalid_relevance_floor_is_rejected() -> None:
    with pytest.raises(ValueError, match="min_relevance_score"):
        RetrievalService(
            FakeEmbedder(),
            FakeStore([]),
            min_relevance_score=1.1,
        )
