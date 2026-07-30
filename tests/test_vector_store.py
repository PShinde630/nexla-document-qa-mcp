from pathlib import Path

import pytest

from document_qa.models import DocumentChunk
from document_qa.vector_store import ChromaVectorStore, VectorStoreError


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    document: str,
    page: int,
    index: int = 0,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=f"id-{document}",
        document_name=document,
        page_number=page,
        chunk_index=index,
        text=text,
    )


def test_upsert_preserves_count_and_metadata(workspace_tmp_path: Path) -> None:
    store = ChromaVectorStore(workspace_tmp_path / "chroma", "test_collection")
    chunks = [
        make_chunk("c1", "knowledge graph facts", document="a.pdf", page=2),
        make_chunk("c2", "weather forecast rain", document="b.pdf", page=7),
    ]

    stored = store.upsert_chunks(chunks, [[1.0, 0.0], [0.0, 1.0]])
    results = store.query([1.0, 0.0], n_results=1)

    assert stored == 2
    assert store.count == 2
    assert results[0].chunk_id == "c1"
    assert results[0].document_name == "a.pdf"
    assert results[0].page_number == 2
    assert results[0].text == "knowledge graph facts"
    assert results[0].source_id == "S1"
    assert results[0].relevance_score == pytest.approx(1.0)


def test_upsert_is_idempotent_for_deterministic_ids(
    workspace_tmp_path: Path,
) -> None:
    store = ChromaVectorStore(workspace_tmp_path / "chroma", "test_collection")
    chunk = make_chunk("same-id", "first text", document="a.pdf", page=1)

    store.upsert_chunks([chunk], [[1.0, 0.0]])
    updated = make_chunk("same-id", "updated text", document="a.pdf", page=3)
    store.upsert_chunks([updated], [[1.0, 0.0]])

    assert store.count == 1
    result = store.query([1.0, 0.0], n_results=1)[0]
    assert result.text == "updated text"
    assert result.page_number == 3


def test_reset_does_not_delete_other_collection(
    workspace_tmp_path: Path,
) -> None:
    path = workspace_tmp_path / "chroma"
    managed = ChromaVectorStore(path, "managed")
    other = ChromaVectorStore(path, "other")
    managed.upsert_chunks(
        [make_chunk("managed", "managed text", document="a.pdf", page=1)],
        [[1.0, 0.0]],
    )
    other.upsert_chunks(
        [make_chunk("other", "other text", document="b.pdf", page=1)],
        [[0.0, 1.0]],
    )

    managed.reset_collection()

    assert managed.count == 0
    assert other.count == 1


def test_query_limits_results_to_collection_size(
    workspace_tmp_path: Path,
) -> None:
    store = ChromaVectorStore(workspace_tmp_path / "chroma", "test_collection")
    store.upsert_chunks(
        [make_chunk("c1", "text", document="a.pdf", page=1)],
        [[1.0, 0.0]],
    )

    assert len(store.query([1.0, 0.0], n_results=10)) == 1


def test_records_persist_across_store_instances(
    workspace_tmp_path: Path,
) -> None:
    path = workspace_tmp_path / "chroma"
    first = ChromaVectorStore(path, "test_collection")
    first.upsert_chunks(
        [make_chunk("c1", "persistent text", document="a.pdf", page=4)],
        [[1.0, 0.0]],
    )

    reopened = ChromaVectorStore(path, "test_collection")
    result = reopened.query([1.0, 0.0], n_results=1)[0]

    assert reopened.count == 1
    assert result.text == "persistent text"
    assert result.page_number == 4


def test_invalid_upserts_and_queries_are_rejected(
    workspace_tmp_path: Path,
) -> None:
    store = ChromaVectorStore(workspace_tmp_path / "chroma", "test_collection")

    with pytest.raises(VectorStoreError, match="counts must match"):
        store.upsert_chunks(
            [make_chunk("c1", "text", document="a.pdf", page=1)],
            [],
        )
    with pytest.raises(VectorStoreError, match="empty chunk"):
        store.upsert_chunks([], [])
    with pytest.raises(VectorStoreError, match="collection is empty"):
        store.query([1.0, 0.0], n_results=1)
