from pathlib import Path

from document_qa.inspect_chunks import _overlap_words
from document_qa.models import DocumentChunk


def make_chunk(text: str, *, page: int = 1, index: int = 0) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"chunk-{index}",
        document_id="document",
        document_name=Path("paper.pdf").name,
        page_number=page,
        chunk_index=index,
        text=text,
    )


def test_overlap_words_finds_shared_suffix_and_prefix() -> None:
    previous = make_chunk("one two three four", index=0)
    current = make_chunk("three four five six", index=1)

    assert _overlap_words(previous, current, maximum=10) == ["three", "four"]


def test_overlap_words_does_not_cross_pages() -> None:
    previous = make_chunk("one two three", page=1, index=0)
    current = make_chunk("two three four", page=2, index=1)

    assert _overlap_words(previous, current, maximum=10) == []
