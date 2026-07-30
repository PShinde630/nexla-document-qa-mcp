from pathlib import Path

import pytest

from document_qa.chunker import (
    ChunkingError,
    _clean_decoded_text,
    chunk_page,
    chunk_pages,
)
from document_qa.models import ExtractedPage


class WordTokenizer:
    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}
        self.reverse: dict[int, str] = {}

    def encode(
        self, text: str, *, add_special_tokens: bool, verbose: bool = True
    ) -> list[int]:
        result = []
        for word in text.split():
            if word not in self.vocabulary:
                token_id = len(self.vocabulary) + 1
                self.vocabulary[word] = token_id
                self.reverse[token_id] = word
            result.append(self.vocabulary[word])
        return result

    def decode(self, token_ids, **kwargs) -> str:
        return " ".join(self.reverse[token_id] for token_id in token_ids)


TOKENIZER = WordTokenizer()


def make_page(text: str, *, page_number: int = 3) -> ExtractedPage:
    return ExtractedPage(
        document_id="document-id",
        document_name="paper.pdf",
        document_path=Path("paper.pdf"),
        page_number=page_number,
        text=text,
    )


def test_chunk_page_preserves_metadata_and_bounds_size() -> None:
    page = make_page(
        "one two three four five six\n\n"
        "seven eight nine ten eleven twelve\n\n"
        "thirteen fourteen fifteen sixteen"
    )

    chunks = chunk_page(
        page, tokenizer=TOKENIZER, chunk_size_tokens=10, overlap_tokens=2
    )

    assert len(chunks) == 3
    assert all(chunk.document_id == page.document_id for chunk in chunks)
    assert all(chunk.document_name == page.document_name for chunk in chunks)
    assert all(chunk.page_number == 3 for chunk in chunks)
    assert all(len(chunk.text.split()) <= 10 for chunk in chunks)
    assert chunks[1].text.startswith("five six")
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_chunk_page_splits_an_oversized_paragraph() -> None:
    page = make_page(" ".join(f"word-{index}" for index in range(25)))

    chunks = chunk_page(
        page, tokenizer=TOKENIZER, chunk_size_tokens=10, overlap_tokens=3
    )

    assert len(chunks) == 3
    assert all(len(chunk.text.split()) <= 10 for chunk in chunks)


def test_chunk_ids_are_deterministic() -> None:
    page = make_page("alpha beta gamma\n\ndelta epsilon zeta")

    first = chunk_page(
        page, tokenizer=TOKENIZER, chunk_size_tokens=5, overlap_tokens=1
    )
    second = chunk_page(
        page, tokenizer=TOKENIZER, chunk_size_tokens=5, overlap_tokens=1
    )

    assert [chunk.chunk_id for chunk in first] == [
        chunk.chunk_id for chunk in second
    ]


def test_chunk_pages_never_combines_different_pages() -> None:
    pages = [
        make_page("first page content", page_number=1),
        make_page("second page content", page_number=2),
    ]

    chunks = chunk_pages(
        pages, tokenizer=TOKENIZER, chunk_size_tokens=10, overlap_tokens=2
    )

    assert [chunk.page_number for chunk in chunks] == [1, 2]


def test_empty_page_produces_no_chunks() -> None:
    assert chunk_page(make_page("   "), tokenizer=TOKENIZER) == []


def test_decoded_text_removes_tokenizer_and_spacing_artifacts() -> None:
    assert _clean_decoded_text(
        "syn ##tactic text , value 3. 14 ( spaced )"
    ) == "syntactic text, value 3.14 (spaced)"


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_chunk_configuration_is_rejected(
    chunk_size: int,
    overlap: int,
) -> None:
    with pytest.raises(ChunkingError):
        chunk_page(
            make_page("some text"),
            tokenizer=TOKENIZER,
            chunk_size_tokens=chunk_size,
            overlap_tokens=overlap,
        )
