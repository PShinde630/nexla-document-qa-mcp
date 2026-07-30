from pathlib import Path

import pytest

from document_qa import pdf_parser
from document_qa.pdf_parser import (
    PdfExtractionError,
    build_document_id,
    discover_pdfs,
    extract_pdf_pages,
    normalize_page_text,
)


class FakePage:
    def __init__(self, text: str | None) -> None:
        self.text = text

    def extract_text(self) -> str | None:
        return self.text


class FakeReader:
    is_encrypted = False

    def __init__(self, pages: list[FakePage]) -> None:
        self.pages = pages


def test_discover_pdfs_is_case_insensitive_and_deterministic(
    workspace_tmp_path: Path,
) -> None:
    (workspace_tmp_path / "b.PDF").write_bytes(b"pdf")
    (workspace_tmp_path / "A.pdf").write_bytes(b"pdf")
    (workspace_tmp_path / "notes.txt").write_text("not a pdf", encoding="utf-8")

    discovered = discover_pdfs(workspace_tmp_path)

    assert [path.name for path in discovered] == ["A.pdf", "b.PDF"]


def test_discover_pdfs_rejects_empty_directory(workspace_tmp_path: Path) -> None:
    with pytest.raises(PdfExtractionError, match="No PDF documents"):
        discover_pdfs(workspace_tmp_path)


def test_normalize_page_text_preserves_paragraphs_and_repairs_hyphenation() -> None:
    raw = "A hyphen-\nated word.  \nSecond line.\n\n New paragraph.\r\n"

    normalized = normalize_page_text(raw)

    assert normalized == (
        "A hyphenated word. Second line.\n\nNew paragraph."
    )


def test_normalize_page_text_repairs_common_pdf_ligatures() -> None:
    assert normalize_page_text("ﬁnal ﬂow eﬀect oﬃce") == (
        "final flow effect office"
    )


def test_extract_pdf_pages_retains_page_metadata_and_skips_empty_pages(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = workspace_tmp_path / "Paper.PDF"
    pdf_path.write_bytes(b"placeholder")
    fake_reader = FakeReader(
        [
            FakePage("First page.\n\nUseful text."),
            FakePage("   "),
            FakePage("Third page."),
        ]
    )
    monkeypatch.setattr(pdf_parser, "PdfReader", lambda _: fake_reader)

    pages = extract_pdf_pages(pdf_path)

    assert [page.page_number for page in pages] == [1, 3]
    assert all(page.document_name == "Paper.PDF" for page in pages)
    assert all(page.document_path == pdf_path.resolve() for page in pages)
    assert pages[0].text == "First page.\n\nUseful text."


def test_document_id_is_stable_and_filename_case_insensitive() -> None:
    assert build_document_id(Path("Paper.PDF")) == build_document_id(
        Path("paper.pdf")
    )


def test_extract_pdf_pages_rejects_document_without_text(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = workspace_tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"placeholder")
    monkeypatch.setattr(
        pdf_parser,
        "PdfReader",
        lambda _: FakeReader([FakePage(None), FakePage("")]),
    )

    with pytest.raises(PdfExtractionError, match="no extractable text"):
        extract_pdf_pages(pdf_path)
