"""Page-aware text extraction for PDF documents."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from document_qa.models import ExtractedPage

LOGGER = logging.getLogger(__name__)


class PdfExtractionError(RuntimeError):
    """Raised when a PDF cannot be safely processed."""


def discover_pdfs(data_dir: Path) -> list[Path]:
    """Return a deterministic list of PDF files in *data_dir*."""
    if not data_dir.exists():
        raise PdfExtractionError(f"Data directory does not exist: {data_dir}")
    if not data_dir.is_dir():
        raise PdfExtractionError(f"Data path is not a directory: {data_dir}")

    pdfs = sorted(
        (
            path
            for path in data_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.casefold(),
    )
    if not pdfs:
        raise PdfExtractionError(f"No PDF documents found in: {data_dir}")
    return pdfs


def build_document_id(pdf_path: Path) -> str:
    """Build a stable ID from the normalized filename."""
    normalized_name = pdf_path.name.casefold().encode("utf-8")
    return hashlib.sha256(normalized_name).hexdigest()[:20]


def normalize_page_text(text: str) -> str:
    """Normalize extracted text while retaining paragraph boundaries."""
    text = text.translate(
        str.maketrans(
            {
                "ﬁ": "fi",
                "ﬂ": "fl",
                "ﬀ": "ff",
                "ﬃ": "ffi",
                "ﬄ": "ffl",
            }
        )
    )
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]

    paragraphs: list[str] = []
    current_lines: list[str] = []
    for line in lines:
        if line:
            current_lines.append(line)
        elif current_lines:
            paragraphs.append(" ".join(current_lines))
            current_lines = []
    if current_lines:
        paragraphs.append(" ".join(current_lines))

    return "\n\n".join(paragraphs).strip()


def extract_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    """Extract non-empty pages from a single PDF."""
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        raise PdfExtractionError(f"PDF file does not exist: {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:  # pypdf backends raise several error types
                raise PdfExtractionError(
                    f"PDF is encrypted and cannot be opened: {pdf_path.name}"
                ) from exc
            if unlocked == 0:
                raise PdfExtractionError(
                    f"PDF is encrypted and cannot be opened: {pdf_path.name}"
                )

        document_id = build_document_id(pdf_path)
        pages: list[ExtractedPage] = []
        for page_number, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            text = normalize_page_text(raw_text)
            if not text:
                LOGGER.warning(
                    "No extractable text in %s page %d",
                    pdf_path.name,
                    page_number,
                )
                continue
            pages.append(
                ExtractedPage(
                    document_id=document_id,
                    document_name=pdf_path.name,
                    document_path=pdf_path,
                    page_number=page_number,
                    text=text,
                )
            )
    except PdfExtractionError:
        raise
    except (FileNotDecryptedError, PdfReadError, OSError, ValueError) as exc:
        raise PdfExtractionError(
            f"Unable to read PDF '{pdf_path.name}': {exc}"
        ) from exc

    if not pages:
        raise PdfExtractionError(
            f"PDF contains no extractable text: {pdf_path.name}"
        )
    return pages


def extract_documents(pdf_paths: Iterable[Path]) -> list[ExtractedPage]:
    """Extract pages from multiple PDFs in deterministic input order."""
    pages: list[ExtractedPage] = []
    for pdf_path in pdf_paths:
        pages.extend(extract_pdf_pages(pdf_path))
    return pages
