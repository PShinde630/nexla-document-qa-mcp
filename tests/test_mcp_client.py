from __future__ import annotations

from types import SimpleNamespace

import pytest

from document_qa.mcp_client import (
    MCPVerificationError,
    _error_message,
    _validate_result,
    format_result,
)


def test_validates_structured_tool_result() -> None:
    payload = {"answer": "Grounded answer.", "sources": []}
    result = SimpleNamespace(isError=False, structuredContent=payload)

    assert _validate_result(result) is payload


def test_reports_mcp_tool_error_text() -> None:
    result = SimpleNamespace(
        isError=True,
        content=[SimpleNamespace(text="Controlled tool failure.")],
    )

    with pytest.raises(MCPVerificationError, match="Controlled tool failure"):
        _validate_result(result)


@pytest.mark.parametrize(
    "payload, message",
    [
        (None, "no structured content"),
        ({"answer": "", "sources": []}, "no answer"),
        ({"answer": "Answer", "sources": None}, "invalid sources"),
    ],
)
def test_rejects_invalid_structured_results(
    payload: object,
    message: str,
) -> None:
    result = SimpleNamespace(isError=False, structuredContent=payload)

    with pytest.raises(MCPVerificationError, match=message):
        _validate_result(result)


def test_formats_answer_and_sources() -> None:
    output = format_result(
        ["query_documents"],
        {
            "answer": "The answer [S1].",
            "sources": [
                {
                    "source_id": "S1",
                    "document": "paper.pdf",
                    "page": 4,
                    "excerpt": "Supporting passage.",
                }
            ],
        },
    )

    assert "Available tools: query_documents" in output
    assert "The answer [S1]." in output
    assert "[S1] paper.pdf, page 4" in output
    assert "Supporting passage." in output


def test_formats_insufficient_evidence() -> None:
    output = format_result(
        ["query_documents"],
        {"answer": "Not enough evidence.", "sources": []},
    )

    assert "Not enough evidence." in output
    assert "No sources cited" in output


def test_formats_grouped_timeout_cleanly() -> None:
    error = ExceptionGroup("task group", [TimeoutError()])

    assert _error_message(error) == (
        "The MCP request timed out while waiting for the server."
    )
