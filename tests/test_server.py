from __future__ import annotations

import asyncio

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from document_qa.models import QueryResult, SourceCitation
from document_qa.server import configure_server_logging, create_server


class FakeQueryService:
    def __init__(self, result: QueryResult | None = None) -> None:
        self.result = result or QueryResult(answer="Grounded answer.", sources=())
        self.questions: list[str] = []

    def query(self, question: str) -> QueryResult:
        self.questions.append(question)
        return self.result


def test_lists_required_query_documents_tool() -> None:
    server = create_server(lambda: FakeQueryService())

    tools = asyncio.run(server.list_tools())

    assert [tool.name for tool in tools] == ["query_documents"]
    assert tools[0].inputSchema["required"] == ["question"]
    assert tools[0].inputSchema["properties"]["question"]["type"] == "string"


def test_calls_query_documents_with_structured_result() -> None:
    service = FakeQueryService(
        QueryResult(
            answer="The answer [S1].",
            sources=(
                SourceCitation(
                    source_id="S1",
                    document="paper.pdf",
                    page=3,
                    excerpt="Supporting passage.",
                ),
            ),
        )
    )
    server = create_server(lambda: service)

    content, structured_result = asyncio.run(
        server.call_tool(
            "query_documents",
            {"question": "  What does the paper say?  "},
        )
    )

    assert service.questions == ["What does the paper say?"]
    assert content
    assert structured_result == {
        "answer": "The answer [S1].",
        "sources": [
            {
                "source_id": "S1",
                "document": "paper.pdf",
                "page": 3,
                "excerpt": "Supporting passage.",
            }
        ],
    }


def test_rejects_blank_question_without_building_service() -> None:
    built = False

    def factory() -> FakeQueryService:
        nonlocal built
        built = True
        return FakeQueryService()

    server = create_server(factory)

    with pytest.raises(ToolError, match="Question cannot be empty"):
        asyncio.run(server.call_tool("query_documents", {"question": "  "}))
    assert built is False


def test_hides_internal_service_error() -> None:
    class FailingService:
        def query(self, question: str) -> QueryResult:
            raise RuntimeError("secret internal detail")

    server = create_server(lambda: FailingService())

    with pytest.raises(ToolError) as error:
        asyncio.run(
            server.call_tool("query_documents", {"question": "A question"})
        )

    assert "secret internal detail" not in str(error.value)
    assert "Unable to answer" in str(error.value)


def test_rejects_invalid_query_timeout() -> None:
    with pytest.raises(ValueError, match="query_timeout_seconds"):
        create_server(lambda: FakeQueryService(), query_timeout_seconds=0)


def test_configures_document_qa_logging() -> None:
    configure_server_logging()

    import logging

    package_logger = logging.getLogger("document_qa")
    assert package_logger.level == logging.INFO
    assert package_logger.propagate is False
    assert package_logger.handlers
