"""MCP server exposing grounded question answering over indexed PDFs."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Callable, Protocol

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from document_qa.config import ConfigurationError, Settings
from document_qa.embeddings import SentenceTransformerEmbedder
from document_qa.llm import GeminiAnswerGenerator
from document_qa.models import QueryResult
from document_qa.query_service import QueryService
from document_qa.retrieval_service import RetrievalService
from document_qa.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


def configure_server_logging() -> None:
    """Send application diagnostics to stderr without corrupting MCP stdout."""
    package_logger = logging.getLogger("document_qa")
    if not package_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = False


class DocumentQueryService(Protocol):
    def query(self, question: str) -> QueryResult: ...


def build_query_service() -> QueryService:
    """Build the production query pipeline from environment configuration."""
    started = time.perf_counter()
    logger.info("Startup: loading configuration")
    os.environ.setdefault("HF_HOME", str(Path(".model-cache").resolve()))
    settings = Settings.from_env()
    if settings.llm_provider != "gemini":
        raise ConfigurationError(
            "The MCP server currently requires LLM_PROVIDER=gemini."
        )
    if not settings.gemini_api_key:
        raise ConfigurationError("GEMINI_API_KEY is not configured.")

    logger.info("Startup: opening ChromaDB collection")
    vector_store = ChromaVectorStore(
        settings.chroma_dir,
        settings.chroma_collection,
    )
    if vector_store.count == 0:
        raise ConfigurationError(
            "The document index is empty. Run ingestion before querying."
        )

    logger.info(
        "Startup: ChromaDB contains %d indexed chunks",
        vector_store.count,
    )
    logger.info("Startup: loading embedding model %s", settings.embedding_model)
    retriever = RetrievalService(
        SentenceTransformerEmbedder(settings.embedding_model),
        vector_store,
        candidate_k=settings.retrieval_candidate_k,
        context_k=settings.retrieval_context_k,
        min_relevance_score=settings.retrieval_min_score,
    )
    logger.info("Startup: configuring Gemini model %s", settings.gemini_model)
    generator = GeminiAnswerGenerator(
        settings.gemini_api_key,
        settings.gemini_model,
    )
    service = QueryService(retriever, generator)
    logger.info(
        "Startup: query service ready in %.2fs",
        time.perf_counter() - started,
    )
    return service


@lru_cache(maxsize=1)
def _production_service() -> QueryService:
    return build_query_service()


def create_server(
    service_factory: Callable[[], DocumentQueryService] = _production_service,
    *,
    query_timeout_seconds: float = 75.0,
) -> FastMCP:
    """Create an MCP server, optionally with an injected service for tests."""
    if query_timeout_seconds <= 0:
        raise ValueError("query_timeout_seconds must be greater than zero.")
    server = FastMCP(
        name="Nexla Document Q&A",
        instructions=(
            "Use query_documents to answer questions from the indexed PDF "
            "collection. Answers include validated page-level citations."
        ),
        log_level="INFO",
    )

    @server.tool(
        name="query_documents",
        description=(
            "Answer a natural-language question using only the indexed PDFs "
            "and return validated document, page, and excerpt citations."
        ),
        structured_output=True,
    )
    async def query_documents(question: str) -> dict[str, object]:
        started = time.perf_counter()
        logger.info("MCP tool: query_documents request received")
        normalized_question = question.strip()
        if not normalized_question:
            raise ToolError("Question cannot be empty.")
        try:
            service = service_factory()
            query_async = getattr(service, "query_async", None)
            if query_async is not None:
                query_call = query_async(normalized_question)
            else:
                query_call = asyncio.to_thread(
                    service.query,
                    normalized_question,
                )
            result = await asyncio.wait_for(
                query_call,
                timeout=query_timeout_seconds,
            )
        except TimeoutError as exc:
            logger.error("query_documents timed out")
            raise ToolError(
                "Answer generation timed out. Please try again."
            ) from exc
        except ToolError:
            raise
        except Exception as exc:
            logger.error("query_documents failed: %s", type(exc).__name__)
            raise ToolError(
                "Unable to answer the question. Check the server configuration "
                "and try again."
            ) from exc
        logger.info(
            "MCP tool: completed in %.2fs with %d citations",
            time.perf_counter() - started,
            len(result.sources),
        )
        return {
            "answer": result.answer,
            "sources": [asdict(source) for source in result.sources],
        }

    return server


mcp = create_server()


def main() -> None:
    """Run the server over the MCP standard I/O transport."""
    configure_server_logging()
    logger.info("MCP server: initializing production services")
    _production_service()
    logger.info("MCP server: starting stdio transport")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
