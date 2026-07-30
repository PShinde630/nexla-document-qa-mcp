"""Local Python client for verifying the document Q&A MCP server."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

TOOL_NAME = "query_documents"


class MCPVerificationError(RuntimeError):
    """Raised when the local MCP server does not satisfy its tool contract."""


def _error_message(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        messages = [_error_message(item) for item in exc.exceptions]
        useful = [message for message in messages if message]
        if useful:
            return "; ".join(dict.fromkeys(useful))
        return "The MCP request timed out or the server process failed."
    if isinstance(exc, TimeoutError):
        return "The MCP request timed out while waiting for the server."
    message = str(exc).strip()
    if "timed out" in message.casefold():
        return "The MCP request timed out while waiting for the server."
    return message or type(exc).__name__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Start the local MCP server, discover its tools, and ask one question."
        )
    )
    parser.add_argument("question", help="Question to send to query_documents.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load the embedding model only from the local cache.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Maximum seconds to wait for each MCP response.",
    )
    return parser


def _validate_result(result: Any) -> dict[str, Any]:
    if getattr(result, "isError", False):
        details = "The MCP tool returned an error."
        content = getattr(result, "content", ())
        if content:
            text = getattr(content[0], "text", None)
            if isinstance(text, str) and text.strip():
                details = text.strip()
        raise MCPVerificationError(details)

    structured = getattr(result, "structuredContent", None)
    if not isinstance(structured, dict):
        raise MCPVerificationError("MCP tool returned no structured content.")
    answer = structured.get("answer")
    sources = structured.get("sources")
    if not isinstance(answer, str) or not answer.strip():
        raise MCPVerificationError("MCP result contains no answer.")
    if not isinstance(sources, list):
        raise MCPVerificationError("MCP result contains an invalid sources list.")
    return structured


def format_result(
    tool_names: list[str],
    result: dict[str, Any],
) -> str:
    lines = [
        "=" * 80,
        "MCP SERVER",
        "=" * 80,
        "Connected: Yes",
        f"Available tools: {', '.join(tool_names)}",
        "",
        "=" * 80,
        "ANSWER",
        "=" * 80,
        result["answer"].strip(),
        "",
        "=" * 80,
        "SOURCES",
        "=" * 80,
    ]
    sources = result["sources"]
    if not sources:
        lines.append("No sources cited because the indexed evidence was insufficient.")
    for source in sources:
        lines.extend(
            [
                "",
                (
                    f"[{source['source_id']}] {source['document']}, "
                    f"page {source['page']}"
                ),
                str(source["excerpt"]),
            ]
        )
    return "\n".join(lines)


async def verify_server(
    question: str,
    *,
    offline: bool = False,
    timeout_seconds: float = 120.0,
) -> tuple[list[str], dict[str, Any]]:
    """Start the stdio server and call its required tool once."""
    question = question.strip()
    if not question:
        raise MCPVerificationError("Question cannot be empty.")
    if timeout_seconds <= 0:
        raise MCPVerificationError("Timeout must be greater than zero.")

    project_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment.setdefault("HF_HOME", str(project_root / ".model-cache"))
    environment.setdefault("PYTHONUTF8", "1")
    if offline:
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"

    print("[client] Preparing local MCP server process", file=sys.stderr, flush=True)
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "document_qa.server"],
        cwd=project_root,
        env=environment,
    )
    request_timeout = timedelta(seconds=timeout_seconds)
    tool_names: list[str]
    call_result: Any
    print("[client] Starting MCP stdio connection", file=sys.stderr, flush=True)
    async with stdio_client(
        parameters,
        errlog=sys.stderr,
    ) as (read_stream, write_stream):
        async with ClientSession(
            read_stream,
            write_stream,
            read_timeout_seconds=request_timeout,
        ) as session:
            print("[client] Initializing MCP session", file=sys.stderr, flush=True)
            await session.initialize()
            print("[client] Requesting tools/list", file=sys.stderr, flush=True)
            tools_result = await session.list_tools()
            tool_names = [tool.name for tool in tools_result.tools]
            if TOOL_NAME not in tool_names:
                raise MCPVerificationError(
                    f"Required MCP tool '{TOOL_NAME}' was not discovered."
                )
            print(
                f"[client] Calling {TOOL_NAME}; timeout={timeout_seconds:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            call_result = await session.call_tool(
                TOOL_NAME,
                {"question": question},
            )
            print("[client] Tool response received", file=sys.stderr, flush=True)
    print("[client] MCP server process closed", file=sys.stderr, flush=True)
    return tool_names, _validate_result(call_result)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _build_parser().parse_args()
    try:
        tools, result = asyncio.run(
            verify_server(
                args.question,
                offline=args.offline,
                timeout_seconds=args.timeout,
            )
        )
    except Exception as exc:
        raise SystemExit(f"MCP verification failed: {_error_message(exc)}") from exc
    print(format_result(tools, result))


if __name__ == "__main__":
    main()
