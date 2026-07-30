"""Verify Gemini connectivity independently of retrieval and MCP."""

from __future__ import annotations

import asyncio
import time

from google import genai
from google.genai import types

from document_qa.config import Settings


async def check() -> None:
    settings = Settings.from_env()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=20_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    started = time.perf_counter()
    print(f"Testing Gemini model: {settings.gemini_model}", flush=True)
    try:
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=settings.gemini_model,
                contents="Reply with only the word OK.",
            ),
            timeout=30,
        )
        print(f"Response time: {time.perf_counter() - started:.2f}s")
        print(f"Response: {(response.text or '').strip()}")
    finally:
        await client.aio.aclose()


def main() -> None:
    try:
        asyncio.run(check())
    except Exception as exc:
        raise SystemExit(
            f"Gemini connectivity check failed: {type(exc).__name__}: {exc}"
        ) from exc


if __name__ == "__main__":
    main()
