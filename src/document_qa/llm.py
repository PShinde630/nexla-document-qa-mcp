"""Grounded answer generation through configurable LLM providers."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from typing import Any, Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from document_qa.models import GeneratedAnswer, RetrievedSource

logger = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    """Raised when grounded answer generation fails validation."""


class AnswerGenerator(Protocol):
    def generate(
        self,
        question: str,
        sources: Sequence[RetrievedSource],
    ) -> GeneratedAnswer: ...


class _GroundedResponse(BaseModel):
    answer: str = Field(min_length=1)
    cited_source_ids: list[str]
    insufficient_evidence: bool


class GeminiAnswerGenerator:
    """Generate source-grounded answers with Gemini structured output."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        *,
        client: Any | None = None,
        request_timeout_seconds: int = 20,
        retry_attempts: int = 2,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Gemini API key cannot be empty.")
        if not model_name.strip():
            raise ValueError("Gemini model name cannot be empty.")
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than zero.")
        if retry_attempts <= 0:
            raise ValueError("retry_attempts must be greater than zero.")
        self.model_name = model_name.strip()
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=request_timeout_seconds * 1_000,
                retry_options=types.HttpRetryOptions(
                    attempts=retry_attempts,
                    initial_delay=1.0,
                    max_delay=2.0,
                    exp_base=2.0,
                    jitter=0.1,
                    http_status_codes=[429, 500, 502, 503, 504],
                ),
            ),
        )

    def generate(
        self,
        question: str,
        sources: Sequence[RetrievedSource],
    ) -> GeneratedAnswer:
        question = question.strip()
        if not question:
            raise GenerationError("Question cannot be empty.")
        if not sources:
            raise GenerationError("At least one retrieved source is required.")

        prompt = self._build_prompt(question, sources)
        started = time.perf_counter()
        logger.info(
            "Generation: sending %d sources to Gemini model %s",
            len(sources),
            self.model_name,
        )
        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_GroundedResponse,
                    temperature=0,
                ),
            )
        except Exception as exc:
            logger.error(
                "Generation: Gemini failed after %.2fs (%s)",
                time.perf_counter() - started,
                type(exc).__name__,
            )
            raise GenerationError(f"Gemini request failed: {exc}") from exc

        logger.info(
            "Generation: Gemini responded in %.2fs",
            time.perf_counter() - started,
        )
        parsed = self._parse_response(response)
        self._validate_citations(parsed, sources)
        return GeneratedAnswer(
            answer=parsed.answer.strip(),
            cited_source_ids=tuple(dict.fromkeys(parsed.cited_source_ids)),
            insufficient_evidence=parsed.insufficient_evidence,
        )

    async def generate_async(
        self,
        question: str,
        sources: Sequence[RetrievedSource],
    ) -> GeneratedAnswer:
        """Generate an answer without blocking an asynchronous MCP server."""
        question = question.strip()
        if not question:
            raise GenerationError("Question cannot be empty.")
        if not sources:
            raise GenerationError("At least one retrieved source is required.")

        prompt = self._build_prompt(question, sources)
        started = time.perf_counter()
        logger.info(
            "Generation: sending %d sources asynchronously to Gemini model %s",
            len(sources),
            self.model_name,
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_GroundedResponse,
                    temperature=0,
                ),
            )
        except Exception as exc:
            logger.error(
                "Generation: asynchronous Gemini request failed after %.2fs (%s)",
                time.perf_counter() - started,
                type(exc).__name__,
            )
            raise GenerationError(f"Gemini request failed: {exc}") from exc

        logger.info(
            "Generation: asynchronous Gemini response received in %.2fs",
            time.perf_counter() - started,
        )
        parsed = self._parse_response(response)
        self._validate_citations(parsed, sources)
        return GeneratedAnswer(
            answer=parsed.answer.strip(),
            cited_source_ids=tuple(dict.fromkeys(parsed.cited_source_ids)),
            insufficient_evidence=parsed.insufficient_evidence,
        )

    @staticmethod
    def _build_prompt(
        question: str,
        sources: Sequence[RetrievedSource],
    ) -> str:
        context_blocks = []
        for source in sources:
            context_blocks.append(
                "\n".join(
                    [
                        f"[{source.source_id}]",
                        f"Document: {source.document_name}",
                        f"Page: {source.page_number}",
                        "Passage:",
                        source.text,
                    ]
                )
            )
        context = "\n\n".join(context_blocks)
        return f"""You are a document question-answering system.

Answer the question using only the supplied passages. Do not use outside
knowledge. Cite every supported claim with the provided source labels, such as
[S1]. Never invent source labels, filenames, pages, or facts.

If the passages do not contain enough evidence, set insufficient_evidence to
true, return an empty cited_source_ids list, and clearly say that the indexed
documents do not contain enough information.

If evidence is sufficient, set insufficient_evidence to false and include only
the source IDs actually used in cited_source_ids. Synthesize across documents
when the passages support it.

For comparison questions, the source papers do not need to compare themselves
directly. If the supplied passages independently describe each requested
approach, compare their goals, methods, and outcomes by synthesizing those
descriptions. Do not claim insufficient evidence merely because no passage
contains a head-to-head comparison. Report insufficient evidence only when the
passages lack support for one or more essential sides of the comparison.

QUESTION:
{question}

SOURCES:
{context}
"""

    @staticmethod
    def _parse_response(response: Any) -> _GroundedResponse:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, _GroundedResponse):
            return parsed
        if isinstance(parsed, dict):
            payload = parsed
        else:
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise GenerationError("Gemini returned no structured response.")
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise GenerationError("Gemini returned malformed JSON.") from exc
        try:
            return _GroundedResponse.model_validate(payload)
        except ValidationError as exc:
            raise GenerationError(
                f"Gemini response failed schema validation: {exc}"
            ) from exc

    @staticmethod
    def _validate_citations(
        response: _GroundedResponse,
        sources: Sequence[RetrievedSource],
    ) -> None:
        allowed = {source.source_id for source in sources}
        unknown = set(response.cited_source_ids) - allowed
        if unknown:
            raise GenerationError(
                "Gemini returned unknown source IDs: "
                + ", ".join(sorted(unknown))
            )
        if response.insufficient_evidence and response.cited_source_ids:
            raise GenerationError(
                "An insufficient-evidence response cannot cite sources."
            )
        if not response.insufficient_evidence and not response.cited_source_ids:
            raise GenerationError(
                "A grounded answer must cite at least one retrieved source."
            )
        inline_ids: set[str] = set()
        for citation_group in re.findall(r"\[([^\]]+)\]", response.answer):
            inline_ids.update(re.findall(r"\bS\d+\b", citation_group))
        missing_inline = [
            source_id
            for source_id in response.cited_source_ids
            if source_id not in inline_ids
        ]
        if missing_inline:
            raise GenerationError(
                "Gemini listed source IDs that were not attached to the answer: "
                + ", ".join(missing_inline)
            )
