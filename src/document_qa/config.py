"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(ValueError):
    """Raised when application configuration is invalid."""


def _positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero.")
    return value


def _bounded_float(name: str, default: float) -> float:
    raw_value = os.getenv(name, str(default))
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number.") from exc
    if not 0.0 <= value <= 1.0:
        raise ConfigurationError(f"{name} must be between 0 and 1.")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings shared by ingestion and query services."""

    data_dir: Path
    chroma_dir: Path
    chroma_collection: str
    embedding_model: str
    llm_provider: str
    gemini_api_key: str | None
    gemini_model: str
    ollama_model: str
    ollama_base_url: str
    retrieval_candidate_k: int
    retrieval_context_k: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    retrieval_min_score: float = 0.60

    @classmethod
    def from_env(cls, *, load_env_file: bool = True) -> "Settings":
        if load_env_file:
            load_dotenv()

        settings = cls(
            data_dir=Path(os.getenv("DATA_DIR", "./data")).expanduser(),
            chroma_dir=Path(os.getenv("CHROMA_DIR", "./.chroma")).expanduser(),
            chroma_collection=os.getenv("CHROMA_COLLECTION", "document_qa").strip(),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                "BAAI/bge-small-en-v1.5",
            ).strip(),
            llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            gemini_model=os.getenv(
                "GEMINI_MODEL",
                "gemini-3.1-flash-lite",
            ).strip(),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip(),
            ollama_base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ).rstrip("/"),
            retrieval_candidate_k=_positive_int("RETRIEVAL_CANDIDATE_K", 12),
            retrieval_context_k=_positive_int("RETRIEVAL_CONTEXT_K", 6),
            retrieval_min_score=_bounded_float("RETRIEVAL_MIN_SCORE", 0.60),
            chunk_size_tokens=_positive_int("CHUNK_SIZE_TOKENS", 450),
            chunk_overlap_tokens=_positive_int("CHUNK_OVERLAP_TOKENS", 60),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.chroma_collection:
            raise ConfigurationError("CHROMA_COLLECTION cannot be empty.")
        if not self.embedding_model:
            raise ConfigurationError("EMBEDDING_MODEL cannot be empty.")
        if self.llm_provider not in {"gemini", "ollama"}:
            raise ConfigurationError(
                "LLM_PROVIDER must be either 'gemini' or 'ollama'."
            )
        if self.retrieval_context_k > self.retrieval_candidate_k:
            raise ConfigurationError(
                "RETRIEVAL_CONTEXT_K cannot exceed RETRIEVAL_CANDIDATE_K."
            )
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ConfigurationError(
                "CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS."
            )
