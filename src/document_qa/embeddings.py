"""Local sentence-transformer embeddings for documents and questions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class EmbeddingError(RuntimeError):
    """Raised when text cannot be converted into embeddings."""


class SentenceModel(Protocol):
    """Minimal sentence-transformers interface used by the application."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Generate normalized local embeddings with one reusable model instance."""

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 32,
        model: SentenceModel | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        self.model_name = model_name
        self.batch_size = batch_size
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(model_name, device="cpu")
            except Exception as exc:
                raise EmbeddingError(
                    f"Unable to load embedding model '{model_name}': {exc}"
                ) from exc
        self._model = model
        self._dimension: int | None = None
        self._is_bge = model_name.casefold().startswith("baai/bge-")

    @property
    def dimension(self) -> int | None:
        """Return the embedding dimension after the first encoding call."""
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a non-empty collection of document chunks."""
        return self._embed(texts, input_name="document texts")

    def embed_query(self, question: str) -> list[float]:
        """Embed one non-empty natural-language question."""
        if not question.strip():
            raise EmbeddingError("Question cannot be empty.")
        text = question
        if self._is_bge:
            text = (
                "Represent this sentence for searching relevant passages: "
                f"{question}"
            )
        return self._embed([text], input_name="question")[0]

    @property
    def tokenizer(self):
        """Expose the model tokenizer for token-aware chunk construction."""
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            raise EmbeddingError("Embedding model does not expose a tokenizer.")
        return tokenizer

    @property
    def max_sequence_length(self) -> int:
        value = getattr(self._model, "max_seq_length", None)
        if not isinstance(value, int) or value <= 0:
            raise EmbeddingError("Embedding model has no valid sequence limit.")
        return value

    def _embed(
        self,
        texts: Sequence[str],
        *,
        input_name: str,
    ) -> list[list[float]]:
        values = list(texts)
        if not values:
            raise EmbeddingError(f"{input_name.capitalize()} cannot be empty.")
        if any(not text.strip() for text in values):
            raise EmbeddingError(
                f"{input_name.capitalize()} cannot contain blank text."
            )

        try:
            vectors = self._model.encode(
                values,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Embedding generation failed for {input_name}: {exc}"
            ) from exc

        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(values):
            raise EmbeddingError(
                "Embedding model returned an unexpected vector shape."
            )
        if array.shape[1] == 0 or not np.isfinite(array).all():
            raise EmbeddingError("Embedding model returned invalid vectors.")

        self._dimension = int(array.shape[1])
        return array.tolist()
