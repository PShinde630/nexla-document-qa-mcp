import numpy as np
import pytest

from document_qa.embeddings import EmbeddingError, SentenceTransformerEmbedder


class FakeSentenceModel:
    def __init__(self, vectors: np.ndarray | None = None) -> None:
        self.vectors = vectors
        self.calls: list[dict[str, object]] = []

    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
        self.calls.append({"sentences": sentences, **kwargs})
        if self.vectors is not None:
            return self.vectors
        return np.asarray(
            [[float(index + 1), 0.5] for index, _ in enumerate(sentences)],
            dtype=np.float32,
        )


def test_embed_documents_uses_normalized_batch_encoding() -> None:
    model = FakeSentenceModel()
    embedder = SentenceTransformerEmbedder(
        "fake-model",
        batch_size=8,
        model=model,
    )

    vectors = embedder.embed_documents(["first chunk", "second chunk"])

    assert vectors == [[1.0, 0.5], [2.0, 0.5]]
    assert embedder.dimension == 2
    assert model.calls == [
        {
            "sentences": ["first chunk", "second chunk"],
            "batch_size": 8,
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "normalize_embeddings": True,
        }
    ]


def test_embed_query_returns_one_vector() -> None:
    embedder = SentenceTransformerEmbedder(
        "fake-model",
        model=FakeSentenceModel(),
    )

    assert embedder.embed_query("What is KGLM?") == [1.0, 0.5]


def test_bge_query_uses_retrieval_instruction() -> None:
    model = FakeSentenceModel()
    embedder = SentenceTransformerEmbedder(
        "BAAI/bge-small-en-v1.5",
        model=model,
    )

    embedder.embed_query("What is KGLM?")

    assert model.calls[0]["sentences"] == [
        "Represent this sentence for searching relevant passages: What is KGLM?"
    ]


@pytest.mark.parametrize("texts", [[], [""], ["valid", "   "]])
def test_embed_documents_rejects_missing_text(texts: list[str]) -> None:
    embedder = SentenceTransformerEmbedder(
        "fake-model",
        model=FakeSentenceModel(),
    )

    with pytest.raises(EmbeddingError):
        embedder.embed_documents(texts)


def test_embed_query_rejects_blank_question() -> None:
    embedder = SentenceTransformerEmbedder(
        "fake-model",
        model=FakeSentenceModel(),
    )

    with pytest.raises(EmbeddingError, match="Question cannot be empty"):
        embedder.embed_query("   ")


def test_embedder_rejects_unexpected_model_shape() -> None:
    model = FakeSentenceModel(np.asarray([1.0, 2.0], dtype=np.float32))
    embedder = SentenceTransformerEmbedder("fake-model", model=model)

    with pytest.raises(EmbeddingError, match="unexpected vector shape"):
        embedder.embed_documents(["one"])


def test_embedder_wraps_model_failures() -> None:
    class BrokenModel(FakeSentenceModel):
        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            raise RuntimeError("model unavailable")

    embedder = SentenceTransformerEmbedder("fake-model", model=BrokenModel())

    with pytest.raises(EmbeddingError, match="model unavailable"):
        embedder.embed_query("question")
