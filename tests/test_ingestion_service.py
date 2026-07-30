from pathlib import Path

import pytest

from document_qa.config import Settings
from document_qa.ingestion_service import IngestionService
from document_qa.models import ExtractedPage


class WordTokenizer:
    def __init__(self) -> None:
        self.words: dict[str, int] = {}
        self.reverse: dict[int, str] = {}

    def encode(
        self, text: str, *, add_special_tokens: bool, verbose: bool = True
    ) -> list[int]:
        result = []
        for word in text.split():
            if word not in self.words:
                token_id = len(self.words) + 1
                self.words[word] = token_id
                self.reverse[token_id] = word
            result.append(self.words[word])
        return result

    def decode(self, token_ids, **kwargs) -> str:
        return " ".join(self.reverse[token_id] for token_id in token_ids)


class FakeEmbedder:
    tokenizer = WordTokenizer()

    def embed_documents(self, texts):
        return [[float(index), 1.0] for index, _ in enumerate(texts)]


class BrokenEmbedder(FakeEmbedder):
    def embed_documents(self, texts):
        raise RuntimeError("embedding failed")


class RecordingStore:
    def __init__(self) -> None:
        self.records: dict[str, object] = {"old-record": object()}
        self.reset_calls = 0

    @property
    def count(self) -> int:
        return len(self.records)

    def reset_collection(self) -> None:
        self.reset_calls += 1
        self.records.clear()

    def upsert_chunks(self, chunks, embeddings, *, batch_size=64) -> int:
        self.records.update({chunk.chunk_id: chunk for chunk in chunks})
        return len(chunks)


def make_settings(path: Path) -> Settings:
    return Settings(
        data_dir=path / "data",
        chroma_dir=path / "chroma",
        chroma_collection="test_collection",
        embedding_model="fake",
        llm_provider="gemini",
        gemini_api_key=None,
        gemini_model="gemini",
        ollama_model="ollama",
        ollama_base_url="http://localhost",
        retrieval_candidate_k=12,
        retrieval_context_k=6,
        chunk_size_tokens=5,
        chunk_overlap_tokens=1,
    )


def make_pages(pdf_paths) -> list[ExtractedPage]:
    return [
        ExtractedPage(
            document_id="doc-a",
            document_name=pdf_paths[0].name,
            document_path=pdf_paths[0],
            page_number=1,
            text="one two three four\n\nfive six seven eight",
        ),
        ExtractedPage(
            document_id="doc-b",
            document_name=pdf_paths[1].name,
            document_path=pdf_paths[1],
            page_number=1,
            text="nine ten eleven",
        ),
    ]


def discover(_path: Path) -> list[Path]:
    return [Path("a.pdf"), Path("b.pdf")]


def test_ingestion_reports_pipeline_counts_and_replaces_old_records(
    workspace_tmp_path: Path,
) -> None:
    store = RecordingStore()
    service = IngestionService(
        make_settings(workspace_tmp_path),
        embedder=FakeEmbedder(),
        vector_store=store,
        pdf_discoverer=discover,
        page_extractor=make_pages,
    )

    report = service.run()

    assert report.documents == 2
    assert report.pages == 2
    assert report.chunks == 3
    assert report.embeddings == 3
    assert report.stored_records == 3
    assert store.count == 3
    assert "old-record" not in store.records


def test_repeat_ingestion_does_not_accumulate_records(
    workspace_tmp_path: Path,
) -> None:
    store = RecordingStore()
    service = IngestionService(
        make_settings(workspace_tmp_path),
        embedder=FakeEmbedder(),
        vector_store=store,
        pdf_discoverer=discover,
        page_extractor=make_pages,
    )

    first = service.run()
    second = service.run()

    assert first.stored_records == second.stored_records == 3
    assert store.count == 3
    assert store.reset_calls == 2


def test_embedding_failure_preserves_previous_collection(
    workspace_tmp_path: Path,
) -> None:
    store = RecordingStore()
    service = IngestionService(
        make_settings(workspace_tmp_path),
        embedder=BrokenEmbedder(),
        vector_store=store,
        pdf_discoverer=discover,
        page_extractor=make_pages,
    )

    with pytest.raises(RuntimeError, match="embedding failed"):
        service.run()

    assert store.reset_calls == 0
    assert list(store.records) == ["old-record"]
