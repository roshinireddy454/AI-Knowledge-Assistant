from app.core.config import Settings
from app.rag.vector_store import get_vector_store
from app.services.ingestion_service import index_document, ingest_document


class FakeEmbedder:
    """Stands in for the real Gemini embedder so this test needs no API key or network call."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def make_settings(tmp_path, **overrides) -> Settings:
    defaults = dict(
        documents_directory=str(tmp_path / "documents"),
        chroma_persist_directory=str(tmp_path / "chroma"),
        allowed_file_types="txt,pdf,docx,md",
        chunk_size=50,
        chunk_overlap=10,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_index_document_stores_chunks_in_vector_store(tmp_path):
    settings = make_settings(tmp_path)
    text = "This project answers questions about internal policy documents. " * 10
    document = ingest_document(text.encode("utf-8"), "policy.txt", settings)

    indexed_count = index_document(document, settings, embedder=FakeEmbedder())

    assert indexed_count == len(document.chunks)

    store = get_vector_store(settings)
    assert store.document_exists(document.document_id) is True

    results = store.similarity_search(query_embedding=[0.1, 0.2, 0.3], top_k=len(document.chunks))
    assert len(results) == len(document.chunks)
    assert all(r.document_id == document.document_id for r in results)
