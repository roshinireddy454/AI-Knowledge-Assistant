from datetime import datetime, timezone

from app.core.config import Settings
from app.models.domain import ChunkMetadata
from app.rag.vector_store import VectorStore
from app.services.retrieval_service import retrieve_relevant_chunks


class FakeEmbedder:
    def __init__(self, vector: list[float]):
        self._vector = vector

    def embed_query(self, text: str) -> list[float]:
        return self._vector


def make_metadata(document_id: str, chunk_id: str, filename: str, page: int | None = None) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=document_id,
        filename=filename,
        file_type="txt",
        chunk_id=chunk_id,
        page_number=page,
        source=f"/data/documents/{filename}",
        upload_timestamp=datetime.now(timezone.utc),
    )


def test_retrieve_relevant_chunks_returns_matches_with_metadata(tmp_path):
    settings = Settings(chroma_persist_directory=str(tmp_path / "chroma"), top_k=2)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)
    store.add_chunks(
        ids=["c1"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["Leave policy text."],
        metadatas=[make_metadata("doc-1", "c1", "leave.txt", page=1)],
    )

    results = retrieve_relevant_chunks(
        "leave policy", settings, embedder=FakeEmbedder([1.0, 0.0, 0.0]), vector_store=store
    )

    assert len(results) == 1
    assert results[0].filename == "leave.txt"
    assert results[0].page_number == 1
    assert results[0].document_id == "doc-1"


def test_retrieve_relevant_chunks_returns_empty_list_for_empty_knowledge_base(tmp_path):
    settings = Settings(chroma_persist_directory=str(tmp_path / "chroma"), top_k=4)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)  # nothing indexed

    results = retrieve_relevant_chunks(
        "anything at all", settings, embedder=FakeEmbedder([1.0, 0.0, 0.0]), vector_store=store
    )

    assert results == []


def test_retrieve_relevant_chunks_respects_top_k_limit(tmp_path):
    settings = Settings(chroma_persist_directory=str(tmp_path / "chroma"), top_k=2)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)
    store.add_chunks(
        ids=["a", "b", "c"],
        embeddings=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]],
        documents=["A", "B", "C"],
        metadatas=[
            make_metadata("doc-1", "a", "f.txt"),
            make_metadata("doc-1", "b", "f.txt"),
            make_metadata("doc-1", "c", "f.txt"),
        ],
    )

    results = retrieve_relevant_chunks(
        "query", settings, embedder=FakeEmbedder([1.0, 0.0, 0.0]), vector_store=store
    )

    assert len(results) == 2  # top_k=2, even though 3 chunks exist
