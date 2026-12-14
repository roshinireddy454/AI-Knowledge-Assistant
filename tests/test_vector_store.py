from datetime import datetime, timezone

from app.models.domain import ChunkMetadata
from app.rag.vector_store import VectorStore


def make_metadata(document_id: str, chunk_id: str, filename: str) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=document_id,
        filename=filename,
        file_type="txt",
        chunk_id=chunk_id,
        page_number=None,
        source=f"/data/documents/{filename}",
        upload_timestamp=datetime.now(timezone.utc),
    )


def test_similarity_search_ranks_closest_vector_first(tmp_path):
    store = VectorStore(persist_directory=str(tmp_path))

    store.add_chunks(
        ids=["chunk-cats", "chunk-dogs", "chunk-cars"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        documents=["Cats are independent pets.", "Dogs are loyal pets.", "Cars need fuel."],
        metadatas=[
            make_metadata("doc-1", "chunk-cats", "pets.txt"),
            make_metadata("doc-1", "chunk-dogs", "pets.txt"),
            make_metadata("doc-2", "chunk-cars", "vehicles.txt"),
        ],
    )

    results = store.similarity_search(query_embedding=[0.9, 0.1, 0.0], top_k=3)

    assert results[0].chunk_id == "chunk-cats"
    assert results[0].score > 0.9

    cars_result = next(r for r in results if r.chunk_id == "chunk-cars")
    assert cars_result.score < 0.2


def test_document_exists_and_delete(tmp_path):
    store = VectorStore(persist_directory=str(tmp_path))
    store.add_chunks(
        ids=["c1"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["some content"],
        metadatas=[make_metadata("doc-1", "c1", "a.txt")],
    )

    assert store.document_exists("doc-1") is True
    assert store.document_exists("doc-missing") is False

    deleted_count = store.delete_document("doc-1")
    assert deleted_count == 1
    assert store.document_exists("doc-1") is False


def test_list_documents_aggregates_chunk_counts(tmp_path):
    store = VectorStore(persist_directory=str(tmp_path))
    store.add_chunks(
        ids=["a1", "a2", "b1"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        documents=["a1 text", "a2 text", "b1 text"],
        metadatas=[
            make_metadata("doc-a", "a1", "a.txt"),
            make_metadata("doc-a", "a2", "a.txt"),
            make_metadata("doc-b", "b1", "b.txt"),
        ],
    )

    summaries = {doc["document_id"]: doc for doc in store.list_documents()}

    assert summaries["doc-a"]["chunk_count"] == 2
    assert summaries["doc-a"]["filename"] == "a.txt"
    assert summaries["doc-b"]["chunk_count"] == 1
