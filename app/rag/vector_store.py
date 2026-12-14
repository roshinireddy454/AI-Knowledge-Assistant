from pathlib import Path

import chromadb

from app.core.config import Settings
from app.models.domain import ChunkMetadata, RetrievedChunk

_COLLECTION_NAME = "knowledge_base"


def _metadata_to_chroma_dict(metadata: ChunkMetadata) -> dict:
    """Chroma metadata values must be str/int/float/bool — no None, no datetime objects."""
    data = metadata.model_dump(mode="json")
    return {key: value for key, value in data.items() if value is not None}


class VectorStore:
    """Owns every ChromaDB operation. No other module talks to chromadb directly."""

    def __init__(self, persist_directory: str, collection_name: str = _COLLECTION_NAME):
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_directory)
        # cosine space so a "1 - distance" score reads as a familiar cosine similarity
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[ChunkMetadata],
    ) -> None:
        if not ids:
            return
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=[_metadata_to_chroma_dict(m) for m in metadatas],
        )

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
        where: dict | None = None,
    ) -> list[RetrievedChunk]:
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        chunks: list[RetrievedChunk] = []
        for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    content=content,
                    score=round(1 - distance, 4),
                    document_id=metadata.get("document_id", ""),
                    filename=metadata.get("filename", ""),
                    page_number=metadata.get("page_number"),
                )
            )
        return chunks

    def document_exists(self, document_id: str) -> bool:
        existing = self._collection.get(where={"document_id": document_id}, limit=1)
        return len(existing["ids"]) > 0

    def delete_document(self, document_id: str) -> int:
        """Delete every chunk belonging to a document. Returns how many chunks were removed."""
        existing = self._collection.get(where={"document_id": document_id})
        count = len(existing["ids"])
        if count:
            self._collection.delete(where={"document_id": document_id})
        return count

    def list_documents(self) -> list[dict]:
        """One summary row per unique document currently stored, aggregated from chunk metadata."""
        all_items = self._collection.get(include=["metadatas"])

        summaries: dict[str, dict] = {}
        for metadata in all_items["metadatas"]:
            document_id = metadata.get("document_id")
            if document_id is None:
                continue
            if document_id not in summaries:
                summaries[document_id] = {
                    "document_id": document_id,
                    "filename": metadata.get("filename"),
                    "file_type": metadata.get("file_type"),
                    "upload_timestamp": metadata.get("upload_timestamp"),
                    "chunk_count": 0,
                }
            summaries[document_id]["chunk_count"] += 1

        return list(summaries.values())


def get_vector_store(settings: Settings) -> VectorStore:
    return VectorStore(persist_directory=settings.chroma_persist_directory)
