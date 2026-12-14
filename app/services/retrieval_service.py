from typing import Protocol

from app.core.config import Settings
from app.core.logging import get_logger
from app.models.domain import RetrievedChunk
from app.rag.embeddings import get_embedding_function
from app.rag.vector_store import VectorStore, get_vector_store

logger = get_logger(__name__)


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


def retrieve_relevant_chunks(
    question: str,
    settings: Settings,
    embedder: QueryEmbedder | None = None,
    vector_store: VectorStore | None = None,
) -> list[RetrievedChunk]:
    """Question -> embedding -> ChromaDB similarity search -> structured results."""
    embedder = embedder or get_embedding_function(settings)
    vector_store = vector_store or get_vector_store(settings)

    query_embedding = embedder.embed_query(question)
    results = vector_store.similarity_search(query_embedding=query_embedding, top_k=settings.top_k)

    logger.info("retrieval finished | top_k=%d results=%d", settings.top_k, len(results))
    return results
