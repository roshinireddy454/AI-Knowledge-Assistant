from functools import lru_cache

from app.core.config import get_settings
from app.rag.embeddings import get_embedding_function
from app.rag.llm import get_chat_model
from app.rag.vector_store import VectorStore, get_vector_store
from app.services.feedback_service import FeedbackStore
from app.services.memory_service import ConversationMemory, get_memory_service


@lru_cache
def get_vector_store_singleton() -> VectorStore:
    """One VectorStore (and its ChromaDB client) reused across every request."""
    return get_vector_store(get_settings())


@lru_cache
def get_embedder_singleton():
    return get_embedding_function(get_settings())


@lru_cache
def get_llm_singleton():
    return get_chat_model(get_settings())


def get_memory() -> ConversationMemory:
    return get_memory_service()


@lru_cache
def get_feedback_store() -> FeedbackStore:
    return FeedbackStore(get_settings().feedback_file)
