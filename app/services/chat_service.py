from typing import Protocol
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import EmptyQuestionError
from app.core.logging import get_logger
from app.models.domain import RagAnswer, SourceRef
from app.rag.embeddings import get_embedding_function
from app.rag.llm import extract_answer_text, get_chat_model
from app.rag.prompts import build_rag_messages
from app.rag.vector_store import VectorStore, get_vector_store
from app.services.memory_service import ConversationMemory, get_memory_service
from app.services.retrieval_service import QueryEmbedder, retrieve_relevant_chunks

logger = get_logger(__name__)


class ChatModel(Protocol):
    def invoke(self, messages: list) -> object: ...


def answer_question(
    question: str,
    settings: Settings,
    conversation_id: str | None = None,
    embedder: QueryEmbedder | None = None,
    vector_store: VectorStore | None = None,
    llm: ChatModel | None = None,
    memory: ConversationMemory | None = None,
) -> RagAnswer:
    """The Normal RAG path: question -> retrieval -> prompt -> LLM -> answer + sources.

    A conversation_id ties this call to prior turns. If none is given, a new one
    is generated and returned — the caller passes it back on the next call to
    continue the same conversation (see follow-up-question tests in test_chat.py).
    """
    if not question or not question.strip():
        raise EmptyQuestionError("question must not be empty")

    conversation_id = conversation_id or uuid4().hex

    embedder = embedder or get_embedding_function(settings)
    vector_store = vector_store or get_vector_store(settings)
    llm = llm or get_chat_model(settings)
    memory = memory or get_memory_service()

    history = memory.get_history(conversation_id, max_messages=settings.max_history_messages)

    chunks = retrieve_relevant_chunks(question, settings, embedder=embedder, vector_store=vector_store)
    messages = build_rag_messages(question=question, context_chunks=chunks, history=history)

    response = llm.invoke(messages)
    answer_text = extract_answer_text(getattr(response, "content", response))

    memory.add_turn(conversation_id, "user", question)
    memory.add_turn(conversation_id, "assistant", answer_text)

    sources = [
        SourceRef(
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page_number,
            chunk_id=chunk.chunk_id,
        )
        for chunk in chunks
    ]

    logger.info(
        "chat answer generated | conversation_id=%s sources=%d",
        conversation_id,
        len(sources),
    )
    return RagAnswer(answer=answer_text, sources=sources, conversation_id=conversation_id, mode="rag")
