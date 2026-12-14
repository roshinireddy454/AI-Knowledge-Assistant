from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import EmptyQuestionError
from app.models.domain import ChunkMetadata
from app.rag.vector_store import VectorStore
from app.services.chat_service import answer_question
from app.services.memory_service import InMemoryConversationMemory


class FakeEmbedder:
    """Same fake vector for every call — good enough since we control what's in the store."""

    def __init__(self, vector: list[float]):
        self._vector = vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector


class FakeLLM:
    """Returns a canned answer instead of calling Gemini — no API key, no network."""

    def __init__(self, content: str):
        self._content = content

    def invoke(self, messages):
        return SimpleNamespace(content=self._content)


class RecordingFakeLLM(FakeLLM):
    """Same as FakeLLM, but remembers the messages it was called with so a test
    can inspect the exact prompt that would have gone to Gemini."""

    def __init__(self, content: str):
        super().__init__(content)
        self.received_messages: list | None = None

    def invoke(self, messages):
        self.received_messages = messages
        return super().invoke(messages)


def make_settings(tmp_path, **overrides) -> Settings:
    defaults = dict(chroma_persist_directory=str(tmp_path / "chroma"), top_k=3)
    defaults.update(overrides)
    return Settings(**defaults)


def make_metadata(document_id: str, chunk_id: str, filename: str, page: int | None) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=document_id,
        filename=filename,
        file_type="txt",
        chunk_id=chunk_id,
        page_number=page,
        source=f"/data/documents/{filename}",
        upload_timestamp=datetime.now(timezone.utc),
    )


def test_answer_question_returns_answer_and_sources_when_context_found(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)
    store.add_chunks(
        ids=["c1"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["Employees get 18 days of paid leave per year."],
        metadatas=[make_metadata("doc-1", "c1", "leave_policy.txt", page=2)],
    )

    result = answer_question(
        "How many leave days do I get?",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=FakeLLM("You get 18 days of paid leave per year."),
    )

    assert result.answer == "You get 18 days of paid leave per year."
    assert len(result.sources) == 1
    assert result.sources[0].filename == "leave_policy.txt"
    assert result.sources[0].page == 2
    assert result.sources[0].document_id == "doc-1"


def test_answer_question_rejects_empty_question(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)

    with pytest.raises(EmptyQuestionError):
        answer_question(
            "   ",
            settings,
            embedder=FakeEmbedder([1.0, 0.0, 0.0]),
            vector_store=store,
            llm=FakeLLM("unused"),
        )


def test_answer_question_with_no_matching_context_returns_no_sources(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)  # nothing indexed

    result = answer_question(
        "What is the refund policy?",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=FakeLLM("I don't have enough information to answer that."),
    )

    assert result.sources == []
    assert "don't have enough information" in result.answer


def test_follow_up_question_carries_prior_history_into_the_prompt(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)
    store.add_chunks(
        ids=["c1"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["Employees get 18 days of paid leave per year."],
        metadatas=[make_metadata("doc-1", "c1", "leave_policy.txt", page=2)],
    )

    memory = InMemoryConversationMemory()
    embedder = FakeEmbedder([1.0, 0.0, 0.0])

    first = answer_question(
        "What is the leave policy?",
        settings,
        embedder=embedder,
        vector_store=store,
        llm=RecordingFakeLLM("The leave policy allows 18 days per year."),
        memory=memory,
    )
    assert first.conversation_id  # auto-generated since none was passed in

    follow_up_llm = RecordingFakeLLM("You can take up to 18 days.")
    second = answer_question(
        "How many days can I take?",
        settings,
        conversation_id=first.conversation_id,
        embedder=embedder,
        vector_store=store,
        llm=follow_up_llm,
        memory=memory,
    )

    assert second.conversation_id == first.conversation_id

    human_message = next(m for m in follow_up_llm.received_messages if m.type == "human")
    assert "What is the leave policy?" in human_message.content
    assert "18 days per year" in human_message.content


def test_different_conversation_ids_do_not_share_history(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)  # empty is fine here

    memory = InMemoryConversationMemory()
    embedder = FakeEmbedder([1.0, 0.0, 0.0])

    answer_question(
        "Question from conversation A",
        settings,
        conversation_id="conv-a",
        embedder=embedder,
        vector_store=store,
        llm=FakeLLM("answer A"),
        memory=memory,
    )

    llm_b = RecordingFakeLLM("answer B")
    answer_question(
        "Question from conversation B",
        settings,
        conversation_id="conv-b",
        embedder=embedder,
        vector_store=store,
        llm=llm_b,
        memory=memory,
    )

    human_message = next(m for m in llm_b.received_messages if m.type == "human")
    assert "Question from conversation A" not in human_message.content
