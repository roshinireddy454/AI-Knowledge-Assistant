from datetime import datetime, timezone

import pytest
from langchain_core.messages import AIMessage

from app.agents.agent import run_agent
from app.core.config import Settings
from app.core.exceptions import EmptyQuestionError
from app.models.domain import ChunkMetadata
from app.rag.vector_store import VectorStore
from app.services.memory_service import InMemoryConversationMemory


class FakeEmbedder:
    def __init__(self, vector: list[float]):
        self._vector = vector

    def embed_documents(self, texts):
        return [self._vector for _ in texts]

    def embed_query(self, text):
        return self._vector


class ScriptedToolCallingLLM:
    """A fake chat model that plays back a pre-written sequence of responses.

    Each script entry is either:
      - a plain string          -> a final AIMessage with that content, no tool calls
      - a list of tool-call dicts -> an AIMessage requesting those tool calls
    This lets a test dictate exactly how the "model" behaves turn by turn,
    without any real Gemini call.
    """

    def __init__(self, script: list):
        self._script = list(script)
        self._call_count = 0
        self.received_messages_history: list[list] = []

    def bind_tools(self, tools):
        return self  # real LangChain returns a new bound runnable; identity is fine for a fake

    def invoke(self, messages):
        self.received_messages_history.append(list(messages))
        step = self._script[self._call_count]
        self._call_count += 1
        if isinstance(step, str):
            return AIMessage(content=step)
        tool_calls = [
            {"name": call["name"], "args": call["args"], "id": f"call_{i}"} for i, call in enumerate(step)
        ]
        return AIMessage(content="", tool_calls=tool_calls)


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


def make_settings(tmp_path, **overrides) -> Settings:
    defaults = dict(chroma_persist_directory=str(tmp_path / "chroma"), top_k=3, max_agent_iterations=4)
    defaults.update(overrides)
    return Settings(**defaults)


def make_store_with_leave_policy(settings) -> VectorStore:
    store = VectorStore(persist_directory=settings.chroma_persist_directory)
    store.add_chunks(
        ids=["c1"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["Employees get 18 days of paid leave per year."],
        metadatas=[make_metadata("doc-1", "c1", "leave_policy.txt")],
    )
    return store


def test_agent_answers_directly_without_calling_any_tool(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)  # empty, irrelevant here

    result = run_agent(
        "Hi there!",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(["Hello! How can I help you today?"]),
        memory=InMemoryConversationMemory(),
    )

    assert result.answer == "Hello! How can I help you today?"
    assert result.tools_used == []
    assert result.sources == []
    assert result.mode == "agent"


def test_agent_uses_knowledge_search_tool_and_returns_grounded_sources(tmp_path):
    settings = make_settings(tmp_path)
    store = make_store_with_leave_policy(settings)

    script = [
        [{"name": "knowledge_base_search", "args": {"query": "leave policy"}}],
        "You get 18 days of paid leave per year, according to leave_policy.txt.",
    ]

    result = run_agent(
        "How many leave days do I get?",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(script),
        memory=InMemoryConversationMemory(),
    )

    assert "18 days" in result.answer
    assert result.tools_used == ["knowledge_base_search"]
    assert len(result.sources) == 1
    assert result.sources[0].filename == "leave_policy.txt"


def test_agent_supports_multiple_tool_calls_and_deduplicates_sources(tmp_path):
    settings = make_settings(tmp_path)
    store = make_store_with_leave_policy(settings)

    # The model chooses to search twice (e.g. reformulating) before answering.
    script = [
        [{"name": "knowledge_base_search", "args": {"query": "leave"}}],
        [{"name": "knowledge_base_search", "args": {"query": "paid time off policy"}}],
        "You get 18 days of paid leave per year.",
    ]

    result = run_agent(
        "What is the leave policy exactly?",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(script),
        memory=InMemoryConversationMemory(),
    )

    assert result.tools_used == ["knowledge_base_search", "knowledge_base_search"]
    # same single chunk was found both times -> deduplicated down to one source
    assert len(result.sources) == 1


def test_agent_stops_at_max_iterations_and_still_returns_an_answer(tmp_path):
    settings = make_settings(tmp_path, max_agent_iterations=2)
    store = make_store_with_leave_policy(settings)

    # The scripted model NEVER stops requesting tools on its own — this proves
    # the iteration cap (not the model) is what ends the loop.
    script = [
        [{"name": "knowledge_base_search", "args": {"query": "leave"}}],
        [{"name": "knowledge_base_search", "args": {"query": "leave again"}}],
        "Here is my best answer given the information found so far.",
    ]

    result = run_agent(
        "What is the leave policy?",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(script),
        memory=InMemoryConversationMemory(),
    )

    assert result.answer == "Here is my best answer given the information found so far."
    assert result.tools_used == ["knowledge_base_search", "knowledge_base_search"]


def test_agent_uses_calculator_tool(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)

    script = [
        [{"name": "calculator", "args": {"expression": "12 * 4"}}],
        "12 multiplied by 4 is 48.",
    ]

    result = run_agent(
        "What is 12 times 4?",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(script),
        memory=InMemoryConversationMemory(),
    )

    assert "48" in result.answer
    assert result.tools_used == ["calculator"]
    assert result.sources == []


def test_agent_reports_insufficient_information_when_knowledge_base_is_empty(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)  # nothing indexed

    script = [
        [{"name": "knowledge_base_search", "args": {"query": "refund policy"}}],
        "I don't have any information about that in the knowledge base.",
    ]

    result = run_agent(
        "What is the refund policy?",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(script),
        memory=InMemoryConversationMemory(),
    )

    assert "don't have" in result.answer.lower()
    assert result.sources == []
    assert result.tools_used == ["knowledge_base_search"]


def test_agent_rejects_empty_question(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)

    with pytest.raises(EmptyQuestionError):
        run_agent(
            "   ",
            settings,
            embedder=FakeEmbedder([1.0, 0.0, 0.0]),
            vector_store=store,
            llm=ScriptedToolCallingLLM(["unused"]),
            memory=InMemoryConversationMemory(),
        )


def test_agent_includes_prior_conversation_history_in_its_prompt(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)

    memory = InMemoryConversationMemory()
    memory.add_turn("conv-1", "user", "What is the leave policy?")
    memory.add_turn("conv-1", "assistant", "You get 18 days per year.")

    llm = ScriptedToolCallingLLM(["That's the same policy as before — 18 days."])

    result = run_agent(
        "Can you repeat that?",
        settings,
        conversation_id="conv-1",
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=llm,
        memory=memory,
    )

    assert result.conversation_id == "conv-1"
    first_call_messages = llm.received_messages_history[0]
    history_message = next(
        m for m in first_call_messages if "CONVERSATION HISTORY" in getattr(m, "content", "")
    )
    assert "What is the leave policy?" in history_message.content
    assert "18 days per year." in history_message.content


def test_agent_handles_an_unknown_tool_name_without_crashing(tmp_path):
    settings = make_settings(tmp_path)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)

    script = [
        [{"name": "nonexistent_tool", "args": {}}],
        "I couldn't use that tool, so here's my best answer.",
    ]

    result = run_agent(
        "Do something unusual",
        settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(script),
        memory=InMemoryConversationMemory(),
    )

    assert result.answer == "I couldn't use that tool, so here's my best answer."
    # an unrecognized tool name is never counted as a real, successful tool use
    assert result.tools_used == []


class BrokenEmbedder(FakeEmbedder):
    """Simulates a real failure inside a tool (e.g. the embeddings API is down)."""

    def embed_query(self, text):
        raise RuntimeError("embedding service unavailable")


def test_agent_recovers_when_a_tool_raises_an_exception(tmp_path):
    settings = make_settings(tmp_path)
    store = make_store_with_leave_policy(settings)

    script = [
        [{"name": "knowledge_base_search", "args": {"query": "leave"}}],
        "I ran into a problem searching just now, but here's what I can say generally.",
    ]

    result = run_agent(
        "What is the leave policy?",
        settings,
        embedder=BrokenEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        llm=ScriptedToolCallingLLM(script),
        memory=InMemoryConversationMemory(),
    )

    assert result.answer == "I ran into a problem searching just now, but here's what I can say generally."
    # the tool was found and attempted (it just failed internally) — still counted as used
    assert result.tools_used == ["knowledge_base_search"]
    assert result.sources == []
