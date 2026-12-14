from datetime import datetime, timezone

import pytest

from app.agents.tools import AgentRunContext, build_agent_tools, evaluate_arithmetic
from app.core.config import Settings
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


def make_tools(tmp_path, memory=None, conversation_id="conv-1"):
    settings = Settings(chroma_persist_directory=str(tmp_path / "chroma"), top_k=3)
    store = VectorStore(persist_directory=settings.chroma_persist_directory)
    store.add_chunks(
        ids=["c1"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["Employees get 18 days of paid leave per year."],
        metadatas=[make_metadata("doc-1", "c1", "leave_policy.txt")],
    )
    run_context = AgentRunContext()
    memory = memory or InMemoryConversationMemory()
    tools = build_agent_tools(
        settings=settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        vector_store=store,
        memory=memory,
        conversation_id=conversation_id,
        run_context=run_context,
    )
    return {tool.name: tool for tool in tools}, run_context


def test_evaluate_arithmetic_computes_correctly():
    assert evaluate_arithmetic("2 + 3 * 4") == 14
    assert evaluate_arithmetic("(10 + 5) / 3") == 5.0
    assert evaluate_arithmetic("2 ** 5") == 32


def test_evaluate_arithmetic_rejects_unsafe_input():
    with pytest.raises((ValueError, SyntaxError)):
        evaluate_arithmetic("__import__('os').system('dir')")

    with pytest.raises((ValueError, SyntaxError)):
        evaluate_arithmetic("open('secrets.txt').read()")


def test_calculator_tool_reports_error_instead_of_crashing(tmp_path):
    tools, _ = make_tools(tmp_path)
    result = tools["calculator"].invoke({"expression": "1 / 0"})
    assert "Could not calculate" in result


def test_knowledge_base_search_tool_records_chunks_in_run_context(tmp_path):
    tools, run_context = make_tools(tmp_path)
    result = tools["knowledge_base_search"].invoke({"query": "leave policy"})

    assert "leave_policy.txt" in result
    assert len(run_context.retrieved_chunks) == 1
    assert run_context.retrieved_chunks[0].filename == "leave_policy.txt"


def test_document_lookup_tool_finds_existing_and_reports_missing(tmp_path):
    tools, _ = make_tools(tmp_path)

    found = tools["document_lookup"].invoke({"document_id_or_filename": "leave_policy"})
    assert "leave_policy.txt" in found

    missing = tools["document_lookup"].invoke({"document_id_or_filename": "nonexistent_file"})
    assert "No document matching" in missing


def test_conversation_history_tool_returns_prior_turns(tmp_path):
    memory = InMemoryConversationMemory()
    memory.add_turn("conv-1", "user", "What is the leave policy?")
    memory.add_turn("conv-1", "assistant", "18 days per year.")

    tools, _ = make_tools(tmp_path, memory=memory, conversation_id="conv-1")
    result = tools["conversation_history"].invoke({})

    assert "What is the leave policy?" in result
    assert "18 days per year." in result


def test_conversation_history_tool_reports_no_history(tmp_path):
    tools, _ = make_tools(tmp_path, conversation_id="brand-new-conversation")
    result = tools["conversation_history"].invoke({})
    assert "no prior conversation history" in result
