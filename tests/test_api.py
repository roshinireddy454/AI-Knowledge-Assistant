from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import dependencies as deps
from app.core.config import Settings, get_settings
from app.main import app
from app.rag.vector_store import VectorStore
from app.services.memory_service import InMemoryConversationMemory


class FakeEmbedder:
    def __init__(self, vector: list[float]):
        self._vector = vector

    def embed_documents(self, texts):
        return [self._vector for _ in texts]

    def embed_query(self, text):
        return self._vector


class FakeLLM:
    """Answers directly (no tool calls) — works for both /chat and /agent/chat."""

    def __init__(self, content: str):
        self._content = content

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return SimpleNamespace(content=self._content, tool_calls=[])


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        documents_directory=str(tmp_path / "documents"),
        chroma_persist_directory=str(tmp_path / "chroma"),
        allowed_file_types="txt,pdf,docx,md",
        max_upload_size_mb=1,
        chunk_size=200,
        chunk_overlap=20,
        top_k=3,
    )
    vector_store = VectorStore(persist_directory=settings.chroma_persist_directory)
    embedder = FakeEmbedder([1.0, 0.0, 0.0])
    llm = FakeLLM("This is a test answer based on the provided context.")
    memory = InMemoryConversationMemory()

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[deps.get_vector_store_singleton] = lambda: vector_store
    app.dependency_overrides[deps.get_embedder_singleton] = lambda: embedder
    app.dependency_overrides[deps.get_llm_singleton] = lambda: llm
    app.dependency_overrides[deps.get_memory] = lambda: memory

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_upload_document_returns_document_id_and_chunk_count(client):
    content = b"This is a policy document about paid leave. " * 20
    response = client.post(
        "/documents/upload",
        files={"file": ("leave_policy.txt", content, "text/plain")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "leave_policy.txt"
    assert body["status"] == "indexed"
    assert body["chunk_count"] > 0


def test_upload_unsupported_file_type_returns_400(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("virus.exe", b"not really an executable", "application/octet-stream")},
    )
    assert response.status_code == 400


def test_upload_with_blank_filename_is_rejected(client):
    # Starlette's own multipart parsing rejects an empty filename before our
    # route even runs (422) — our `if not file.filename` check in documents.py
    # is a defensive guard for filename=None, which isn't reachable via a real
    # multipart upload. Either way, a blank filename must never succeed.
    response = client.post(
        "/documents/upload",
        files={"file": ("", b"some content", "text/plain")},
    )
    assert response.status_code == 422


def test_list_documents_after_upload(client):
    content = b"Vehicles need regular maintenance. " * 20
    upload = client.post(
        "/documents/upload",
        files={"file": ("vehicles.txt", content, "text/plain")},
    )
    document_id = upload.json()["document_id"]

    response = client.get("/documents")
    assert response.status_code == 200
    documents = response.json()["documents"]
    assert any(doc["document_id"] == document_id for doc in documents)


def test_delete_document_removes_it_and_repeat_delete_returns_404(client):
    content = b"Temporary document content for deletion test. " * 20
    upload = client.post(
        "/documents/upload",
        files={"file": ("temp.txt", content, "text/plain")},
    )
    document_id = upload.json()["document_id"]

    delete_response = client.delete(f"/documents/{document_id}")
    assert delete_response.status_code == 200
    assert delete_response.json()["deleted_chunks"] > 0

    repeat_delete = client.delete(f"/documents/{document_id}")
    assert repeat_delete.status_code == 404


def test_chat_returns_answer_and_sources(client):
    content = b"Employees get 18 days of paid leave per year. " * 10
    client.post("/documents/upload", files={"file": ("leave.txt", content, "text/plain")})

    response = client.post("/chat", json={"message": "How many leave days do I get?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "This is a test answer based on the provided context."
    assert body["mode"] == "rag"
    assert len(body["sources"]) > 0
    assert body["conversation_id"]


def test_chat_rejects_empty_message(client):
    response = client.post("/chat", json={"message": "   "})
    assert response.status_code == 422


def test_agent_chat_returns_answer(client):
    response = client.post("/agent/chat", json={"message": "Hello!"})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "agent"
    assert body["answer"] == "This is a test answer based on the provided context."
    assert body["tools_used"] == []


class ExplodingLLM:
    """Simulates a real, unexpected failure (a provider outage, a bug) — not
    one of our own typed AppErrors."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        raise RuntimeError("simulated unexpected provider failure: boom")


def test_unexpected_error_returns_safe_500_without_leaking_details(client):
    app.dependency_overrides[deps.get_llm_singleton] = lambda: ExplodingLLM()

    # TestClient re-raises exceptions into the test by default, even when our own
    # exception handler already turned it into a response — raise_server_exceptions=False
    # is what makes it behave like a real HTTP client and hand back that response instead.
    with TestClient(app, raise_server_exceptions=False) as safe_client:
        response = safe_client.post("/chat", json={"message": "This will explode"})

    assert response.status_code == 500
    assert response.json() == {"detail": "An unexpected error occurred. Please try again."}
    assert "RuntimeError" not in response.text
    assert "boom" not in response.text


def test_list_conversations_after_chatting(client):
    content = b"Employees get 18 days of paid leave per year. " * 10
    client.post("/documents/upload", files={"file": ("leave.txt", content, "text/plain")})

    chat_response = client.post("/chat", json={"message": "How many leave days do I get?"})
    conversation_id = chat_response.json()["conversation_id"]

    response = client.get("/conversations")

    assert response.status_code == 200
    conversations = response.json()["conversations"]
    assert any(c["conversation_id"] == conversation_id for c in conversations)
    matching = next(c for c in conversations if c["conversation_id"] == conversation_id)
    assert matching["title"] == "How many leave days do I get?"
    assert matching["message_count"] == 2  # one user turn, one assistant turn


def test_get_conversation_detail_returns_full_history(client):
    first = client.post("/chat", json={"message": "What is the leave policy?"})
    conversation_id = first.json()["conversation_id"]
    client.post("/chat", json={"conversation_id": conversation_id, "message": "How many days exactly?"})

    response = client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == conversation_id
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]


def test_get_conversation_detail_returns_404_for_unknown_id(client):
    response = client.get("/conversations/does-not-exist")
    assert response.status_code == 404


def test_delete_conversation_clears_its_history(client):
    chat_response = client.post("/chat", json={"message": "Hello"})
    conversation_id = chat_response.json()["conversation_id"]

    delete_response = client.delete(f"/conversations/{conversation_id}")
    assert delete_response.status_code == 200

    detail_response = client.get(f"/conversations/{conversation_id}")
    assert detail_response.status_code == 404


def test_submit_and_list_feedback(client):
    chat_response = client.post("/chat", json={"message": "How many leave days do I get?"})
    conversation_id = chat_response.json()["conversation_id"]
    answer = chat_response.json()["answer"]

    submit_response = client.post(
        "/feedback",
        json={
            "conversation_id": conversation_id,
            "question": "How many leave days do I get?",
            "answer": answer,
            "rating": "up",
            "comment": "Very helpful",
        },
    )
    assert submit_response.status_code == 200
    assert submit_response.json()["status"] == "recorded"

    list_response = client.get("/feedback")
    assert list_response.status_code == 200
    records = list_response.json()["feedback"]
    assert any(r["conversation_id"] == conversation_id and r["rating"] == "up" for r in records)


def test_submit_feedback_rejects_invalid_rating(client):
    response = client.post(
        "/feedback",
        json={
            "conversation_id": "conv-1",
            "question": "Q",
            "answer": "A",
            "rating": "sideways",  # not "up" or "down"
        },
    )
    assert response.status_code == 422


def test_upload_rate_limit_triggers_429_after_the_configured_limit(client):
    content = b"small file content"
    responses = [
        client.post("/documents/upload", files={"file": (f"file{i}.txt", content, "text/plain")})
        for i in range(11)  # default rate_limit_upload is "10/minute"
    ]

    assert all(r.status_code == 200 for r in responses[:10])
    assert responses[10].status_code == 429
