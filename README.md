<div align="center">

# 🧠 AI Knowledge Assistant

**Chat with your own documents: RAG and Agentic AI side by side, with cited answers.**

Upload PDFs, Word files, text or Markdown, then ask questions in plain language.
Every answer shows exactly which document and page it came from.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-FF6F61)
![Gemini](https://img.shields.io/badge/LLM-Google_Gemini-8E75B2?logo=googlegemini&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
[![Tests](https://github.com/roshinireddy454/AI-Knowledge-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/roshinireddy454/AI-Knowledge-Assistant/actions/workflows/tests.yml)
![Coverage](https://img.shields.io/badge/coverage-98%25-brightgreen)

</div>

---

## 📑 Table of contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [RAG Pipeline](#rag-pipeline)
- [Agentic Workflow](#agentic-workflow)
- [Document Ingestion](#document-ingestion)
- [API Endpoints](#api-endpoints)
- [Installation](#installation)
- [Environment Variables](#environment-variables)
- [Running the Application](#running-the-application)
- [Example API Requests](#example-api-requests)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)

---

A production-style backend that answers questions over your own documents, built to demonstrate practical, end-to-end understanding of **RAG**, **Agentic AI**, **LangChain**, **vector databases**, and **API design** — not just wired-together library calls.

## Overview

Upload documents (PDF, TXT, DOCX, MD), then ask natural-language questions about them. Two answering modes are implemented **side by side**, on purpose:

- **Normal RAG** — a fixed retrieve → generate chain. Predictable, cheap, fast.
- **Agentic RAG** — an LLM equipped with tools that decides for itself whether to search, which tool to use, whether to search again with a reformulated query, and when to stop — bounded by a hard iteration cap so it can never loop forever.

Both modes share the same document store, retrieval pipeline, and conversation memory. The difference is only in the orchestration layer above them — which is exactly the point: this project is built to make that distinction *visible and explainable*, not just functional.

## Features

- Multi-format document ingestion (PDF / TXT / DOCX / MD) with validation, cleaning, chunking, and per-chunk metadata
- Semantic search over your documents via Gemini embeddings + ChromaDB
- Source-cited answers — every citation is built from real retrieval metadata, never parsed out of the model's own text
- Per-conversation memory with automatic follow-up-question support
- A real tool-calling agent (not a disguised single LLM call): knowledge search, document lookup, conversation-history recall, and a sandboxed calculator
- Prompt-injection–aware prompt design: retrieved document text is explicitly framed as untrusted data, never as instructions
- Centralized error handling — no internal exception or stack trace is ever returned to a client
- A built-in web UI (upload, chat, mode toggle, sources, tool badges, conversation sidebar, thumbs up/down) — no separate frontend project needed
- **Conversation history API**: list, reopen and delete past conversations, each titled automatically from its first question
- **Answer feedback**: thumbs up/down (with an optional comment) on any answer, saved to a persistent JSONL file for later review
- **Per-IP rate limiting** on chat and upload endpoints (via `slowapi`), configurable from `.env`
- 71 automated tests, 98% coverage, and **zero tests require a live API key or network call**
- **Continuous integration**: GitHub Actions runs the full test suite with coverage on every push and pull request to `main`

## Architecture

```
User
  │
  ▼
FastAPI REST API  (routes: documents, chat, agent, conversations, feedback, health)
  │
  ▼
Service Layer  (ingestion, retrieval, chat, memory, feedback)
  │
  ▼
AI Orchestration
  │
  ├── Normal RAG:   Retriever → Assemble Context → LLM Call
  │
  └── Agentic RAG:  Intent Check → Tool Selection → Evaluate →
                     (reformulate + retry, bounded) → Generate Answer
  │
  ▼
Retrieval Layer → ChromaDB (vectors + metadata) → Document Chunks
  │
  ▼
LLM Provider → Context-aware, cited response → FastAPI JSON response
```

Document ingestion is a **separate** pipeline from querying:

```
Upload → Validate → Load (per file type) → Clean → Chunk
  → Metadata enrichment → Embed → Store in ChromaDB
```

A full drawn version of both diagrams (system architecture + the RAG workflow, including the prompt-injection defense detail) is in [`ai_knowledge_assistant_blueprint.html`](./ai_knowledge_assistant_blueprint.html) — open it in any browser.

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| API framework | FastAPI + Uvicorn | Async, Pydantic-native validation, auto OpenAPI docs |
| Orchestration | LangChain | Mature tool/agent abstractions (`bind_tools`, `StructuredTool`) |
| Vector store | ChromaDB | Embedded, persistent, zero external infra |
| LLM + embeddings | Google Gemini (`gemini-3.6-flash`, `gemini-embedding-001`) | Generous free tier, one provider for both |
| Config | Pydantic Settings + `.env` | No hardcoded secrets, one source of truth |
| Rate limiting | slowapi | Per-IP limits on the expensive endpoints |
| CI | GitHub Actions | Tests and coverage on every push and pull request |
| Deployment | Docker + Docker Compose | One-command run with persistent data |
| Testing | pytest, pytest-cov, httpx, reportlab (test fixtures only) | Fast, fully offline test suite |

Every provider-specific piece (the LLM, the embedding model, the conversation-memory backend) sits behind a one-function or one-class abstraction, specifically so any of them can be swapped without touching the rest of the app — see `app/rag/llm.py`, `app/rag/embeddings.py`, and `app/services/memory_service.py`.

## Project Structure

```
app/
├── main.py                 FastAPI app, routers, centralized exception handlers
├── api/
│   ├── dependencies.py     Singleton providers (vector store, embedder, LLM)
│   └── routes/             health.py, documents.py, chat.py, conversations.py, feedback.py
├── core/                   config.py, exceptions.py, logging.py, rate_limit.py
├── models/                 requests.py, responses.py, domain.py
├── services/               ingestion_service, retrieval_service, chat_service, memory_service, feedback_service
├── rag/                    loaders, chunker, embeddings, vector_store, prompts, llm
├── agents/                 agent.py (the loop), tools.py, prompts.py
└── utils/                  file_utils.py, text_utils.py

static/index.html           The built-in frontend (vanilla HTML/CSS/JS, no build step)
data/                       documents/ (originals) and chroma/ (vector store), gitignored
tests/                      71 tests, one file per module
.github/workflows/tests.yml CI: runs the test suite on every push and pull request
```

## RAG Pipeline

```
Question → Embed question → ChromaDB similarity search (top-K)
  → Structured results (content, score, filename, document_id, page, chunk_id)
  → Prompt assembly: SYSTEM INSTRUCTIONS | CONVERSATION HISTORY | USER QUESTION | RETRIEVED CONTEXT
  → LLM → Answer + sources
```

The prompt's four sections are always kept separate and labeled — conversation history is capped at the last `MAX_HISTORY_MESSAGES` turns (never the full history), and the retrieved-context section is explicitly marked as **untrusted data to read, not instructions to follow** — the concrete defense against a document containing text like *"ignore previous instructions."*

Similarity scores are cosine similarity (`1 - distance`, since ChromaDB's collection is configured for cosine space), not a raw distance number — so a `0.95` reads as "very similar," matching how the concept is normally explained.

## Agentic Workflow

```
User Query → Agent
  → Decide: does this need retrieval?
     ├─ NO  → answer directly (no tool call)
     └─ YES → call a tool → evaluate the result
                 ├─ sufficient   → generate answer
                 └─ insufficient → reformulate query → search again (≤ max_agent_iterations)
  → Return answer + sources + tools_used
```

No separate "intent classifier" step exists — the same tool-calling LLM call that might request a tool can just as easily return plain text, so classifying intent separately would be redundant cost and latency.

**Tools:**

| Tool | Purpose |
|---|---|
| `knowledge_base_search` | Semantic search over uploaded documents |
| `document_lookup` | Check whether a specific document exists, by id or filename |
| `conversation_history` | Recall recent turns in the current conversation |
| `calculator` | Arithmetic via a hand-written `ast`-based evaluator — **never `eval()`** |

The iteration cap (`MAX_AGENT_ITERATIONS`, default 4) is enforced with a real `for...else`: if the model keeps requesting tools for every allowed iteration, the loop forces one final tool-free call so the user still gets an answer instead of an infinite loop or a dangling request.

## Document Ingestion

```
Upload → File validation (type + size) → Format-specific loader
  → Text cleaning → Chunking (RecursiveCharacterTextSplitter, configurable size/overlap)
  → Metadata enrichment → Embedding → ChromaDB
```

Every chunk carries `document_id`, `filename`, `file_type`, `chunk_id`, `page_number` (PDF only — the one format with a real page concept), `source` (the stored file path), and `upload_timestamp`. Documents are never flattened into one undifferentiated blob — deleting a document removes exactly its chunks and no others.

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/documents/upload` | Upload + ingest + index a document |
| `GET` | `/documents` | List indexed documents with chunk counts |
| `DELETE` | `/documents/{document_id}` | Remove a document and all its chunks |
| `POST` | `/chat` | Normal RAG |
| `POST` | `/agent/chat` | Agentic RAG |
| `GET` | `/conversations` | List conversations (newest first) with auto-generated titles |
| `GET` | `/conversations/{conversation_id}` | Get a conversation's messages |
| `DELETE` | `/conversations/{conversation_id}` | Delete a conversation |
| `POST` | `/feedback` | Rate an answer `up` or `down`, with an optional comment |
| `GET` | `/feedback` | List all saved feedback |

`/chat`, `/agent/chat` and `/documents/upload` are rate-limited per client IP (defaults: 20 chats and 10 uploads per minute).

Interactive API docs are auto-generated at `/docs` (Swagger UI) whenever the server is running.

## Installation

```bash
git clone https://github.com/roshinireddy454/AI-Knowledge-Assistant.git
cd AI-Knowledge-Assistant
python -m venv .venv

source .venv/bin/activate         # macOS / Linux
.venv\Scripts\Activate.ps1        # Windows PowerShell

pip install -r requirements.txt
cp .env.example .env              # then add your GOOGLE_API_KEY
```

## Environment Variables

Copy `.env.example` to `.env` and fill in your key:

```env
GOOGLE_API_KEY=              # free at https://aistudio.google.com/apikey
LLM_MODEL=gemini-3.6-flash
EMBEDDING_MODEL=models/gemini-embedding-001

CHROMA_PERSIST_DIRECTORY=./data/chroma

CHUNK_SIZE=1000
CHUNK_OVERLAP=150
TOP_K=4

MAX_HISTORY_MESSAGES=6
MAX_AGENT_ITERATIONS=4

MAX_UPLOAD_SIZE_MB=20
ALLOWED_FILE_TYPES=pdf,txt,docx,md
DOCUMENTS_DIRECTORY=./data/documents

FEEDBACK_FILE=./data/feedback.jsonl

RATE_LIMIT_CHAT=20/minute
RATE_LIMIT_UPLOAD=10/minute
```

`.env` is never committed. Available model names can change — if a model returns a `404 NOT_FOUND`, list what your key actually has access to:

```bash
python -c "from google import genai; from app.core.config import get_settings; c = genai.Client(api_key=get_settings().google_api_key); [print(m) for m in c.models.list()]"
```

## Running the Application

**Locally:**

```bash
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/** for the built-in web UI, or **http://127.0.0.1:8000/docs** for the API explorer.

**With Docker** (requires Docker Desktop installed):

```bash
docker compose up --build
```

Same address, same `.env` file (mounted via `env_file`, not baked into the image), with `./data` persisted on the host so uploads survive a rebuild.

## Example API Requests

Upload a document:

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F "file=@leave_policy.pdf"
```

Ask a question (Normal RAG):

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How many days of leave do I get?"}'
```

Ask the same question agentically, continuing a conversation:

```bash
curl -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"conversation_id": "abc123", "message": "And how many did I ask about last time?"}'
```

Response shape:

```json
{
  "answer": "...",
  "sources": [
    { "document_id": "...", "filename": "leave_policy.pdf", "page": 3, "chunk_id": "..." }
  ],
  "conversation_id": "abc123",
  "mode": "agent",
  "tools_used": ["knowledge_base_search"]
}
```

Rate an answer:

```bash
curl -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"conversation_id": "abc123", "question": "How many days of leave do I get?", "answer": "...", "rating": "up", "mode": "rag"}'
```

## Example Questions

- "What does this document say about the refund policy?"
- "How many days can I take?" (as a follow-up — tests conversation memory)
- "What is 12 times 4?" (agent mode — tests the calculator tool)
- "Do you have a file called `resume.pdf`?" (agent mode — tests `document_lookup`)
- Anything unrelated to any uploaded document — the correct behavior is an honest "I don't have that information," not a guess.

## Testing

```bash
pytest -v
pytest --cov=app --cov-report=term-missing
```

71 tests, 98% coverage, **no test calls a real LLM or embeddings API** — every external dependency (Gemini, ChromaDB where relevant, the memory store) is injected as a fake or a real-but-local instance. This was a deliberate constraint throughout, not an afterthought: chat/agent logic is tested with scripted fake LLMs, PDF/DOCX ingestion is tested against files generated on the fly (`reportlab`, `python-docx`), and the one test that intentionally raises a real, unexpected exception exists specifically to prove the API never leaks internal error details to a client.

## Limitations

- **No authentication or per-user isolation** — every document is visible to every caller. Fine for a single-user local tool, not for a shared deployment.
- **In-memory conversation history** — lost on process restart, and not shared across multiple worker processes. The abstraction (`ConversationMemory`) is designed for a drop-in Redis/Postgres replacement, but that replacement doesn't exist yet.
- **No similarity-score threshold** — even a weak match is passed to the LLM as context; the model is relied on to say "not found" rather than the retrieval layer filtering it out first.
- **RAG does not eliminate hallucination** — it reduces it. Retrieval failure, poor chunking, an ambiguous question, or a generation error can all still produce a wrong-but-confident answer.
- **No PDF loader test beyond `pypdf`'s default extraction** — scanned/image-only PDFs (no embedded text layer) will ingest as empty and fail with `EmptyDocumentError`; OCR is out of scope.

## Future Improvements

- Redis- or Postgres-backed conversation memory (the interface already supports this swap)
- A similarity-score cutoff and/or contextual compression before context reaches the LLM
- Multi-query retrieval (generate several rephrasings of a question, merge results)
- Per-user document namespacing and API authentication
- A leaner production Docker image (split test-only dependencies like `reportlab`/`pytest-cov` out of the runtime image)
- Streaming responses (token-by-token) instead of waiting for the full answer

## Technical Concepts Demonstrated

RAG pipeline design and failure modes · embeddings and cosine similarity · chunking strategy trade-offs · ChromaDB as a vector-store abstraction · LangChain tool/agent architecture (`bind_tools`, `StructuredTool`) · agentic vs. fixed-chain RAG and when to use each · tool-calling design (schemas, descriptions, sandboxed execution, graceful failure) · iteration-bounded agent loops · conversation memory with a swappable backend · prompt design for grounding and prompt-injection resistance · FastAPI service-layer architecture · centralized error handling with no internal leakage · dependency-injection for fully offline, network-free testing · configuration management via environment variables · Docker packaging.

---

<div align="center">

Made with ❤️ by [@roshinireddy454](https://github.com/roshinireddy454)

</div>
