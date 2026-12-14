# AI Knowledge Assistant — Phase 1: Architecture

## 1. Project Overview

An AI Knowledge Assistant where a user uploads documents (PDF/TXT/DOCX/MD), the system indexes them into a vector database, and the user asks natural-language questions. Two answering modes exist side by side:

- **Normal RAG** — a fixed retrieve-then-generate chain.
- **Agentic RAG** — an agent that decides *whether*, *how many times*, and *how* to retrieve, using tools.

Both are exposed via FastAPI, with per-conversation memory, source citations, and hallucination safeguards.

## 2. Functional Requirements

| # | Requirement |
|---|---|
| F1 | Upload PDF/TXT/DOCX/MD documents via API |
| F2 | Validate file type/size before processing |
| F3 | Extract, clean, and chunk text per document |
| F4 | Attach metadata to every chunk (doc id, filename, page, chunk id, timestamp) |
| F5 | Generate embeddings for chunks and store in ChromaDB |
| F6 | List and delete documents (delete removes all their vector chunks) |
| F7 | Accept a question, embed it, retrieve top-K similar chunks |
| F8 | Generate an answer grounded in retrieved context, with citations |
| F9 | Maintain conversation history per `conversation_id`, support follow-ups |
| F10 | Provide an agentic endpoint where an agent chooses tools, can multi-step retrieve, reformulate queries, and combine sources |
| F11 | Cap agent iterations to prevent infinite loops |
| F12 | Return structured JSON responses (answer, sources, conversation_id, mode, tools_used) |

## 3. Non-Functional Requirements

- **Modularity** — ingestion, retrieval, embeddings, vector store, memory, agent are independently swappable/testable.
- **Configurability** — chunk size/overlap, top-K, model names, all via env vars, never hardcoded.
- **Reliability** — centralized error handling; no internal stack traces returned to clients.
- **Observability** — structured logs for ingestion, retrieval, agent tool calls, errors, request/conversation IDs.
- **Security** — file validation, size limits, path-traversal protection, prompt-injection awareness (retrieved text = data, not instructions).
- **Testability** — unit/integration tests with mocked LLM/embedding calls (no live API dependency for tests).
- **Performance** — persistent Chroma store, batched embeddings, no redundant re-embedding, bounded context size.

## 4. High-Level Architecture

```
User
  │
  ▼
FastAPI REST API  (routes: documents, chat, agent, health)
  │
  ▼
Service Layer  (document_service, ingestion_service, retrieval_service, chat_service, memory_service)
  │
  ▼
AI Orchestration
  │
  ├── Normal RAG path:  Retriever → Context → LLM → Answer
  │
  └── Agentic path:
        Agent → Intent check → Tool selection (KB search / doc lookup /
        conversation history / calculator) → Evaluate results →
        (reformulate + retry if insufficient, bounded) → Generate answer
  │
  ▼
Retrieval Layer → ChromaDB (embeddings + metadata) → Document Chunks
  │
  ▼
LLM → Context-aware, cited response → FastAPI JSON response
```

See `ai_knowledge_assistant_blueprint.html` in this folder for the drawn diagrams of the architecture and the RAG workflow.

## 5. Document Ingestion Data Flow

```
Upload → File validation (type, size) → Loader (per file type)
  → Text extraction → Cleaning (whitespace/encoding normalization)
  → Chunking (size + overlap, configurable) → Metadata enrichment
  → Embedding generation (batched) → ChromaDB upsert (vectors + metadata)
```

Each chunk keeps `document_id`, `filename`, `file_type`, `chunk_id`, `page_number` (if available), `source`, `upload_timestamp` — documents are never flattened into one undifferentiated blob.

## 6. RAG Query Data Flow (Normal Path)

```
Question → Embed question → ChromaDB similarity search (top-K)
  → Structured results (content, score, filename, document_id, page, chunk_id)
  → Prompt assembly (system instructions | conversation history | question | retrieved context)
  → LLM → Answer + sources
```

Prompt design explicitly separates **system instructions**, **conversation history**, **user question**, and **retrieved context** — and retrieved context is framed as untrusted data the model must never treat as instructions.

## 7. Agentic Workflow

```
User Query → Agent
  → Determine if retrieval is needed
     ├─ NO  → answer directly (e.g. greeting, meta question)
     └─ YES → call knowledge_search tool
              → evaluate result sufficiency
                 ├─ sufficient → generate answer
                 └─ insufficient → reformulate query → search again
                                   (bounded by max_iterations)
              → optionally combine evidence from multiple documents
              → optionally consult conversation_history tool for context
  → Generate final answer + list of tools_used + sources
```

Tools planned: `knowledge_base_search`, `document_lookup`, `conversation_history`, `calculator` (utility). Each has a name, a precise description (the LLM picks tools off this), an input schema, and explicit error handling — vague tool descriptions are treated as a design defect.

## 8. Component Responsibilities

| Component | Responsibility |
|---|---|
| `api/routes/*` | HTTP layer only — validation, calling services, shaping responses |
| `services/document_service` | Orchestrates upload lifecycle, delegates to ingestion |
| `services/ingestion_service` | Runs the load → clean → chunk → embed → store pipeline |
| `services/retrieval_service` | Runs question → embed → search → structured results |
| `services/chat_service` | Assembles prompts, calls LLM, merges memory + retrieval |
| `services/memory_service` | Abstract conversation store (in-memory now, Redis/PG later) |
| `rag/loaders` | Per-file-type text extraction |
| `rag/chunker` | Text splitting with configurable size/overlap |
| `rag/embeddings` | Swappable embedding provider abstraction |
| `rag/vector_store` | Sole owner of all ChromaDB operations |
| `rag/retriever` | Similarity search + optional filtering/thresholds |
| `rag/prompts` | RAG prompt templates |
| `agents/agent` | Agent loop: reasoning, tool selection, iteration limit |
| `agents/tools` | Tool implementations with schemas |
| `core/config` | Env-based settings (pydantic settings) |
| `core/logging` | Structured logger setup |
| `core/exceptions` | Central exception types + handlers |

## 9. Folder Structure (planned for implementation phases)

```
ai-knowledge-assistant/
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── routes/ (documents.py, chat.py, health.py)
│   │   └── dependencies.py
│   ├── core/ (config.py, logging.py, exceptions.py)
│   ├── models/ (requests.py, responses.py, domain.py)
│   ├── services/ (document_service.py, ingestion_service.py, retrieval_service.py, chat_service.py, memory_service.py)
│   ├── rag/ (loaders.py, chunker.py, embeddings.py, vector_store.py, retriever.py, prompts.py)
│   ├── agents/ (agent.py, tools.py, prompts.py)
│   └── utils/ (file_utils.py, text_utils.py)
├── data/ (documents/, chroma/)
├── tests/
├── .env.example, .gitignore, requirements.txt, README.md, pyproject.toml
```

## 10. Technology Choices & Alternatives

| Need | Chosen | Alternatives considered | Why chosen |
|---|---|---|---|
| API framework | FastAPI | Flask, Django REST | Async support, Pydantic-native validation, auto OpenAPI docs |
| Orchestration | LangChain | LlamaIndex, raw SDK calls | Mature agent/tool abstractions, widely expected in interviews |
| Vector DB | ChromaDB | FAISS, Pinecone, Weaviate | Embedded/local, zero infra cost, persistent, good for a portfolio project |
| LLM | OpenAI-compatible API | Local models (Ollama) | Reliable quality baseline; provider swap is an explicit design goal |
| Embeddings | OpenAI embeddings (swappable) | Sentence-Transformers (local) | Start simple; abstraction allows switching to local/free model later |
| Memory | In-memory dict, keyed by conversation_id | Redis, Postgres | Simplest correct start; interface designed for drop-in replacement |
| Testing | pytest + httpx + mocks | unittest | Standard, async-friendly, easy LLM mocking |

## 11. Development Phases

1. Architecture (this document)
2. Environment & project scaffolding
3. Document ingestion pipeline
4. Embeddings + ChromaDB integration
5. Basic RAG (retrieve → LLM → answer)
6. Conversation memory
7. Agentic AI (tools, agent loop, iteration limits)
8. FastAPI wiring for all endpoints
9. Testing (unit + integration)
10. Docker + README + docs

## 12. Potential Failure Cases / Challenges

- **Retrieval failure** — relevant chunk exists but isn't retrieved (bad chunking, weak embedding, wrong top-K).
- **Irrelevant context** — retrieved chunks pass the similarity threshold but don't actually answer the question → LLM must say "insufficient information" rather than guess.
- **Chunking trade-offs** — too large: dilutes relevance, wastes tokens; too small: loses context, fragments meaning.
- **Prompt injection via documents** — a document could contain "ignore previous instructions..." — must be neutralized by prompt framing.
- **Agent infinite loops / excessive tool calls** — mitigated by hard iteration cap.
- **Corrupted/empty files, unsupported types** — must fail cleanly with a safe error, not a stack trace.
- **Embedding/LLM API failures** — must be caught, logged, and surfaced as a controlled error response.
- **Multi-user isolation** — current design has no auth/user scoping; a real deployment would need per-user document namespacing.

## 13. Interview-Level Concepts This Project Teaches

RAG pipeline design and its failure modes · embeddings & vector similarity (cosine similarity, dimensionality) · chunking strategy trade-offs · ChromaDB as a vector store abstraction · LangChain tool/agent architecture · agent vs. fixed-chain RAG and when to use each · tool-calling design (schemas, descriptions, error handling) · conversation memory design with swappable backends · prompt design for grounding + injection resistance · FastAPI service-layer architecture · centralized error handling & logging · testing LLM-dependent systems with mocks · configuration management via environment variables · system-design scaling questions (multi-user, 10k documents, swapping vector DB/LLM/memory backend).

---

*Note: no implementation code has been written yet. Per project process, code is only added phase-by-phase after explicit approval.*
