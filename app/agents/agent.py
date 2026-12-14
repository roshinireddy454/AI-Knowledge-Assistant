from typing import Protocol
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.prompts import AGENT_SYSTEM_INSTRUCTIONS
from app.agents.tools import AgentRunContext, build_agent_tools
from app.core.config import Settings
from app.core.exceptions import EmptyQuestionError
from app.core.logging import get_logger
from app.models.domain import RagAnswer, SourceRef
from app.rag.embeddings import get_embedding_function
from app.rag.llm import extract_answer_text, get_chat_model
from app.rag.prompts import format_history
from app.rag.vector_store import VectorStore, get_vector_store
from app.services.memory_service import ConversationMemory, get_memory_service
from app.services.retrieval_service import QueryEmbedder

logger = get_logger(__name__)


class ToolCallingChatModel(Protocol):
    def bind_tools(self, tools: list) -> "ToolCallingChatModel": ...
    def invoke(self, messages: list[BaseMessage]) -> object: ...


def run_agent(
    question: str,
    settings: Settings,
    conversation_id: str | None = None,
    embedder: QueryEmbedder | None = None,
    vector_store: VectorStore | None = None,
    llm: ToolCallingChatModel | None = None,
    memory: ConversationMemory | None = None,
) -> RagAnswer:
    """The Agentic RAG path.

    Gives the LLM a set of tools and lets it decide, turn by turn, whether to
    call one, call another, or answer. Bounded by `settings.max_agent_iterations`
    so a confused model can never loop forever.
    """
    if not question or not question.strip():
        raise EmptyQuestionError("question must not be empty")

    conversation_id = conversation_id or uuid4().hex

    embedder = embedder or get_embedding_function(settings)
    vector_store = vector_store or get_vector_store(settings)
    llm = llm or get_chat_model(settings)
    memory = memory or get_memory_service()

    run_context = AgentRunContext()
    tools = build_agent_tools(settings, embedder, vector_store, memory, conversation_id, run_context)
    tools_by_name = {tool.name: tool for tool in tools}
    llm_with_tools = llm.bind_tools(tools)

    history = memory.get_history(conversation_id, max_messages=settings.max_history_messages)
    messages: list[BaseMessage] = [SystemMessage(content=AGENT_SYSTEM_INSTRUCTIONS)]
    if history:
        messages.append(HumanMessage(content=f"CONVERSATION HISTORY:\n{format_history(history)}"))
    messages.append(HumanMessage(content=question))

    answer_text = ""
    for iteration in range(settings.max_agent_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            answer_text = extract_answer_text(response.content)
            break

        for call in tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                result_text = f"Unknown tool: {call['name']}"
            else:
                try:
                    result_text = tool.invoke(call["args"])
                except Exception as exc:  # a broken tool call must not crash the whole request
                    result_text = f"Tool '{call['name']}' failed: {exc}"
                run_context.tools_used.append(call["name"])
            messages.append(ToolMessage(content=str(result_text), tool_call_id=call["id"]))
    else:
        # Hit the iteration cap while the model kept requesting tools — force a
        # plain (tool-free) call so the user still gets an answer instead of an error.
        logger.info("agent hit max_agent_iterations=%d, forcing final answer", settings.max_agent_iterations)
        messages.append(
            HumanMessage(
                content="Based on everything above, answer the user's original question now, "
                "or say clearly that you don't have enough information."
            )
        )
        final_response = llm.invoke(messages)
        answer_text = extract_answer_text(final_response.content)

    memory.add_turn(conversation_id, "user", question)
    memory.add_turn(conversation_id, "assistant", answer_text)

    seen_chunk_ids: set[str] = set()
    sources: list[SourceRef] = []
    for chunk in run_context.retrieved_chunks:
        if chunk.chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(chunk.chunk_id)
        sources.append(
            SourceRef(
                document_id=chunk.document_id,
                filename=chunk.filename,
                page=chunk.page_number,
                chunk_id=chunk.chunk_id,
            )
        )

    logger.info(
        "agent run finished | conversation_id=%s tools_used=%s sources=%d",
        conversation_id,
        run_context.tools_used,
        len(sources),
    )

    return RagAnswer(
        answer=answer_text,
        sources=sources,
        conversation_id=conversation_id,
        mode="agent",
        tools_used=run_context.tools_used,
    )
