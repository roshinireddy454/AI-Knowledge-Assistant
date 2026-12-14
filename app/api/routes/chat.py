from fastapi import APIRouter, Depends, Request

from app.agents.agent import run_agent
from app.api.dependencies import (
    get_embedder_singleton,
    get_llm_singleton,
    get_memory,
    get_vector_store_singleton,
)
from app.core.config import Settings, get_settings
from app.core.rate_limit import limiter
from app.models.requests import ChatRequest
from app.models.responses import ChatResponse
from app.services.chat_service import answer_question

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit_chat)
def chat(
    request: Request,  # required by @limiter.limit to identify the caller by IP
    chat_request: ChatRequest,
    settings: Settings = Depends(get_settings),
    embedder=Depends(get_embedder_singleton),
    vector_store=Depends(get_vector_store_singleton),
    llm=Depends(get_llm_singleton),
    memory=Depends(get_memory),
) -> ChatResponse:
    """The Normal RAG path — a fixed retrieve-then-generate chain."""
    result = answer_question(
        chat_request.message,
        settings,
        conversation_id=chat_request.conversation_id,
        embedder=embedder,
        vector_store=vector_store,
        llm=llm,
        memory=memory,
    )
    return ChatResponse(**result.model_dump())


@router.post("/agent/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit_chat)
def agent_chat(
    request: Request,  # required by @limiter.limit to identify the caller by IP
    chat_request: ChatRequest,
    settings: Settings = Depends(get_settings),
    embedder=Depends(get_embedder_singleton),
    vector_store=Depends(get_vector_store_singleton),
    llm=Depends(get_llm_singleton),
    memory=Depends(get_memory),
) -> ChatResponse:
    """The Agentic RAG path — the LLM chooses tools, can loop, up to the iteration cap."""
    result = run_agent(
        chat_request.message,
        settings,
        conversation_id=chat_request.conversation_id,
        embedder=embedder,
        vector_store=vector_store,
        llm=llm,
        memory=memory,
    )
    return ChatResponse(**result.model_dump())
