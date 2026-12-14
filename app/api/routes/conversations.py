from fastapi import APIRouter, Depends

from app.api.dependencies import get_memory
from app.core.exceptions import ConversationNotFoundError
from app.models.responses import (
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageResponse,
    ConversationSummaryResponse,
)
from app.services.memory_service import ConversationMemory

router = APIRouter(prefix="/conversations", tags=["conversations"])

# Large enough to mean "the whole conversation" without adding a second method
# to the ConversationMemory interface just for this one read.
_FULL_HISTORY = 10_000


@router.get("", response_model=ConversationListResponse)
def list_conversations(memory: ConversationMemory = Depends(get_memory)) -> ConversationListResponse:
    return ConversationListResponse(
        conversations=[
            ConversationSummaryResponse(**summary.model_dump()) for summary in memory.list_conversations()
        ]
    )


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conversation_id: str,
    memory: ConversationMemory = Depends(get_memory),
) -> ConversationDetailResponse:
    history = memory.get_history(conversation_id, max_messages=_FULL_HISTORY)
    if not history:
        raise ConversationNotFoundError(f"No conversation found with id '{conversation_id}'")
    return ConversationDetailResponse(
        conversation_id=conversation_id,
        messages=[ConversationMessageResponse(role=role, content=content) for role, content in history],
    )


@router.delete("/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    memory: ConversationMemory = Depends(get_memory),
) -> dict:
    memory.clear(conversation_id)
    return {"conversation_id": conversation_id, "status": "deleted"}
