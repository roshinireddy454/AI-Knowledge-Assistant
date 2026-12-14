from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def _new_id() -> str:
    return uuid4().hex


class ChunkMetadata(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_id: str
    page_number: int | None = None
    source: str
    upload_timestamp: datetime


class DocumentChunk(BaseModel):
    content: str
    metadata: ChunkMetadata


class IngestedDocument(BaseModel):
    document_id: str = Field(default_factory=_new_id)
    filename: str
    file_type: str
    upload_timestamp: datetime = Field(default_factory=datetime.utcnow)
    chunks: list[DocumentChunk] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """A single similarity-search result, ready to be shown as a source."""

    chunk_id: str
    content: str
    score: float
    document_id: str
    filename: str
    page_number: int | None = None


class SourceRef(BaseModel):
    """The citation shown to the user for one piece of retrieved context."""

    document_id: str
    filename: str
    page: int | None = None
    chunk_id: str


class RagAnswer(BaseModel):
    answer: str
    sources: list[SourceRef]
    conversation_id: str
    mode: str = "rag"
    tools_used: list[str] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    """One row in the conversation sidebar — title is derived from the first
    user message, the same way ChatGPT/Claude name unlabeled conversations."""

    conversation_id: str
    title: str
    message_count: int
    updated_at: datetime


class ConversationMessage(BaseModel):
    role: str
    content: str


class Feedback(BaseModel):
    """A user's thumbs up/down on one answer — persisted (unlike chat memory)
    because it's only useful if it survives long enough to be reviewed later."""

    feedback_id: str = Field(default_factory=_new_id)
    conversation_id: str
    question: str
    answer: str
    rating: Literal["up", "down"]
    comment: str | None = None
    mode: str = "rag"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
