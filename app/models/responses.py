from datetime import datetime

from pydantic import BaseModel, Field

from app.models.domain import SourceRef


class HealthResponse(BaseModel):
    status: str = "healthy"


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    chunk_count: int


class DocumentSummary(BaseModel):
    document_id: str
    filename: str | None = None
    file_type: str | None = None
    chunk_count: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted_chunks: int


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    sources: list[SourceRef]
    mode: str
    tools_used: list[str] = Field(default_factory=list)


class ConversationSummaryResponse(BaseModel):
    conversation_id: str
    title: str
    message_count: int
    updated_at: datetime


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummaryResponse]


class ConversationMessageResponse(BaseModel):
    role: str
    content: str


class ConversationDetailResponse(BaseModel):
    conversation_id: str
    messages: list[ConversationMessageResponse]


class FeedbackResponse(BaseModel):
    feedback_id: str
    status: str = "recorded"


class FeedbackRecord(BaseModel):
    feedback_id: str
    conversation_id: str
    question: str
    answer: str
    rating: str
    comment: str | None = None
    mode: str
    created_at: datetime


class FeedbackListResponse(BaseModel):
    feedback: list[FeedbackRecord]
