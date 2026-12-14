from fastapi import APIRouter, Depends

from app.api.dependencies import get_feedback_store
from app.models.domain import Feedback
from app.models.requests import FeedbackRequest
from app.models.responses import FeedbackListResponse, FeedbackRecord, FeedbackResponse
from app.services.feedback_service import FeedbackStore

router = APIRouter(prefix="/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackResponse)
def submit_feedback(
    request: FeedbackRequest,
    store: FeedbackStore = Depends(get_feedback_store),
) -> FeedbackResponse:
    feedback = Feedback(**request.model_dump())
    store.add(feedback)
    return FeedbackResponse(feedback_id=feedback.feedback_id)


@router.get("", response_model=FeedbackListResponse)
def list_feedback(store: FeedbackStore = Depends(get_feedback_store)) -> FeedbackListResponse:
    records = store.list_all()
    return FeedbackListResponse(
        feedback=[FeedbackRecord(**record.model_dump()) for record in records]
    )
