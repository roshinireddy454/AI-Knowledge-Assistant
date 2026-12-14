from app.models.domain import Feedback
from app.services.feedback_service import FeedbackStore


def make_feedback(rating: str = "up", conversation_id: str = "conv-1") -> Feedback:
    return Feedback(
        conversation_id=conversation_id,
        question="How many leave days do I get?",
        answer="You get 18 days per year.",
        rating=rating,
    )


def test_list_all_returns_empty_list_when_file_does_not_exist(tmp_path):
    store = FeedbackStore(str(tmp_path / "feedback.jsonl"))
    assert store.list_all() == []


def test_add_and_list_all_round_trip(tmp_path):
    store = FeedbackStore(str(tmp_path / "feedback.jsonl"))
    store.add(make_feedback(rating="up"))
    store.add(make_feedback(rating="down"))

    records = store.list_all()

    assert len(records) == 2
    assert records[0].rating == "up"
    assert records[1].rating == "down"


def test_add_creates_parent_directory_if_missing(tmp_path):
    nested_path = tmp_path / "nested" / "dir" / "feedback.jsonl"
    store = FeedbackStore(str(nested_path))

    store.add(make_feedback())

    assert nested_path.exists()
    assert len(store.list_all()) == 1


def test_feedback_is_persisted_across_separate_store_instances(tmp_path):
    file_path = str(tmp_path / "feedback.jsonl")
    FeedbackStore(file_path).add(make_feedback())

    # A brand-new FeedbackStore pointed at the same file sees the earlier write —
    # this is the whole point of it being file-backed rather than in-memory.
    records = FeedbackStore(file_path).list_all()
    assert len(records) == 1
    assert records[0].question == "How many leave days do I get?"
