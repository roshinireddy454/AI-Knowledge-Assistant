import logging

from app.rag.llm import extract_answer_text


def test_extract_answer_text_passes_through_plain_string():
    assert extract_answer_text("Hello there") == "Hello there"


def test_extract_answer_text_joins_text_blocks_from_a_list():
    content = [
        {"type": "text", "text": "You get 18 days "},
        {"type": "text", "text": "of paid leave."},
    ]
    assert extract_answer_text(content) == "You get 18 days of paid leave."


def test_extract_answer_text_ignores_non_text_blocks():
    content = [
        {"type": "thought_signature", "signature": "abc123"},
        {"type": "text", "text": "The answer is 42."},
    ]
    assert extract_answer_text(content) == "The answer is 42."


def test_extract_answer_text_returns_empty_string_and_logs_when_no_text_block_found(caplog):
    caplog.set_level(logging.WARNING)
    content = [{"type": "thought_signature", "signature": "abc123"}]

    result = extract_answer_text(content)

    assert result == ""
    assert "found no text" in caplog.text.lower()
