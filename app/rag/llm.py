from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def get_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """The only place that knows we use Google Gemini for chat completions.

    Swapping to a different LLM provider later means changing only this function —
    every caller just calls `.invoke(messages)` on whatever this returns.
    """
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        temperature=0.2,  # low temperature: we want grounded answers, not creative ones
    )


def extract_answer_text(content: object) -> str:
    """Normalize a chat model's message content into plain text.

    Most models return `AIMessage.content` as a plain string. Some — including
    newer Gemini models — return a list of content blocks instead, e.g.
    [{"type": "text", "text": "...", ...}], sometimes carrying extra non-text
    metadata (like a thought signature) alongside the same block. This pulls
    out just the human-readable text regardless of which shape comes back.
    """
    if isinstance(content, str):
        return content

    text = ""
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        text = "".join(parts)
    else:
        text = str(content)

    if not text and content:
        # We got *something* back but couldn't find recognizable text in it —
        # log the raw shape so the next unfamiliar response format is a quick
        # fix instead of another guessing round.
        logger.warning("extract_answer_text found no text in content: %r", content)

    return text
