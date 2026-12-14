from abc import ABC, abstractmethod
from datetime import datetime, timezone

from app.models.domain import ConversationSummary

_TITLE_MAX_LENGTH = 60


class ConversationMemory(ABC):
    """Storage for per-conversation chat history, keyed by conversation_id.

    This interface is the swap point: today it's backed by a process-local
    dict (`InMemoryConversationMemory`). A `RedisConversationMemory` or
    `PostgresConversationMemory` implementing the same methods could replace
    it later with no change to chat_service or agent.py.
    """

    @abstractmethod
    def get_history(self, conversation_id: str, max_messages: int) -> list[tuple[str, str]]:
        """Return up to the most recent `max_messages` (role, content) turns, oldest first."""

    @abstractmethod
    def add_turn(self, conversation_id: str, role: str, content: str) -> None:
        """Append one message to a conversation's history."""

    @abstractmethod
    def clear(self, conversation_id: str) -> None:
        """Forget a conversation's history entirely."""

    @abstractmethod
    def list_conversations(self) -> list[ConversationSummary]:
        """Return one summary per known conversation, most recently updated first."""


class InMemoryConversationMemory(ConversationMemory):
    """Session-based memory: lives only in this process's RAM.

    Lost on restart, and NOT shared across multiple worker processes — fine for
    local development and this project's scope, not for a multi-worker production
    deployment (that's what the Redis/Postgres swap is for).
    """

    def __init__(self) -> None:
        self._conversations: dict[str, list[tuple[str, str]]] = {}
        self._updated_at: dict[str, datetime] = {}

    def get_history(self, conversation_id: str, max_messages: int) -> list[tuple[str, str]]:
        if max_messages <= 0:
            return []
        turns = self._conversations.get(conversation_id, [])
        return turns[-max_messages:]

    def add_turn(self, conversation_id: str, role: str, content: str) -> None:
        self._conversations.setdefault(conversation_id, []).append((role, content))
        self._updated_at[conversation_id] = datetime.now(timezone.utc)

    def clear(self, conversation_id: str) -> None:
        self._conversations.pop(conversation_id, None)
        self._updated_at.pop(conversation_id, None)

    def list_conversations(self) -> list[ConversationSummary]:
        summaries = [
            ConversationSummary(
                conversation_id=conversation_id,
                title=self._derive_title(turns),
                message_count=len(turns),
                updated_at=self._updated_at.get(conversation_id, datetime.now(timezone.utc)),
            )
            for conversation_id, turns in self._conversations.items()
        ]
        summaries.sort(key=lambda summary: summary.updated_at, reverse=True)
        return summaries

    @staticmethod
    def _derive_title(turns: list[tuple[str, str]]) -> str:
        first_user_message = next((content for role, content in turns if role == "user"), "New conversation")
        if len(first_user_message) > _TITLE_MAX_LENGTH:
            return first_user_message[:_TITLE_MAX_LENGTH].rstrip() + "…"
        return first_user_message


# Module-level singleton: every call to get_memory_service() within this process
# returns the SAME instance, so history actually accumulates across requests.
# A fresh InMemoryConversationMemory() per call would forget everything instantly.
_default_memory = InMemoryConversationMemory()


def get_memory_service() -> ConversationMemory:
    return _default_memory
