from app.services.memory_service import InMemoryConversationMemory


def test_get_history_returns_empty_for_unknown_conversation():
    memory = InMemoryConversationMemory()
    assert memory.get_history("unknown-id", max_messages=6) == []


def test_add_turn_and_get_history_round_trip():
    memory = InMemoryConversationMemory()
    memory.add_turn("conv-1", "user", "What is the leave policy?")
    memory.add_turn("conv-1", "assistant", "You get 18 days per year.")

    history = memory.get_history("conv-1", max_messages=6)
    assert history == [
        ("user", "What is the leave policy?"),
        ("assistant", "You get 18 days per year."),
    ]


def test_get_history_returns_only_most_recent_messages():
    memory = InMemoryConversationMemory()
    for i in range(10):
        memory.add_turn("conv-1", "user", f"message {i}")

    recent = memory.get_history("conv-1", max_messages=4)
    assert len(recent) == 4
    assert recent[-1] == ("user", "message 9")
    assert recent[0] == ("user", "message 6")


def test_conversation_histories_are_isolated_by_id():
    memory = InMemoryConversationMemory()
    memory.add_turn("conv-a", "user", "hello from A")
    memory.add_turn("conv-b", "user", "hello from B")

    assert memory.get_history("conv-a", max_messages=10) == [("user", "hello from A")]
    assert memory.get_history("conv-b", max_messages=10) == [("user", "hello from B")]


def test_clear_removes_conversation_history():
    memory = InMemoryConversationMemory()
    memory.add_turn("conv-1", "user", "hi")
    memory.clear("conv-1")

    assert memory.get_history("conv-1", max_messages=10) == []


def test_list_conversations_returns_empty_list_when_nothing_stored():
    memory = InMemoryConversationMemory()
    assert memory.list_conversations() == []


def test_list_conversations_derives_title_from_first_user_message():
    memory = InMemoryConversationMemory()
    memory.add_turn("conv-1", "user", "What is the leave policy?")
    memory.add_turn("conv-1", "assistant", "You get 18 days per year.")

    summaries = memory.list_conversations()

    assert len(summaries) == 1
    assert summaries[0].conversation_id == "conv-1"
    assert summaries[0].title == "What is the leave policy?"
    assert summaries[0].message_count == 2


def test_list_conversations_truncates_a_long_first_message():
    memory = InMemoryConversationMemory()
    long_message = "This is a very long opening question that goes well past sixty characters in length"
    memory.add_turn("conv-1", "user", long_message)

    title = memory.list_conversations()[0].title
    assert len(title) <= 61  # 60 chars + the ellipsis character
    assert title.endswith("…")


def test_list_conversations_orders_most_recently_updated_first():
    memory = InMemoryConversationMemory()
    memory.add_turn("conv-old", "user", "first conversation")
    memory.add_turn("conv-new", "user", "second conversation")

    summaries = memory.list_conversations()

    assert [s.conversation_id for s in summaries] == ["conv-new", "conv-old"]


def test_clear_removes_a_conversation_from_the_list():
    memory = InMemoryConversationMemory()
    memory.add_turn("conv-1", "user", "hi")
    memory.clear("conv-1")

    assert memory.list_conversations() == []
