"""End-to-end tests through the HTTP API, with a mock LLM recording what it was sent."""

import pytest

from app.llm.mock import MockLLM

SCENARIO_MESSAGE = "I'm planning to switch jobs next year, and I prefer advice in Hindi."


def test_user_can_send_message_and_receive_response(send, mock_llm):
    body = send("Hello, what can you help me with?")

    assert body["user_id"] == "user-123"
    assert body["session_id"] == "s1"
    assert body["response"].startswith("[mock reply #1]")
    assert body["llm_fallback"] is False
    assert len(mock_llm.calls) == 1
    assert mock_llm.last_call.messages[-1].content == "Hello, what can you help me with?"


def test_useful_memory_is_saved_and_retrieved_in_a_later_session(send, mock_llm):
    first = send(SCENARIO_MESSAGE, session_id="session-A")
    assert set(first["memories_saved"]) == {"career_goal", "language_preference"}

    later = send("What do you remember about my career plans?", session_id="session-B")

    assert "career_goal" in later["context_used"]
    assert later["history_messages_used"] == 0  # new session: no short-term history
    system = mock_llm.last_call.system
    assert "switch jobs next year" in system
    assert len(mock_llm.last_call.messages) == 1  # memory came from long-term store, not history


def test_example_scenario_career_question_uses_goal_and_language(send, mock_llm):
    send(SCENARIO_MESSAGE)
    body = send("What should I focus on for my career?")

    assert set(body["context_used"]) == {"career_goal", "language_preference"}
    assert "Prefers responses in Hindi" in mock_llm.last_call.system
    assert body["memories_saved"] == []  # a question is not stored as a memory


def test_recent_history_supports_follow_up_question(send, mock_llm):
    send(SCENARIO_MESSAGE)
    first = send("What should I focus on for my career?")
    body = send("Why do you say that?")

    messages = mock_llm.last_call.messages
    contents = [m.content for m in messages]
    assert "What should I focus on for my career?" in contents
    assert first["response"] in contents  # previous assistant answer is in context
    assert messages[-1].content == "Why do you say that?"
    assert body["history_messages_used"] == 4
    # The follow-up has no topic of its own; it borrows "career" from the previous question.
    assert "career_goal" in body["context_used"]


def test_irrelevant_memories_are_excluded_from_llm_context(send, mock_llm):
    send("I love painting.")
    send("I'm planning to switch jobs next year.")
    send("I'm hoping to get married in two years.")

    body = send("What should I focus on for my career?", session_id="new-session")

    assert body["context_used"] == ["career_goal"]
    system = mock_llm.last_call.system
    assert "switch jobs" in system
    assert "painting" not in system
    assert "married" not in system


def test_history_window_is_bounded(make_client, mock_llm):
    client = make_client(mock_llm, history_max_messages=4)
    for i in range(5):
        client.post("/chat", json={"user_id": "u", "session_id": "s", "message": f"message {i}"})

    # 4 most recent history messages + the current one.
    sent = [m.content for m in mock_llm.last_call.messages]
    assert len(sent) == 5
    assert "message 0" not in sent and sent[-1] == "message 4"


def test_history_is_isolated_per_session_and_user(send, mock_llm):
    send("My secret question about my career", session_id="s1", user_id="alice")
    send("Hello", session_id="s1", user_id="bob")

    assert [m.content for m in mock_llm.last_call.messages] == ["Hello"]


def test_memories_are_isolated_per_user(send):
    send(SCENARIO_MESSAGE, user_id="alice")
    body = send("What should I focus on for my career?", user_id="bob")

    assert body["context_used"] == []


def test_correction_updates_existing_memory(client, send):
    send("Please reply in Hindi.")
    send("Actually, I prefer English from now on.")

    memories = client.get("/users/user-123/memories").json()
    language = [m for m in memories if m["key"] == "language_preference"]
    assert len(language) == 1
    assert language[0]["value"] == "Prefers responses in English"


def test_small_talk_and_questions_are_not_stored(client, send):
    for message in ["Hi! How are you?", "What does my horoscope say today?", "Thanks, that helps."]:
        assert send(message)["memories_saved"] == []

    assert client.get("/users/user-123/memories").json() == []


def test_llm_failure_returns_graceful_fallback(make_client):
    client = make_client(MockLLM(fail=True))
    res = client.post("/chat", json={"user_id": "u", "session_id": "s", "message": SCENARIO_MESSAGE})

    assert res.status_code == 200
    body = res.json()
    assert body["llm_fallback"] is True
    assert "career_goal" in body["memories_saved"]  # memory is still captured
    history = client.get("/sessions/s/history", params={"user_id": "u"}).json()
    assert [m["role"] for m in history] == ["user"]  # fallback reply not stored


@pytest.mark.parametrize("message", ["", "   "])
def test_blank_message_is_rejected(client, mock_llm, message):
    res = client.post("/chat", json={"user_id": "u", "session_id": "s", "message": message})
    assert res.status_code == 422
    assert mock_llm.calls == []
