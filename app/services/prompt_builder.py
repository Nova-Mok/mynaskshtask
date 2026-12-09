"""Assemble the system prompt and message list sent to the LLM."""

from app.models import ChatMessage, ScoredMemory

_BASE_SYSTEM = """You are MyNaksh, a warm and practical astrology guide. You give thoughtful, \
personalised guidance on career, relationships, health, finance and life decisions. \
Keep answers concise (under 200 words) and actionable. Astrological calculations are not \
available, so do not invent planetary positions; frame insights as general astrological guidance.

Use the conversation so far to understand follow-up questions such as "Why do you say that?"."""

_MEMORY_INSTRUCTIONS = """What you know about this user from earlier conversations \
(only the facts relevant to the current message are listed):
{memories}

How to use these facts:
- Weave them in naturally where they help; do not recite them unprompted.
- If a language preference is listed, write your whole reply in that language.
- If the user asks what you remember, answer only from the facts above."""

_NO_MEMORY_INSTRUCTIONS = """You have no saved facts relevant to this message. If the user asks \
what you remember about them, say that you don't have anything saved on that topic yet. \
Never invent past conversations."""


def build_system_prompt(memories: list[ScoredMemory]) -> str:
    if not memories:
        return f"{_BASE_SYSTEM}\n\n{_NO_MEMORY_INSTRUCTIONS}"
    lines = "\n".join(f"- {s.memory.key}: {s.memory.value}" for s in memories)
    return f"{_BASE_SYSTEM}\n\n{_MEMORY_INSTRUCTIONS.format(memories=lines)}"


def build_messages(history: list[ChatMessage], user_message: str) -> list[ChatMessage]:
    # A window cut from the middle of a session can start with an assistant reply; drop it so
    # the conversation sent to the LLM always opens with a user turn.
    trimmed = list(history)
    while trimmed and trimmed[0].role != "user":
        trimmed.pop(0)
    return [*trimmed, ChatMessage(role="user", content=user_message)]
