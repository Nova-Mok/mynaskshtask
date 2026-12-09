"""Orchestrates one chat turn: history -> memory extraction -> retrieval -> LLM -> persistence."""

import logging
from dataclasses import dataclass

from app.llm.base import LLMClient, LLMError
from app.memory.extractors import MemoryExtractor
from app.memory.retriever import MemoryRetriever
from app.models import ScoredMemory
from app.services.prompt_builder import build_messages, build_system_prompt
from app.storage.repositories import HistoryRepository, MemoryRepository

logger = logging.getLogger(__name__)

FALLBACK_REPLY = (
    "I'm having trouble connecting to my guidance engine right now. "
    "I've noted what you shared, so please ask again in a moment."
)


@dataclass(frozen=True)
class ChatResult:
    response: str
    context_used: list[ScoredMemory]
    memories_saved: list[str]
    history_messages_used: int
    llm_fallback: bool


class ChatService:
    def __init__(
        self,
        llm: LLMClient,
        history: HistoryRepository,
        memories: MemoryRepository,
        extractor: MemoryExtractor,
        retriever: MemoryRetriever,
        history_max_messages: int,
    ) -> None:
        self._llm = llm
        self._history = history
        self._memories = memories
        self._extractor = extractor
        self._retriever = retriever
        self._history_max = history_max_messages

    def chat(self, user_id: str, session_id: str, message: str) -> ChatResult:
        # 1. Short-term context: the last few turns of *this* session.
        history = self._history.recent(user_id, session_id, self._history_max)

        # 2. Long-term memory: save useful facts first, so a fact shared in this very
        #    message ("...and I prefer Hindi") already shapes this reply.
        candidates = self._extractor.extract(message)
        for candidate in candidates:
            self._memories.upsert(user_id, candidate)

        # 3. Retrieve only the memories relevant to this message.
        previous_user_message = next((m.content for m in reversed(history) if m.role == "user"), None)
        relevant = self._retriever.select(
            message, self._memories.list_for_user(user_id), previous_user_message
        )

        # 4. Generate, degrading gracefully if the LLM is unavailable.
        messages = build_messages(history, message)
        llm_fallback = False
        try:
            reply = self._llm.generate(build_system_prompt(relevant), messages)
        except LLMError as exc:
            logger.error("LLM call failed for user=%s session=%s: %s", user_id, session_id, exc)
            reply, llm_fallback = FALLBACK_REPLY, True

        # 5. Persist the turn. A fallback reply is not stored, so it never pollutes the
        #    context of later turns.
        self._history.append(user_id, session_id, "user", message)
        if not llm_fallback:
            self._history.append(user_id, session_id, "assistant", reply)

        return ChatResult(
            response=reply,
            context_used=relevant,
            memories_saved=[c.key for c in candidates],
            history_messages_used=len(messages) - 1,  # prior turns actually sent
            llm_fallback=llm_fallback,
        )
