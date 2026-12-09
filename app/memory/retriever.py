"""Select the memories relevant to the current question (keyword/topic scoring).

Scoring per memory:
  * profile keys (language preference, name) are always included: they shape *how* to answer
  * +3   if a topic of the question matches a topic of the memory
  * +1.5 per meaningful word shared between the question and the memory value
Memories below the threshold are excluded, so unrelated facts never reach the LLM.

Follow-ups such as "Why do you say that?" carry no topic of their own, so the previous user
message's topics are borrowed. Recall questions ("What do you remember about me?") with no
specific topic return everything.
"""

import re

from app.memory import topics
from app.models import Memory, ScoredMemory

ALWAYS_INCLUDE_KEYS = frozenset({"language_preference", "name"})
TOPIC_MATCH_SCORE = 3.0
WORD_OVERLAP_SCORE = 1.5
MIN_SCORE = 1.5

_RECALL_RE = re.compile(
    r"\b(?:what do you (?:know|remember)|do you remember|what have i (?:told|shared)|"
    r"what did i (?:tell|say|share)|what you know about me)\b",
    re.I,
)
_WORD_RE = re.compile(r"[a-z][a-z']{2,}")
_STOPWORDS = frozenset(
    """
    about above after again also and any are been being but can could did does doing done
    for from get getting had has have having her here him his how into its it's just like
    love make more most need not now our out over own really same she should some such than
    that the their them then there these they this those through too under very was were
    what when where which while who whom why will with would you your yours i'm i've i'd
    i'll me my mine myself user want wants wanted plan plans planning planned prefer
    prefers think thinking going next year years month months week know remember tell told
    say said interested enjoy enjoys advice guidance life good best time today tomorrow
    focus thing things lot please help kind sure
    """.split()
)


def _content_words(text: str) -> set[str]:
    words = set()
    for word in _WORD_RE.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        words.add(word)
    return words


class MemoryRetriever:
    def __init__(self, top_k: int = 5) -> None:
        self._top_k = top_k

    def select(
        self,
        query: str,
        memories: list[Memory],
        previous_user_message: str | None = None,
    ) -> list[ScoredMemory]:
        query_topics = topics.detect_topics(query)
        query_words = _content_words(query)

        # Checked before borrowing topics, so "What do you remember about me?" asked right
        # after a career question still returns everything, not only career memories.
        if _RECALL_RE.search(query) and not query_topics:
            scored = [
                ScoredMemory(m, m.confidence, "recall: user asked what is remembered") for m in memories
            ]
            return self._rank(scored, limit=max(self._top_k, 10))

        follow_up = False
        if not query_topics and previous_user_message:
            query_topics = topics.detect_topics(previous_user_message)
            query_words |= _content_words(previous_user_message)
            follow_up = bool(query_topics)

        scored = []
        for memory in memories:
            result = self._score(memory, query_topics, query_words, follow_up)
            if result is not None:
                scored.append(result)
        return self._rank(scored, limit=self._top_k)

    @staticmethod
    def _score(
        memory: Memory, query_topics: set[str], query_words: set[str], follow_up: bool
    ) -> ScoredMemory | None:
        if memory.key in ALWAYS_INCLUDE_KEYS:
            return ScoredMemory(memory, 10 + memory.confidence, "profile: always relevant")

        score, reasons = 0.0, []
        memory_topics = {memory.category} | topics.detect_topics(memory.value)
        if shared_topics := query_topics & memory_topics:
            score += TOPIC_MATCH_SCORE
            reasons.append(f"topic: {', '.join(sorted(shared_topics))}")
        if shared_words := query_words & _content_words(memory.value):
            score += WORD_OVERLAP_SCORE * len(shared_words)
            reasons.append(f"keywords: {', '.join(sorted(shared_words))}")

        if score < MIN_SCORE:
            return None
        if follow_up:
            reasons.append("via previous question")
        return ScoredMemory(memory, score + memory.confidence, "; ".join(reasons))

    @staticmethod
    def _rank(scored: list[ScoredMemory], limit: int) -> list[ScoredMemory]:
        scored.sort(key=lambda s: (s.score, s.memory.updated_at), reverse=True)
        return scored[:limit]
