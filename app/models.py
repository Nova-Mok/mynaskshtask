"""Internal domain models shared across layers (not the HTTP schemas)."""

from dataclasses import dataclass
from typing import Literal

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class MemoryCandidate:
    """A piece of information extracted from a message that may be worth remembering."""

    key: str  # stable slot, e.g. "career_goal", "language_preference", "interest:painting"
    category: str  # topic used for retrieval, e.g. "career", "preference", "interests"
    value: str
    confidence: float


@dataclass(frozen=True)
class Memory:
    key: str
    category: str
    value: str
    confidence: float
    updated_at: str


@dataclass(frozen=True)
class ScoredMemory:
    memory: Memory
    score: float
    reason: str
