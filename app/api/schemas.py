"""HTTP request/response schemas."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ChatRequest(BaseModel):
    user_id: NonBlankText = Field(max_length=128, examples=["user-123"])
    session_id: NonBlankText = Field(max_length=128, examples=["session-456"])
    message: NonBlankText = Field(max_length=4000, examples=["What should I focus on for my career?"])


class ContextItem(BaseModel):
    key: str
    value: str
    score: float
    reason: str


class ChatResponse(BaseModel):
    user_id: str
    session_id: str
    response: str
    context_used: list[str] = Field(description="Keys of the memories given to the LLM")
    context_details: list[ContextItem] = Field(description="Why each memory was selected")
    memories_saved: list[str] = Field(description="Memory keys saved or updated from this message")
    history_messages_used: int
    llm_fallback: bool = Field(description="True if the LLM was unavailable")


class MemoryOut(BaseModel):
    key: str
    category: str
    value: str
    confidence: float
    updated_at: str


class HistoryMessageOut(BaseModel):
    role: str
    content: str
