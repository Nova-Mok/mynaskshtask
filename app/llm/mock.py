"""Deterministic, offline LLM used in tests and for running the service without an API key."""

from dataclasses import dataclass, field
from typing import Any

from app.llm.base import LLMError
from app.models import ChatMessage


@dataclass
class LLMCall:
    system: str
    messages: list[ChatMessage]


@dataclass
class MockLLM:
    """Records every call so tests can assert on exactly what context reached the LLM."""

    fail: bool = False
    json_response: dict[str, Any] = field(default_factory=lambda: {"memories": []})
    calls: list[LLMCall] = field(default_factory=list)

    def generate(self, system: str, messages: list[ChatMessage]) -> str:
        self.calls.append(LLMCall(system=system, messages=list(messages)))
        if self.fail:
            raise LLMError("Mock LLM configured to fail")
        return f"[mock reply #{len(self.calls)}] You asked: {messages[-1].content}"

    def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        if self.fail:
            raise LLMError("Mock LLM configured to fail")
        return self.json_response

    @property
    def last_call(self) -> LLMCall:
        return self.calls[-1]
