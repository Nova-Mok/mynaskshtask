"""Provider-agnostic LLM interface.

Everything outside `app.llm` depends only on this protocol, so the provider can be swapped
(or replaced with `MockLLM` in tests) without touching the chat or memory logic.
"""

from typing import Any, Protocol

from app.models import ChatMessage


class LLMError(Exception):
    """Raised when the LLM provider cannot produce a usable answer."""


class LLMClient(Protocol):
    def generate(self, system: str, messages: list[ChatMessage]) -> str:
        """Return the assistant's reply to `messages` under the `system` instructions."""
        ...

    def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return a JSON object that conforms to `schema`."""
        ...
