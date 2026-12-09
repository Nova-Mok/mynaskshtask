"""Google Gemini implementation of `LLMClient` using the official google-genai SDK."""

import json
from typing import Any

import httpx2
from google import genai
from google.genai import errors, types

from app.llm.base import LLMError
from app.models import ChatMessage

# v1beta serves every current model, including the "-latest" aliases.
_API_VERSION = "v1beta"
# Retry transient failures (429 / 5xx) before the caller falls back.
_RETRY = types.HttpRetryOptions(attempts=3)
# Gemini calls the assistant role "model".
_ROLES = {"user": "user", "assistant": "model"}


class GeminiLLM:
    def __init__(
        self,
        model: str,
        api_key: str | None,
        thinking_level: str = "low",
        max_tokens: int = 4096,
        timeout: float = 30.0,
        client: genai.Client | None = None,
    ) -> None:
        if client is None and not api_key:
            raise LLMError("GEMINI_API_KEY is not set (or use LLM_PROVIDER=mock)")
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version=_API_VERSION, timeout=int(timeout * 1000), retry_options=_RETRY
            ),
        )
        self._model = model
        self._base_config = {
            "max_output_tokens": max_tokens,
            "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
        }

    def generate(self, system: str, messages: list[ChatMessage]) -> str:
        contents = [types.Content(role=_ROLES[m.role], parts=[types.Part(text=m.content)]) for m in messages]
        config = types.GenerateContentConfig(system_instruction=system, **self._base_config)
        return self._generate(contents, config)

    def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema,
            **self._base_config,
        )
        text = self._generate(prompt, config)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"LLM returned invalid JSON: {exc}") from exc

    def _generate(self, contents: Any, config: types.GenerateContentConfig) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model, contents=contents, config=config
            )
        except errors.APIError as exc:
            raise LLMError(f"Gemini API error {exc.code}: {exc.message}") from exc
        except httpx2.TransportError as exc:
            raise LLMError("Could not reach the Gemini API") from exc

        # `text` is empty when the response was blocked by safety filters or cut off.
        text = (response.text or "").strip()
        if not text:
            raise LLMError("Gemini returned no text (blocked or empty response)")
        return text
