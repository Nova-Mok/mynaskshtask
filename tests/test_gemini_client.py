"""Checks the Gemini adapter builds the right request and maps failures, without network access."""

import json
from types import SimpleNamespace

import pytest
from google.genai import errors

from app.llm.base import LLMError
from app.llm.gemini_client import GeminiLLM
from app.models import ChatMessage


class FakeModels:
    """Stands in for `genai.Client().models`, recording the request it receives."""

    def __init__(self, text: str | None = "ok", error: Exception | None = None) -> None:
        self.text, self.error, self.request = text, error, None

    def generate_content(self, *, model, contents, config):
        self.request = {"model": model, "contents": contents, "config": config}
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def _llm(models: FakeModels) -> GeminiLLM:
    return GeminiLLM(model="gemini-3.5-flash", api_key=None, client=SimpleNamespace(models=models))


def test_generate_sends_system_prompt_and_history_with_gemini_roles():
    models = FakeModels(text="Namaste!")
    history = [ChatMessage("user", "hi"), ChatMessage("assistant", "hello"), ChatMessage("user", "why?")]

    reply = _llm(models).generate("be kind", history)

    assert reply == "Namaste!"
    assert models.request["model"] == "gemini-3.5-flash"
    assert models.request["config"].system_instruction == "be kind"
    assert models.request["config"].thinking_config.thinking_level == "LOW"
    assert [c.role for c in models.request["contents"]] == ["user", "model", "user"]
    assert models.request["contents"][-1].parts[0].text == "why?"


def test_generate_json_requests_schema_constrained_json():
    schema = {"type": "object", "properties": {"memories": {"type": "array"}}}
    models = FakeModels(text=json.dumps({"memories": []}))

    assert _llm(models).generate_json("sys", "msg", schema) == {"memories": []}
    config = models.request["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema


@pytest.mark.parametrize(
    "models",
    [
        FakeModels(error=errors.ClientError(403, {"error": {"code": 403, "message": "bad key"}})),
        FakeModels(error=errors.ServerError(503, {"error": {"code": 503, "message": "overloaded"}})),
        FakeModels(text=None),  # blocked by safety filters
    ],
)
def test_provider_failures_become_llm_errors(models):
    with pytest.raises(LLMError):
        _llm(models).generate("sys", [ChatMessage("user", "hi")])


def test_missing_api_key_fails_fast():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM(model="gemini-3.5-flash", api_key=None)
