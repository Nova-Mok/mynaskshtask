from app.config import Settings
from app.llm.base import LLMClient


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "mock":
        from app.llm.mock import MockLLM

        return MockLLM()

    from app.llm.gemini_client import GeminiLLM

    return GeminiLLM(
        model=settings.llm_model,
        api_key=settings.gemini_api_key,
        thinking_level=settings.llm_thinking_level,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
    )
