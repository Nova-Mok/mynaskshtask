"""Application settings, loaded from environment variables (or a local .env file)."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage
    database_path: str = "data/mynaksh.db"

    # LLM
    llm_provider: Literal["gemini", "mock"] = "gemini"
    # A pinned model gives stable latency; the "-latest" aliases can move to a busier model.
    llm_model: str = "gemini-3.5-flash"
    gemini_api_key: str | None = None
    # Chat replies are short and latency-sensitive, so little reasoning is needed (Gemini 3+).
    llm_thinking_level: Literal["minimal", "low", "medium", "high"] = "low"
    llm_max_tokens: int = 4096
    llm_timeout_seconds: float = 30.0

    # Memory
    # rules  -> deterministic regex/keyword extraction only
    # llm    -> LLM extraction (structured JSON); falls back to rules if the LLM fails
    memory_extractor: Literal["rules", "llm"] = "rules"
    memory_top_k: int = 5

    # Conversation history: number of most recent messages (user + assistant) sent to the LLM.
    history_max_messages: int = 6


@lru_cache
def get_settings() -> Settings:
    return Settings()
