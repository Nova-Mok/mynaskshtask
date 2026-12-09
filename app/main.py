"""FastAPI application factory and dependency wiring.

Run with:  uvicorn app.main:create_app --factory
"""

import logging
from dataclasses import dataclass

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings, get_settings
from app.llm.base import LLMClient
from app.llm.factory import build_llm
from app.memory.extractors import build_extractor
from app.memory.retriever import MemoryRetriever
from app.services.chat_service import ChatService
from app.storage.database import Database
from app.storage.repositories import HistoryRepository, MemoryRepository


@dataclass(frozen=True)
class Container:
    chat_service: ChatService
    memory_repo: MemoryRepository
    history_repo: HistoryRepository


def build_container(settings: Settings, llm: LLMClient | None = None) -> Container:
    db = Database(settings.database_path)
    db.initialize()
    llm = llm or build_llm(settings)
    history_repo = HistoryRepository(db)
    memory_repo = MemoryRepository(db)
    chat_service = ChatService(
        llm=llm,
        history=history_repo,
        memories=memory_repo,
        extractor=build_extractor(settings.memory_extractor, llm),
        retriever=MemoryRetriever(top_k=settings.memory_top_k),
        history_max_messages=settings.history_max_messages,
    )
    return Container(chat_service=chat_service, memory_repo=memory_repo, history_repo=history_repo)


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    """Build the app. Tests pass their own settings and a mock LLM."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = settings or get_settings()
    app = FastAPI(title="MyNaksh Personalized AI Chat", version="1.0.0")
    app.state.container = build_container(settings, llm)
    app.include_router(router)
    return app
