from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from app.api.schemas import ChatRequest, ChatResponse, ContextItem, HistoryMessageOut, MemoryOut
from app.services.chat_service import ChatService
from app.storage.repositories import HistoryRepository, MemoryRepository

router = APIRouter()


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.container.chat_service


def get_memory_repo(request: Request) -> MemoryRepository:
    return request.app.state.container.memory_repo


def get_history_repo(request: Request) -> HistoryRepository:
    return request.app.state.container.history_repo


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, service: Annotated[ChatService, Depends(get_chat_service)]) -> ChatResponse:
    result = service.chat(body.user_id, body.session_id, body.message)
    return ChatResponse(
        user_id=body.user_id,
        session_id=body.session_id,
        response=result.response,
        context_used=[s.memory.key for s in result.context_used],
        context_details=[
            ContextItem(key=s.memory.key, value=s.memory.value, score=round(s.score, 2), reason=s.reason)
            for s in result.context_used
        ],
        memories_saved=result.memories_saved,
        history_messages_used=result.history_messages_used,
        llm_fallback=result.llm_fallback,
    )


@router.get("/users/{user_id}/memories", response_model=list[MemoryOut])
def list_memories(
    user_id: str, repo: Annotated[MemoryRepository, Depends(get_memory_repo)]
) -> list[MemoryOut]:
    return [
        MemoryOut(
            key=m.key, category=m.category, value=m.value, confidence=m.confidence, updated_at=m.updated_at
        )
        for m in repo.list_for_user(user_id)
    ]


@router.get("/sessions/{session_id}/history", response_model=list[HistoryMessageOut])
def session_history(
    session_id: str,
    user_id: Annotated[str, Query(min_length=1)],
    repo: Annotated[HistoryRepository, Depends(get_history_repo)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[HistoryMessageOut]:
    return [
        HistoryMessageOut(role=m.role, content=m.content) for m in repo.recent(user_id, session_id, limit)
    ]


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
