from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.mock import MockLLM
from app.main import create_app


@pytest.fixture
def mock_llm() -> MockLLM:
    return MockLLM()


@pytest.fixture
def make_client(tmp_path) -> Callable[..., TestClient]:
    """Build an isolated app (fresh SQLite file) wired to the given mock LLM."""

    def _make(llm: MockLLM, **overrides) -> TestClient:
        settings = Settings(
            _env_file=None,
            database_path=str(tmp_path / "test.db"),
            llm_provider="mock",
            memory_extractor="rules",
            **overrides,
        )
        return TestClient(create_app(settings=settings, llm=llm))

    return _make


@pytest.fixture
def client(make_client, mock_llm) -> TestClient:
    return make_client(mock_llm)


@pytest.fixture
def send(client) -> Callable[..., dict]:
    def _send(message: str, session_id: str = "s1", user_id: str = "user-123") -> dict:
        res = client.post("/chat", json={"user_id": user_id, "session_id": session_id, "message": message})
        assert res.status_code == 200, res.text
        return res.json()

    return _send
