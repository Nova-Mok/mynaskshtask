"""Data access for conversation history and long-term memories."""

import sqlite3
from datetime import UTC, datetime

from app.models import ChatMessage, Memory, MemoryCandidate, Role
from app.storage.database import Database


def _now() -> str:
    return datetime.now(UTC).isoformat()


class HistoryRepository:
    """Short-term, per-session conversation history."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def append(self, user_id: str, session_id: str, role: Role, content: str) -> None:
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO messages (user_id, session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, session_id, role, content, _now()),
            )

    def recent(self, user_id: str, session_id: str, limit: int) -> list[ChatMessage]:
        """Return the last `limit` messages of a session, oldest first."""
        if limit <= 0:
            return []
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE user_id = ? AND session_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (user_id, session_id, limit),
            ).fetchall()
        return [ChatMessage(role=r["role"], content=r["content"]) for r in reversed(rows)]


class MemoryRepository:
    """Long-term, per-user memories. One row per (user_id, key) slot."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def upsert(self, user_id: str, candidate: MemoryCandidate) -> None:
        """Insert a memory or overwrite the existing value for the same key.

        Overwriting is what makes corrections work ("Actually, reply in English").
        The newest statement is treated as the truth for single-valued slots.
        """
        now = _now()
        with self._db.connect() as conn:
            conn.execute(
                """
                INSERT INTO memories
                    (user_id, key, category, value, confidence, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (user_id, key) DO UPDATE SET
                    category = excluded.category,
                    value = excluded.value,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    candidate.key,
                    candidate.category,
                    candidate.value,
                    candidate.confidence,
                    now,
                    now,
                ),
            )

    def list_for_user(self, user_id: str) -> list[Memory]:
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [self._to_memory(r) for r in rows]

    @staticmethod
    def _to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            key=row["key"],
            category=row["category"],
            value=row["value"],
            confidence=row["confidence"],
            updated_at=row["updated_at"],
        )
