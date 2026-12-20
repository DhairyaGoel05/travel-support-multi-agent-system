"""Durable state: LangGraph checkpoints, chat sessions and pending approvals.

With DATABASE_URL set (e.g. postgresql://travel:travel@postgres:5432/travel) everything
lives in Postgres, so a restart or a second app instance does not lose a conversation
or an approval waiting on a human. Without it, in-memory stores keep local
development and tests dependency-free.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver


def database_url() -> str | None:
    return os.getenv("DATABASE_URL") or None


@lru_cache(maxsize=1)
def _pool():
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        database_url(),
        min_size=1,
        max_size=int(os.getenv("DB_POOL_SIZE", "10")),
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=True,
    )
    with pool.connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_approvals (
                session_id TEXT PRIMARY KEY REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                approval_id TEXT NOT NULL,
                question TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )
    return pool


def checkpointer():
    if not database_url():
        return InMemorySaver()
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = PostgresSaver(_pool())
    saver.setup()
    return saver


class MemoryStore:
    def __init__(self):
        self._sessions: set[str] = set()
        self._pending: dict[str, tuple[str, str]] = {}
        self._lock = threading.Lock()

    def add_session(self, sid: str) -> None:
        with self._lock:
            self._sessions.add(sid)

    def has_session(self, sid: str | None) -> bool:
        return sid is not None and sid in self._sessions

    def set_pending(self, sid: str, approval_id: str, question: str) -> None:
        with self._lock:
            self._pending[sid] = (approval_id, question)

    def get_pending(self, sid: str) -> tuple[str, str] | None:
        return self._pending.get(sid)

    def clear_pending(self, sid: str) -> None:
        with self._lock:
            self._pending.pop(sid, None)


class PostgresStore:
    def add_session(self, sid: str) -> None:
        with _pool().connection() as conn:
            conn.execute("INSERT INTO chat_sessions (session_id) VALUES (%s) ON CONFLICT DO NOTHING", (sid,))

    def has_session(self, sid: str | None) -> bool:
        if not sid:
            return False
        with _pool().connection() as conn:
            return conn.execute("SELECT 1 FROM chat_sessions WHERE session_id = %s", (sid,)).fetchone() is not None

    def set_pending(self, sid: str, approval_id: str, question: str) -> None:
        with _pool().connection() as conn:
            conn.execute(
                "INSERT INTO pending_approvals (session_id, approval_id, question) VALUES (%s, %s, %s)"
                " ON CONFLICT (session_id) DO UPDATE SET approval_id = EXCLUDED.approval_id,"
                " question = EXCLUDED.question, created_at = now()",
                (sid, approval_id, question),
            )

    def get_pending(self, sid: str) -> tuple[str, str] | None:
        with _pool().connection() as conn:
            row = conn.execute(
                "SELECT approval_id, question FROM pending_approvals WHERE session_id = %s", (sid,)
            ).fetchone()
        return (row[0], row[1]) if row else None

    def clear_pending(self, sid: str) -> None:
        with _pool().connection() as conn:
            conn.execute("DELETE FROM pending_approvals WHERE session_id = %s", (sid,))


@lru_cache(maxsize=1)
def store() -> MemoryStore | PostgresStore:
    return PostgresStore() if database_url() else MemoryStore()


def backend() -> str:
    return "postgres" if database_url() else "memory"
