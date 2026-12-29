"""SQLite-backed persistent session and message store.

Sessions, conversation history, and per-session state survive API restarts.
Postgres + the LangGraph checkpointer replace this backing in Phase 3 while
keeping the same repository methods.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from agentic_platform.config import settings


def _now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class SessionRecord:
    """Stored metadata for one chat session."""

    session_id: str
    user_id: str
    task: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class MessageRecord:
    """One persisted conversation message."""

    role: str
    content: str
    created_at: str


@dataclass(frozen=True)
class ApprovalRecord:
    """A write/destructive tool call paused until a human decides.

    ``status`` moves ``pending`` -> ``approved`` | ``rejected`` (the human
    decision, claimed atomically) -> ``executed`` | ``failed`` (the outcome).
    """

    approval_id: str
    session_id: str
    user_id: str
    step_id: str
    agent: str
    tool: str
    arguments: dict[str, object]
    goal: str
    status: str
    created_at: str
    decided_at: str | None = None
    decided_by: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, object]:
        """Return the JSON shape sent to the UI."""
        return {
            "approval_id": self.approval_id,
            "session_id": self.session_id,
            "step_id": self.step_id,
            "agent": self.agent,
            "tool": self.tool,
            "arguments": self.arguments,
            "status": self.status,
            "created_at": self.created_at,
        }


class ApprovalNotFoundError(LookupError):
    """Raised when an approval id does not exist or belongs to another user."""

    def __init__(self, approval_id: str) -> None:
        super().__init__(f"approval not found: {approval_id}")


class ApprovalStateError(RuntimeError):
    """Raised when an approval was already decided (e.g. a double click)."""

    def __init__(self, approval_id: str, status: str) -> None:
        self.status = status
        super().__init__(f"approval {approval_id} is already {status}")


class SessionNotFoundError(LookupError):
    """Raised when a session id does not exist."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session not found: {session_id}")


class SessionAccessError(PermissionError):
    """Raised when a user tries to access another user's session."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session does not belong to user: {session_id}")


class SqliteSessionStore:
    """Persistent session/message repository backed by a local SQLite file."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    task TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    state_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL
                        REFERENCES sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_user
                    ON sessions(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL
                        REFERENCES sessions(session_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    decided_at TEXT,
                    decided_by TEXT,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_approvals_session
                    ON approvals(session_id, status);
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    approval_id TEXT,
                    user_id TEXT,
                    action TEXT NOT NULL,
                    detail TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_id=str(row["session_id"]),
            user_id=str(row["user_id"]),
            task=str(row["task"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def create_session(self, session_id: str, user_id: str, task: str) -> SessionRecord:
        """Insert a new session and return its record."""
        timestamp = _now()
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, user_id, task, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (session_id, user_id, task, timestamp, timestamp),
            )
        return SessionRecord(
            session_id=session_id,
            user_id=user_id,
            task=task,
            created_at=timestamp,
            updated_at=timestamp,
        )

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Return the session record for *session_id*, or ``None``."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT session_id, user_id, task, created_at, updated_at"
                " FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return self._row_to_session(row) if row is not None else None

    def get_or_create_session(self, session_id: str, user_id: str, task: str) -> SessionRecord:
        """Return an existing session (checking ownership) or create it.

        Raises:
            SessionAccessError: If the session belongs to a different user.
        """
        existing = self.get_session(session_id)
        if existing is not None:
            if existing.user_id != user_id:
                raise SessionAccessError(session_id)
            return existing
        try:
            return self.create_session(session_id, user_id, task)
        except sqlite3.IntegrityError:
            # Another request created the same session concurrently.
            existing = self.get_session(session_id)
            if existing is None:
                raise
            if existing.user_id != user_id:
                raise SessionAccessError(session_id) from None
            return existing

    def list_sessions(self, user_id: str) -> list[SessionRecord]:
        """List *user_id*'s sessions, most recently updated first."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT session_id, user_id, task, created_at, updated_at"
                " FROM sessions WHERE user_id = ?"
                " ORDER BY updated_at DESC, created_at DESC",
                (user_id,),
            ).fetchall()
        return [self._row_to_session(row) for row in rows]

    def append_message(self, session_id: str, role: str, content: str) -> None:
        """Append one message to a session and bump its ``updated_at``."""
        timestamp = _now()
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, timestamp),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (timestamp, session_id),
            )

    def list_messages(self, session_id: str, limit: int | None = None) -> list[MessageRecord]:
        """Return messages for *session_id* in chronological order.

        Args:
            session_id: Session to read.
            limit: When given, return only the most recent *limit* messages
                (still in chronological order).
        """
        with self._connection() as conn:
            if limit is None:
                rows = conn.execute(
                    "SELECT role, content, created_at FROM messages"
                    " WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT role, content, created_at FROM ("
                    "  SELECT id, role, content, created_at FROM messages"
                    "  WHERE session_id = ? ORDER BY id DESC LIMIT ?"
                    ") ORDER BY id ASC",
                    (session_id, limit),
                ).fetchall()
        return [
            MessageRecord(
                role=str(row["role"]),
                content=str(row["content"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def save_state(self, session_id: str, state: Mapping[str, object]) -> None:
        """Persist JSON-serializable session state for *session_id*."""
        serialized = json.dumps(dict(state), default=str)
        with self._connection() as conn:
            conn.execute(
                "UPDATE sessions SET state_json = ? WHERE session_id = ?",
                (serialized, session_id),
            )

    def load_state(self, session_id: str) -> dict[str, object]:
        """Load persisted session state, returning ``{}`` when unset."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return {}
        try:
            parsed: Any = json.loads(str(row["state_json"]))
        except ValueError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        return cast(dict[str, object], parsed)


    # ------------------------------------------------------------------
    # Human approvals (survive restarts) and the append-only audit log
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> ApprovalRecord:
        try:
            parsed: Any = json.loads(str(row["arguments_json"]))
        except ValueError:
            parsed = {}
        arguments = cast(dict[str, object], parsed) if isinstance(parsed, dict) else {}
        return ApprovalRecord(
            approval_id=str(row["approval_id"]),
            session_id=str(row["session_id"]),
            user_id=str(row["user_id"]),
            step_id=str(row["step_id"]),
            agent=str(row["agent"]),
            tool=str(row["tool"]),
            arguments=arguments,
            goal=str(row["goal"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            decided_at=None if row["decided_at"] is None else str(row["decided_at"]),
            decided_by=None if row["decided_by"] is None else str(row["decided_by"]),
            error=None if row["error"] is None else str(row["error"]),
        )

    def create_approval(  # noqa: PLR0913
        self,
        session_id: str,
        user_id: str,
        step_id: str,
        agent: str,
        tool: str,
        arguments: Mapping[str, object],
        goal: str,
    ) -> ApprovalRecord:
        """Persist a paused tool call and return it with a unique id."""
        approval_id = str(uuid.uuid4())
        timestamp = _now()
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO approvals (approval_id, session_id, user_id, step_id, agent, tool,"
                " arguments_json, goal, status, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                (
                    approval_id,
                    session_id,
                    user_id,
                    step_id,
                    agent,
                    tool,
                    json.dumps(dict(arguments), default=str),
                    goal,
                    timestamp,
                ),
            )
        record = self.get_approval(approval_id)
        assert record is not None
        return record

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        """Return one approval, or ``None``."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return self._row_to_approval(row) if row is not None else None

    def list_pending_approvals(self, session_id: str) -> list[ApprovalRecord]:
        """Approvals in *session_id* still waiting for a human, oldest first."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM approvals WHERE session_id = ? AND status = 'pending'"
                " ORDER BY created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
        return [self._row_to_approval(row) for row in rows]

    def decide_approval(
        self,
        approval_id: str,
        status: str,
        decided_by: str,
        arguments: Mapping[str, object] | None = None,
    ) -> bool:
        """Atomically claim a pending approval for a decision.

        Returns ``False`` when the approval is no longer ``pending`` so a
        double click or retry can never run the tool twice. When *arguments*
        is given (the human edited them) they replace the stored arguments.
        """
        with self._connection() as conn:
            if arguments is None:
                cursor = conn.execute(
                    "UPDATE approvals SET status = ?, decided_at = ?, decided_by = ?"
                    " WHERE approval_id = ? AND status = 'pending'",
                    (status, _now(), decided_by, approval_id),
                )
            else:
                cursor = conn.execute(
                    "UPDATE approvals SET status = ?, decided_at = ?, decided_by = ?,"
                    " arguments_json = ? WHERE approval_id = ? AND status = 'pending'",
                    (
                        status,
                        _now(),
                        decided_by,
                        json.dumps(dict(arguments), default=str),
                        approval_id,
                    ),
                )
            return cursor.rowcount == 1

    def finish_approval(self, approval_id: str, status: str, error: str | None = None) -> None:
        """Record the outcome (``executed`` / ``failed``) of an approved call."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE approvals SET status = ?, error = ? WHERE approval_id = ?",
                (status, error, approval_id),
            )

    def add_audit(
        self,
        action: str,
        *,
        session_id: str | None = None,
        approval_id: str | None = None,
        user_id: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Append one row to the audit log (never updated or deleted)."""
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO audit_log (session_id, approval_id, user_id, action, detail,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, approval_id, user_id, action, detail, _now()),
            )

    def list_audit(self, approval_id: str) -> list[str]:
        """Return the audit actions recorded for *approval_id*, oldest first."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT action FROM audit_log WHERE approval_id = ? ORDER BY id ASC",
                (approval_id,),
            ).fetchall()
        return [str(row["action"]) for row in rows]


@lru_cache(maxsize=1)
def get_default_session_store() -> SqliteSessionStore:
    """Return the process-wide session store configured by settings."""
    return SqliteSessionStore(settings.session_db_path)
