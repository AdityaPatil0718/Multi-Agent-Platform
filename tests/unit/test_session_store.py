"""Unit tests for the SQLite session/message store.

Verifies sessions and messages survive reopening the database file,
ownership is enforced, history limits return the newest messages in
chronological order, and JSON state round-trips.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from agentic_platform.session.store import SessionAccessError, SqliteSessionStore

HISTORY_SIZE = 5
HISTORY_LIMIT = 3


def _store(tmp_path: Path) -> SqliteSessionStore:
    return SqliteSessionStore(tmp_path / "sessions.db")


def test_create_get_and_list_sessions(tmp_path: Path) -> None:
    store = _store(tmp_path)
    created = store.create_session("s1", "alice", "first task")
    store.create_session("s2", "alice", "second task")
    store.create_session("s3", "bob", "bob task")

    fetched = store.get_session("s1")
    assert fetched == created
    assert store.get_session("missing") is None

    alice_sessions = store.list_sessions("alice")
    assert {record.session_id for record in alice_sessions} == {"s1", "s2"}
    assert [record.session_id for record in store.list_sessions("bob")] == ["s3"]


def test_get_or_create_enforces_session_ownership(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.create_session("s1", "alice", "task")

    with pytest.raises(SessionAccessError):
        store.get_or_create_session("s1", "bob", "other")

    existing = store.get_or_create_session("s1", "alice", "ignored")
    assert existing.task == "task"

    created = store.get_or_create_session("s2", "bob", "new task")
    assert created.session_id == "s2"


def test_messages_persist_across_reopen_and_limit(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    store = SqliteSessionStore(db_path)
    store.create_session("s1", "alice", "task")

    for index in range(HISTORY_SIZE):
        role = "user" if index % 2 == 0 else "assistant"
        store.append_message("s1", role, f"m{index}")

    reopened = SqliteSessionStore(db_path)
    assert [m.content for m in reopened.list_messages("s1")] == [
        f"m{index}" for index in range(HISTORY_SIZE)
    ]
    latest = reopened.list_messages("s1", limit=HISTORY_LIMIT)
    assert [m.content for m in latest] == ["m2", "m3", "m4"]
    assert [m.role for m in latest] == ["user", "assistant", "user"]


def test_state_round_trips_as_json(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.create_session("s1", "alice", "task")
    assert store.load_state("s1") == {}

    state: dict[str, object] = {
        "agent_results": {"step-1": "answer"},
        "total_input_tokens": 7,
        "total_cost_usd": 0.5,
    }
    store.save_state("s1", state)
    assert store.load_state("s1") == state
