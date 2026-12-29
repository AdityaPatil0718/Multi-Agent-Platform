"""Shared conversation/session state.

Defines :class:`AgentSessionState`, the single piece of mutable state that
flows through the LangGraph coordinator. All agents read and write to it
through ``agent_results`` / ``tool_results`` keyed by plan step id — agents
never call each other directly (architecture rule 4).

Sessions, conversation history and the JSON-serialized state are persisted
by :class:`agentic_platform.session.store.SqliteSessionStore` so follow-up
turns resolve against earlier results across requests and restarts. Phase 3
replaces the backing store with Postgres + the LangGraph Postgres
checkpointer while keeping this state shape.
"""

from __future__ import annotations

from typing import TypedDict


class AgentSessionState(TypedDict, total=False):
    """Mutable state carried by one coordinator run.

    ``total=False`` lets the graph populate fields incrementally; the
    session store guarantees the required keys exist on load.
    """

    session_id: str
    user_id: str
    messages: list[dict[str, str]]
    current_task: str
    selected_agents: list[str]
    document_ids: list[str]
    last_agent: str  # specialist that handled the previous turn ("" after plain chat)
    execution_plan: list[dict[str, object]]
    agent_results: dict[str, object]
    tool_results: dict[str, object]
    pending_approvals: list[dict[str, object]]
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float


def initial_state(
    session_id: str,
    user_id: str,
    task: str,
    selected_agents: list[str],
) -> AgentSessionState:
    """Build a fresh :class:`AgentSessionState` for a new task."""
    return {
        "session_id": session_id,
        "user_id": user_id,
        "messages": [{"role": "user", "content": task}],
        "current_task": task,
        "selected_agents": selected_agents,
        "execution_plan": [],
        "agent_results": {},
        "tool_results": {},
        "pending_approvals": [],
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
    }
