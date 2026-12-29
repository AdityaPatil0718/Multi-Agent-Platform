"""Base specialist agent.

Each agent owns: a versioned system prompt, model config, a dedicated MCP
client connection, a dynamically discovered tool list (``list_tools`` at
startup and on reconnect), a tool allow-list, timeouts, bounded retries
with exponential backoff, execution state, and metrics.

Agents call tools only through their own MCP client — never through the
coordinator, and never through another agent (architecture rules 2, 3, 4).
Responses are streamed token-by-token through :meth:`BaseAgent.run_stream`.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from agentic_platform.config import settings
from agentic_platform.coordinator.mcp_client import MCPClient
from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMStreamChunk
from agentic_platform.security.guardrails import SECURITY_RULES, redact_secrets, wrap_untrusted
from agentic_platform.structured_logging import get_logger

logger = get_logger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# Tool invocations the agent may emit: ``TOOL_CALL:<name> <json args>``
_TOOL_CALL_RE = re.compile(r"TOOL_CALL:\s*(\S+)\s+(\{.*\})\s*$", re.DOTALL)
_TOOL_PREFIX = "TOOL_CALL:"
MAX_FALLBACK_CHARS = 4000
MAX_PROMPT_CHARS = 6000
# A reply this short that names an allowed tool is almost always the model
# *describing* a tool call ("I will use mail.send") instead of making it.
MAX_ANNOUNCE_CHARS = 800
MIN_ANSWER_CHARS = 25


class IncompleteStreamError(RuntimeError):
    """Raised when an LLM stream ends without a final usage chunk."""

    def __init__(self) -> None:
        super().__init__("LLM stream ended before completion")


class ToolArgumentsError(ValueError):
    """Raised when a ``TOOL_CALL`` directive has malformed JSON arguments."""

    def __init__(self, tool: str) -> None:
        super().__init__(f"invalid arguments for tool: {tool}")


class ApprovalRequired(Exception):  # noqa: N818
    """Raised when a write/destructive tool needs human approval.

    The coordinator catches this, persists the paused call as an approval
    row and streams ``approval_required``. After the human decides,
    ``POST /api/approvals/{id}`` resumes the call through
    :meth:`BaseAgent.run_approved_tool` (architecture rule 5).

    ``input_tokens`` / ``output_tokens`` / ``cost_usd`` carry the usage of the
    LLM call that produced the tool request, so it is not lost on interrupt.
    """

    def __init__(self, tool: str, arguments: dict[str, object]) -> None:
        self.tool = tool
        self.arguments = arguments
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        super().__init__(f"approval required for tool: {tool}")


@dataclass
class AgentMetrics:
    """Per-agent execution metrics."""

    calls: int = 0
    tool_calls: int = 0
    retries: int = 0
    errors: int = 0
    timeouts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class ExecutionState:
    """Per-agent execution state."""

    status: str = "idle"  # idle | running | completed | failed
    current_step: str | None = None
    last_error: str | None = None


@dataclass
class _FirstResponse:
    """Tracking state for the first model response of an agent run.

    ``decision`` starts ``undecided`` until the first non-prefix text proves
    the model is answering normally (``text``) or is emitting a tool
    directive (``tool``, buffered in full for parsing).
    """

    buffer: str = ""
    decision: str = "undecided"  # undecided | text | tool
    completion: LLMStreamChunk | None = None


class BaseAgent:
    """Base class for all specialist agents."""

    # Subclasses set these.
    name: str = "base"
    prompt_version: str = "v1"
    server_module: str = "mcp_servers.base_server"
    tool_allow_list: list[str] = field(default_factory=list)

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        gateway: ModelGateway | None = None,
        auto_connect: bool = False,
    ) -> None:
        self.model = model or settings.llm_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._gateway = gateway or ModelGateway()
        self.system_prompt = self._load_system_prompt()
        self.discovered_tools: list[dict[str, object]] = []
        self.mcp_client: MCPClient | None = None
        self.execution_state = ExecutionState()
        self.metrics = AgentMetrics()
        # (tool name, raw result) of the most recent tool call this run, so the
        # coordinator can remember it for follow-ups such as "yes, send it".
        self.last_tool: tuple[str, Any] | None = None
        self.logger = get_logger(f"agent.{self.name}")
        if auto_connect:
            raise RuntimeError("use connect()")  # noqa: TRY003

    def _load_system_prompt(self) -> str:
        path = PROMPTS_DIR / f"{self.name}.{self.prompt_version}.txt"
        if path.exists():
            return f"{path.read_text(encoding='utf-8')}\n\n{SECURITY_RULES}"
        return f"You are the {self.name} agent.\n\n{SECURITY_RULES}"

    @property
    def allowed_tools(self) -> list[str]:
        return list(self.tool_allow_list)

    async def connect(self) -> None:
        """Connect to the agent's dedicated MCP server and discover tools."""
        self.mcp_client = MCPClient(self.server_module)
        await self.mcp_client.connect()
        self.discovered_tools = self.mcp_client.tools
        self.logger.info(
            "agent_connected",
            extra={
                "agent": self.name,
                "server": self.server_module,
                "tools": [t["name"] for t in self.discovered_tools],
            },
        )

    async def _ensure_connected(self) -> None:
        if self.mcp_client is None or not self.mcp_client.connected:
            await self.connect()

    async def _attempt_stream(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[LLMStreamChunk]:
        """Forward one streaming attempt, recording usage on completion.

        Raises:
            IncompleteStreamError: If the stream ends without a ``done`` chunk.
        """
        async for chunk in self._gateway.stream(messages):
            if chunk.done:
                self.metrics.calls += 1
                self.metrics.input_tokens += chunk.input_tokens
                self.metrics.output_tokens += chunk.output_tokens
                self.metrics.cost_usd += chunk.cost_usd
                self.execution_state.status = "completed"
                yield chunk
                return
            yield chunk
        raise IncompleteStreamError

    async def _stream_with_retries(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[LLMStreamChunk]:
        """Open a streaming LLM call with bounded exponential-backoff retries.

        Retries happen only if no content has been emitted to the caller yet;
        a mid-stream failure propagates so partial answers are never restarted
        silently.
        """
        delay = 1.0
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            emitted = False
            try:
                self.execution_state.status = "running"
                async for chunk in self._attempt_stream(messages):
                    if not chunk.done:
                        emitted = True
                    yield chunk
                    if chunk.done:
                        return
            except Exception as exc:  # noqa: BLE001
                if emitted:
                    self.metrics.errors += 1
                    self.execution_state.status = "failed"
                    self.execution_state.last_error = type(exc).__name__
                    raise
                if isinstance(exc, TimeoutError):
                    self.metrics.timeouts += 1
                    self.execution_state.last_error = "timeout"
                else:
                    self.metrics.errors += 1
                    self.execution_state.last_error = type(exc).__name__
                last_error = exc
                if attempt < self.max_retries:
                    self.metrics.retries += 1
                    self.logger.warning(
                        "agent_call_retry",
                        extra={
                            "agent": self.name,
                            "attempt": attempt + 1,
                            "max_retries": self.max_retries,
                            "retry_in_seconds": delay,
                        },
                    )
                    await asyncio.sleep(delay)
                    delay *= 2
        self.execution_state.status = "failed"
        assert last_error is not None
        raise last_error

    def _is_allowed(self, tool: str) -> bool:
        return tool in self.tool_allow_list

    def _is_gated(self, tool: str) -> bool:
        """True if the tool needs human approval under the configured policy.

        Policy (see ``Settings.approval_required_tags`` / ``approval_required_tools``):
        by default only ``destructive`` tools and a few named tools are gated.
        Unknown tools and tools without tag metadata are always gated.
        """
        if tool in settings.approval_tools:
            return True
        for t in self.discovered_tools:
            if str(t.get("name")) == tool:
                tags = [str(tag) for tag in cast(list[object], t.get("tags") or [])]
                if not tags:
                    # Unknown tag metadata: conservatively gate the tool.
                    return True
                return any(tag in settings.approval_tags for tag in tags)
        # Conservative default: unknown tools are treated as gated.
        return True

    async def _execute_tool(
        self, tool: str, arguments: dict[str, object], *, approved: bool = False
    ) -> Any:
        """Run *tool* through this agent's MCP client.

        Gated (write/destructive) tools raise :class:`ApprovalRequired` unless
        ``approved`` is true, which only :meth:`run_approved_tool` sets after
        a human decision. The allow-list is enforced either way.
        """
        if not self._is_allowed(tool):
            raise PermissionError("tool not in allow-list")  # noqa: TRY003
        if self._is_gated(tool) and not approved:
            raise ApprovalRequired(tool, arguments)
        await self._ensure_connected()
        assert self.mcp_client is not None
        self.metrics.tool_calls += 1
        self.logger.info(
            "tool_called",
            extra={"agent": self.name, "tool": tool, "step": self.execution_state.current_step},
        )
        return await self.mcp_client.call(tool, arguments)

    @staticmethod
    def _describe_tool(tool: dict[str, object]) -> str:
        """One prompt line: ``name(arg*, arg): description`` (``*`` = required)."""
        schema = cast(dict[str, Any], tool.get("inputSchema") or {})
        properties = cast(dict[str, Any], schema.get("properties") or {})
        required = {str(name) for name in cast(list[object], schema.get("required") or [])}
        params = ", ".join(f"{name}{'*' if name in required else ''}" for name in properties)
        return f"- {tool['name']}({params}): {tool.get('description', '')}"

    def _build_messages(self, goal: str, context: str) -> list[dict[str, str]]:
        tools_desc = (
            "\n".join(self._describe_tool(t) for t in self.discovered_tools)
            or "no tools discovered"
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\n\n"
                    f"Available tools (* = required argument):\n{tools_desc}\n\n"
                    f"Context:\n{context}\n\n"
                    "If the goal can be fully answered in text (writing or explaining code, "
                    "drafting text, answering a question), answer directly and do NOT call a "
                    "tool. Call a tool only when the goal needs an action the tool performs "
                    "(save a file, run code, read or send email, use git, search). "
                    "To call a tool, reply with exactly one line:\n"
                    "TOOL_CALL:<name> <json-args>\n"
                    "using exactly the argument names listed above, and include every required "
                    "argument with its real value taken from the goal and context. "
                    "Otherwise provide your final answer."
                ),
            },
        ]

    async def _stream_first_response(
        self, messages: list[dict[str, str]], state: _FirstResponse
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream the first model reply, holding back a ``TOOL_CALL:`` prefix.

        Plain text is yielded as soon as it cannot be a tool directive, so the
        user sees tokens while the model is still generating. Tool directives
        are buffered in ``state.buffer`` for parsing after the stream ends.
        """
        async for chunk in self._stream_with_retries(messages):
            if chunk.done:
                state.completion = chunk
                continue
            if state.decision == "text":
                yield chunk
                continue
            state.buffer += chunk.content
            if state.decision != "undecided":
                continue
            stripped = state.buffer.lstrip()
            if stripped.startswith(_TOOL_PREFIX):
                state.decision = "tool"
            elif _TOOL_PREFIX.startswith(stripped):
                continue  # could still become a TOOL_CALL: prefix
            else:
                state.decision = "text"
                yield LLMStreamChunk(
                    content=state.buffer, model=chunk.model, provider=chunk.provider
                )
                state.buffer = ""

    @staticmethod
    def _require_completion(completion: LLMStreamChunk | None) -> LLMStreamChunk:
        if completion is None:
            raise IncompleteStreamError
        return completion

    @staticmethod
    def _parse_tool_call(buffer: str) -> tuple[str, dict[str, object]] | None:
        """Parse a buffered ``TOOL_CALL:`` directive, or return ``None``."""
        match = _TOOL_CALL_RE.search(buffer.strip())
        if match is None:
            return None
        tool_name = match.group(1)
        try:
            parsed: object = json.loads(match.group(2))
        except json.JSONDecodeError as exc:
            raise ToolArgumentsError(tool_name) from exc
        if not isinstance(parsed, dict):
            raise ToolArgumentsError(tool_name)
        return tool_name, cast(dict[str, object], parsed)

    async def _finish_tool_call(
        self,
        step_id: str,
        goal: str,
        buffer: str,
        completion: LLMStreamChunk,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Run a requested tool (or pass text through) and stream the follow-up."""
        parsed = self._parse_tool_call(buffer)
        if parsed is None:
            # Not a valid tool call after all; stream the buffered text.
            if buffer:
                yield LLMStreamChunk(
                    content=buffer, model=completion.model, provider=completion.provider
                )
            self.logger.info("agent_finished", extra={"agent": self.name, "step_id": step_id})
            yield completion
            return

        tool_name, tool_args = parsed
        try:
            result = await self._execute_tool(tool_name, tool_args)
        except ApprovalRequired as exc:
            # Keep the usage of the call that asked for the tool.
            exc.input_tokens = completion.input_tokens
            exc.output_tokens = completion.output_tokens
            exc.cost_usd = completion.cost_usd
            raise
        self.last_tool = (tool_name, result)

        async for chunk in self.stream_tool_followup(
            step_id, goal, tool_name, result, prior=completion, arguments=tool_args
        ):
            yield chunk

    async def run_approved_tool(self, tool: str, arguments: dict[str, object]) -> Any:
        """Execute a tool a human has approved (bypasses the approval gate).

        Only the coordinator's approval-resume path calls this, after the
        decision was claimed atomically in the session store.
        """
        result = await self._execute_tool(tool, arguments, approved=True)
        self.last_tool = (tool, result)
        return result

    async def stream_tool_followup(
        self,
        step_id: str,
        goal: str,
        tool_name: str,
        result: Any,
        prior: LLMStreamChunk | None = None,
        arguments: dict[str, object] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream the final answer after *tool_name* returned *result*.

        Yields content chunks, then a ``done`` chunk whose usage includes the
        ``prior`` completion (the call that requested the tool), if any.
        """
        called = ""
        if arguments:
            args_text = json.dumps(arguments, ensure_ascii=False, default=str)
            called = f"Tool called with arguments:\n{args_text[:MAX_PROMPT_CHARS]}\n\n"
        followup = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\n\n"
                    f"{called}"
                    f"Tool result for {tool_name}:\n{wrap_untrusted(self._result_to_text(result))}\n\n"
                    "Now write the final answer for the user in plain text or markdown. "
                    "Do not call any function or tool and do not output JSON. "
                    "If the user asked for text or code (an email, a blog post, a program), "
                    "show it in full, with code in fenced blocks, and then say briefly what "
                    "was done (for example where a file was saved).\n\n"
                    "Final answer:"
                ),
            },
        ]
        followup_done: LLMStreamChunk | None = None
        emitted = False
        try:
            held: list[LLMStreamChunk] = []
            held_chars = 0
            async for chunk in self._stream_with_retries(followup):
                if chunk.done:
                    followup_done = chunk
                elif emitted:
                    yield chunk
                else:
                    # Hold back the first few characters so a one-word reply
                    # such as "Tool" is never shown as the answer.
                    held.append(chunk)
                    held_chars += len(chunk.content or "")
                    if held_chars >= MIN_ANSWER_CHARS:
                        emitted = True
                        for pending in held:
                            yield pending
                        held = []
            done = self._require_completion(followup_done)
            if not emitted and held:
                text = "".join(c.content or "" for c in held)
                if len(text.split()) < 2:
                    raise ValueError(f"follow-up answer too short: {text!r}")  # noqa: TRY003, TRY301
                emitted = True
                for pending in held:
                    yield pending
        except Exception as exc:  # noqa: BLE001
            if emitted:
                raise
            # The tool already ran. Never lose its result just because the
            # model returned nothing (e.g. Gemini MALFORMED_FUNCTION_CALL).
            self.logger.warning(
                "tool_followup_fallback",
                extra={
                    "agent": self.name,
                    "tool": tool_name,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            yield LLMStreamChunk(
                content=self._render_tool_result(tool_name, result),
                model=self.model,
                provider="fallback",
            )
            yield LLMStreamChunk(
                done=True,
                model=self.model,
                provider="fallback",
                input_tokens=prior.input_tokens if prior else 0,
                output_tokens=prior.output_tokens if prior else 0,
                cost_usd=prior.cost_usd if prior else 0.0,
            )
            return
        # Appended by code, not the model, so links are exactly what was returned.
        links = self._source_links(result)
        if links:
            yield LLMStreamChunk(content=links, model=done.model, provider=done.provider)
        self.logger.info(
            "agent_finished",
            extra={"agent": self.name, "step_id": step_id, "tool": tool_name},
        )
        yield LLMStreamChunk(
            done=True,
            model=done.model,
            provider=done.provider,
            input_tokens=(prior.input_tokens if prior else 0) + done.input_tokens,
            output_tokens=(prior.output_tokens if prior else 0) + done.output_tokens,
            cost_usd=(prior.cost_usd if prior else 0.0) + done.cost_usd,
        )

    @staticmethod
    def _source_links(result: Any) -> str:
        """Markdown list of web sources in a tool result, or an empty string."""
        sources = result.get("sources") if isinstance(result, dict) else None
        lines: list[str] = []
        for source in sources if isinstance(sources, list) else []:
            if not isinstance(source, dict):
                continue
            url = str(source.get("url", "")).replace(")", "%29").replace(" ", "%20")
            if url.startswith(("https://", "http://")):
                title = str(source.get("title") or "source").replace("[", "").replace("]", "")
                lines.append(f"- [{title}]({url})")
        return "\n\nSources:\n" + "\n".join(lines) if lines else ""

    @staticmethod
    def _result_to_text(result: Any) -> str:
        """Readable ``key: value`` text for a tool result (no JSON braces).

        Used in the follow-up prompt, where raw JSON can be mistaken for a
        function call by some models, and in the user-facing fallback.
        """
        if isinstance(result, dict):
            lines: list[str] = []
            for key, value in cast(dict[str, Any], result).items():
                if key in {"tags", "tool", "sources"}:
                    continue
                if isinstance(value, dict | list):
                    value = json.dumps(value, ensure_ascii=False, default=str)
                lines.append(f"{key}: {value}")
            text = "\n".join(lines)
        elif isinstance(result, str):
            text = result
        else:
            text = json.dumps(result, ensure_ascii=False, default=str)
        text = redact_secrets(text)
        if len(text) > MAX_FALLBACK_CHARS:
            text = text[:MAX_FALLBACK_CHARS] + "\n... (truncated)"
        return text

    @classmethod
    def _render_tool_result(cls, tool_name: str, result: Any) -> str:
        """User-facing text shown when the model cannot write up a tool result."""
        return f"{tool_name} finished. I could not write it up, but this is what it returned:\n\n" + (
            cls._result_to_text(result)
        )

    async def run_stream(
        self, step_id: str, goal: str, context: str = ""
    ) -> AsyncIterator[LLMStreamChunk]:
        """Run this agent for *goal*, streaming its answer token-by-token.

        Yields content chunks as the LLM generates them, followed by a final
        ``done=True`` chunk carrying combined token usage. If the LLM asks for
        a gated tool, :class:`ApprovalRequired` is raised (by design, before
        any follow-up model call happens).
        """
        self.execution_state.current_step = step_id
        self.last_tool = None
        self.logger.info("agent_started", extra={"agent": self.name, "step_id": step_id})
        state = _FirstResponse()
        messages = self._build_messages(goal, context)
        shown: list[str] = []
        async for chunk in self._stream_first_response(messages, state):
            shown.append(chunk.content)
            yield chunk
        completion = self._require_completion(state.completion)

        if state.decision == "tool":
            async for chunk in self._finish_tool_call(step_id, goal, state.buffer, completion):
                yield chunk
            return

        # Plain text answer; flush any short buffered prefix (e.g. "T").
        if state.buffer:
            shown.append(state.buffer)
            yield LLMStreamChunk(
                content=state.buffer, model=completion.model, provider=completion.provider
            )

        announced = self._announced_tool("".join(shown))
        if announced is not None:
            nudged = await self._nudge_tool_call(messages, "".join(shown), announced, completion)
            if nudged is not None:
                buffer, combined = nudged
                self.logger.info(
                    "tool_call_nudged", extra={"agent": self.name, "tool": announced}
                )
                async for chunk in self._finish_tool_call(step_id, goal, buffer, combined):
                    yield chunk
                return

        self.logger.info("agent_finished", extra={"agent": self.name, "step_id": step_id})
        yield completion

    def _announced_tool(self, text: str) -> str | None:
        """Name of an allowed tool the reply talks about without having called it."""
        if not text.strip() or len(text) > MAX_ANNOUNCE_CHARS:
            return None
        for name in self.tool_allow_list:
            if name in text:
                return name
        return None

    async def _nudge_tool_call(
        self,
        messages: list[dict[str, str]],
        reply: str,
        tool: str,
        completion: LLMStreamChunk,
    ) -> tuple[str, LLMStreamChunk] | None:
        """Ask once for the real ``TOOL_CALL:`` line after the model only described it.

        Returns the directive text plus the combined usage, or ``None`` when the
        model still does not produce a valid call (the original reply then stands).
        """
        nudge = [
            *messages,
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": (
                    f"You described using {tool} but did not call it, so nothing happened. "
                    "Reply with exactly one line and nothing else:\n"
                    f"TOOL_CALL:{tool} <json-args>\n"
                    "Use every required argument, with real values from the conversation."
                ),
            },
        ]
        buffer = ""
        second: LLMStreamChunk | None = None
        try:
            async for chunk in self._stream_with_retries(nudge):
                if chunk.done:
                    second = chunk
                else:
                    buffer += chunk.content
            if second is None or not buffer.lstrip().startswith(_TOOL_PREFIX):
                return None
            if self._parse_tool_call(buffer) is None:
                return None
        except Exception:  # noqa: BLE001
            return None
        return buffer, LLMStreamChunk(
            done=True,
            model=second.model,
            provider=second.provider,
            input_tokens=completion.input_tokens + second.input_tokens,
            output_tokens=completion.output_tokens + second.output_tokens,
            cost_usd=completion.cost_usd + second.cost_usd,
        )

    async def run(self, step_id: str, goal: str, context: str = "") -> str:
        """Run this agent for *goal* and return the complete textual answer."""
        parts = [
            chunk.content
            async for chunk in self.run_stream(step_id, goal, context)
            if chunk.content
        ]
        return "".join(parts).strip()

    async def close(self) -> None:
        if self.mcp_client is not None:
            await self.mcp_client.close()
            self.mcp_client = None
