"""MCP client for specialist agents.

Connects to a dedicated MCP server process (stdio) and discovers its tools
at startup and on reconnect (architecture rule 3). Every tool returned by
the server carries its ``read``/``write``/``destructive`` tag from the
server manifest (architecture rule 5); servers publish tags in each tool's
MCP ``_meta`` field and the client copies them into the discovered tool map.

The stdio transport is inherently subprocess-based. On Windows the official
``mcp`` library uses anyio task groups / cancel scopes that must be entered
and exited by the same asyncio task, and running that session on the main
API event loop can conflict with request cancellation. Every client
therefore owns one background thread running a single long-lived asyncio
task (:meth:`MCPClient._serve`) that owns the stdio stack and
:class:`~mcp.ClientSession` for its entire lifetime. The main loop submits
commands through a queue and awaits results resolved via
``call_soon_threadsafe``, so MCP internals never touch caller-side task
cancellation and results always wake the awaiting loop.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, cast

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent


def _tool_tags(meta: dict[str, Any] | None) -> list[str]:
    """Extract read/write/destructive tags from an MCP tool's ``_meta``."""
    raw = (meta or {}).get("tags")
    if not isinstance(raw, list):
        return []
    return [str(tag) for tag in raw]


class MCPNotConnectedError(RuntimeError):
    """Raised when a tool call is attempted without an active MCP session."""

    def __init__(self) -> None:
        super().__init__("mcp client not connected")


@dataclass
class _Command:
    """One operation for the background MCP session task."""

    kind: str  # connect | call | close
    payload: dict[str, Any]
    waiter: asyncio.Future[Any]
    main_loop: asyncio.AbstractEventLoop


class MCPClient:
    """Client for one dedicated MCP server process.

    The server is launched as a subprocess (stdio). Tools are discovered
    via ``list_tools`` on connect and re-discovered on reconnect.
    """

    def __init__(
        self,
        server_module: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        connect_timeout: float = 10.0,
        call_timeout: float = 30.0,
    ) -> None:
        self.server_module = server_module
        self.cwd = cwd
        self._env = dict(os.environ)
        if env:
            self._env.update(env)
        self.connect_timeout = connect_timeout
        self.call_timeout = call_timeout
        self._session: ClientSession | None = None
        self._exit_stack: Any = None
        self._tools: list[dict[str, Any]] = []
        self._connected = False
        self._bg_loop: asyncio.AbstractEventLoop | None = None
        self._bg_thread: threading.Thread | None = None
        self._cmd_queue: asyncio.Queue[_Command] | None = None
        self._start_lock = threading.Lock()
        self._started = False

    @property
    def connected(self) -> bool:
        return self._connected and self._session is not None

    @property
    def tools(self) -> list[dict[str, Any]]:
        return list(self._tools)

    def tool_map(self) -> dict[str, dict[str, Any]]:
        return {str(t["name"]): t for t in self._tools}

    # ------------------------------------------------------------------
    # Background session task
    # ------------------------------------------------------------------

    def _ensure_bg_loop(self) -> None:
        """Start the dedicated daemon thread running the MCP session task."""
        with self._start_lock:
            if self._started:
                return
            self._started = True

            def _thread_main() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                queue: asyncio.Queue[_Command] = asyncio.Queue()
                self._bg_loop = loop
                self._cmd_queue = queue
                try:
                    loop.run_until_complete(self._serve(queue))
                finally:
                    loop.close()

            self._bg_thread = threading.Thread(target=_thread_main, daemon=True)
            self._bg_thread.start()
        while self._bg_loop is None or self._cmd_queue is None:
            time.sleep(0.001)

    def _send_command(self, kind: str, payload: dict[str, Any]) -> asyncio.Future[Any]:
        """Queue a command for the background session task.

        Returns a future resolved on the caller's running event loop.
        """
        self._ensure_bg_loop()
        loop = self._bg_loop
        queue = self._cmd_queue
        assert loop is not None and queue is not None
        main_loop = asyncio.get_running_loop()
        waiter: asyncio.Future[Any] = main_loop.create_future()
        command = _Command(
            kind=kind,
            payload=payload,
            waiter=waiter,
            main_loop=main_loop,
        )
        loop.call_soon_threadsafe(queue.put_nowait, command)
        return waiter

    @staticmethod
    def _deliver(
        command: _Command,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        """Resolve *command*'s waiter on its original main event loop."""

        def _resolve() -> None:
            if command.waiter.done():
                return
            if error is not None:
                command.waiter.set_exception(error)
            else:
                command.waiter.set_result(result)

        try:
            command.main_loop.call_soon_threadsafe(_resolve)
        except RuntimeError:
            # The awaiting loop already closed during shutdown.
            pass

    async def _serve(self, queue: asyncio.Queue[_Command]) -> None:
        """Process MCP commands sequentially inside one background task."""
        while True:
            command = await queue.get()
            if command.kind == "connect":
                await self._handle_connect(command)
            elif command.kind == "call":
                await self._handle_call(command)
            elif command.kind == "close":
                await self._handle_close(command)
                return
            else:
                self._deliver(
                    command,
                    error=ValueError(f"unknown mcp command: {command.kind}"),
                )

    async def _handle_connect(self, command: _Command) -> None:
        params = cast(StdioServerParameters, command.payload["params"])
        try:
            self._exit_stack = stdio_client(params)
            read_stream, write_stream = await self._exit_stack.__aenter__()
            self._session = ClientSession(read_stream, write_stream)
            await self._session.__aenter__()
            await self._session.initialize()
            await self._discover_tools()
            if command.waiter.cancelled():
                # The caller already timed out; tear the connection back down.
                await self._cleanup_connection()
                return
            self._connected = True
        except Exception as exc:  # noqa: BLE001
            await self._cleanup_connection()
            self._deliver(command, error=exc)
            return
        self._deliver(command)

    async def _handle_call(self, command: _Command) -> None:
        session = self._session
        if not self._connected or session is None:
            self._deliver(command, error=MCPNotConnectedError())
            return
        tool = str(command.payload["tool"])
        arguments = cast(dict[str, object], command.payload["arguments"])
        try:
            result = await session.call_tool(tool, arguments)
        except Exception as exc:  # noqa: BLE001
            self._deliver(command, error=exc)
            return
        combined = "\n".join(
            content.text for content in result.content if isinstance(content, TextContent)
        )
        try:
            parsed: Any = json.loads(combined)
        except (json.JSONDecodeError, ValueError):
            parsed = {"text": combined}
        self._deliver(command, result=parsed)

    async def _handle_close(self, command: _Command) -> None:
        await self._cleanup_connection()
        self._deliver(command)

    async def _cleanup_connection(self) -> None:
        """Exit the MCP session and stdio stack in the session task."""
        self._connected = False
        session, self._session = self._session, None
        if session is not None:
            try:
                await session.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        stack, self._exit_stack = self._exit_stack, None
        if stack is not None:
            try:
                await stack.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass

    async def _discover_tools(self) -> None:
        session = self._session
        assert session is not None
        result = await session.list_tools()
        self._tools = [
            {
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": tool.inputSchema or {},
                "tags": _tool_tags(tool.meta),
            }
            for tool in result.tools
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Launch the server process, start the session and discover tools."""
        mod = importlib.import_module(self.server_module)
        server_path = getattr(mod, "__file__", None)
        if not server_path:
            raise ValueError("cannot resolve server module")  # noqa: TRY003

        params = StdioServerParameters(
            command=sys.executable,
            args=[server_path],
            env=self._env,
            cwd=self.cwd,
        )

        try:
            waiter = self._send_command("connect", {"params": params})
            await asyncio.wait_for(waiter, timeout=self.connect_timeout)
        except TimeoutError as exc:
            waiter.cancel()
            self._connected = False
            raise TimeoutError("mcp connect timed out") from exc  # noqa: TRY003

    async def reconnect(self) -> None:
        """Close and reopen the connection, re-discovering tools."""
        await self.close()
        await self.connect()

    async def call(self, tool: str, arguments: dict[str, object]) -> Any:
        """Call a tool on the MCP server and return its structured result."""
        if not self.connected or self._session is None:
            raise MCPNotConnectedError
        try:
            return await asyncio.wait_for(
                self._send_command("call", {"tool": tool, "arguments": arguments}),
                timeout=self.call_timeout,
            )
        except TimeoutError as exc:
            raise TimeoutError(f"mcp tool call timed out: {tool}") from exc  # noqa: TRY003

    async def close(self) -> None:
        """Close the client session, server subprocess and session task."""
        self._connected = False
        thread = self._bg_thread
        if (
            thread is not None
            and thread.is_alive()
            and self._bg_loop is not None
            and self._cmd_queue is not None
        ):
            try:
                await asyncio.wait_for(
                    self._send_command("close", {}),
                    timeout=5.0,
                )
            except Exception:  # noqa: BLE001
                pass
        if thread is not None and thread.is_alive():
            await asyncio.to_thread(thread.join, 2.0)
        self._session = None
        self._exit_stack = None
        self._bg_loop = None
        self._bg_thread = None
        self._cmd_queue = None
        self._started = False
