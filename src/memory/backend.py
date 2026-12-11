"""
Basic Memory MCP backend and hermetic test double.

Manages an isolated ``basic-memory`` (>= 1.0) MCP server subprocess per vault
directory over ``stdio`` using the MIT-licensed ``mcp`` client SDK. Every
vault stores its private configuration, SQLite index, and advisory run lock
under ``<vault_dir>/.basic-memory/`` so ``~/.basic-memory/`` is never read or
modified.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import datetime
import fnmatch
import hashlib
import json
import logging
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import yaml
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_NAME = "universe"
CONFIG_DIR_NAME = ".basic-memory"
LOCK_FILE_NAME = "run.lock"
BMIGNORE_FILE_NAME = ".bmignore"

REQUIRED_BM_TOOLS: frozenset[str] = frozenset(
    {
        "bm_read",
        "bm_write",
        "bm_edit",
        "bm_list",
        "bm_find",
        "bm_search",
        "bm_context",
        "bm_delete",
    }
)


@dataclass(frozen=True, slots=True)
class McpToolSpec:
    """Metadata and JSON input schema for a discovered MCP tool."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCallOutcome:
    """Result returned by a Basic Memory MCP tool invocation."""

    text: str
    is_error: bool = False

    def json_data(self) -> Any:
        """Parses ``text`` as JSON, returning ``None`` on parse failure."""
        if not self.text:
            return None
        try:
            return json.loads(self.text)
        except json.JSONDecodeError:
            return None


@runtime_checkable
class MemoryBackend(Protocol):
    """Protocol implemented by live MCP sessions and offline test doubles."""

    vault_dir: pathlib.Path
    project_name: str

    def list_tools(self) -> list[McpToolSpec]:
        """Returns the discovered MCP tool specifications."""
        ...

    def call_tool_sync(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolCallOutcome:
        """Invokes a Basic Memory tool synchronously."""
        ...

    async def call_tool_async(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolCallOutcome:
        """Invokes a Basic Memory tool from any caller asyncio event loop."""
        ...

    def close(self) -> None:
        """Releases all underlying resources and locks."""
        ...

    def __enter__(self) -> MemoryBackend: ...

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...


def _is_pid_alive(pid: int) -> bool:
    """Returns ``True`` when the process with ``pid`` appears to be running."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class VaultLock:
    """Advisory lock preventing concurrent book runs against one vault."""

    def __init__(self, config_dir: pathlib.Path, book_slug: str = "") -> None:
        self.lock_path = config_dir / LOCK_FILE_NAME
        self.book_slug = book_slug
        self._acquired = False
        self._pid = os.getpid()

    def acquire(self) -> None:
        """Creates the lock file atomically, recovering from stale PIDs."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "pid": self._pid,
                "book_slug": self.book_slug,
                "acquired_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            },
            indent=2,
        )

        for _attempt in range(2):
            try:
                fd = os.open(
                    str(self.lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
            except FileExistsError:
                if not self._clear_if_stale():
                    holder = self._read_holder_summary()
                    raise RuntimeError(
                        f"Basic Memory vault '{self.lock_path.parent.parent}' "
                        f"is currently locked by another active run ({holder}). "
                        f"Wait for it to finish or remove '{self.lock_path}' "
                        "if the process is no longer running."
                    ) from None
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            self._acquired = True
            return

        raise RuntimeError(f"Could not acquire vault lock at '{self.lock_path}'.")

    def _read_holder_summary(self) -> str:
        try:
            raw = json.loads(self.lock_path.read_text(encoding="utf-8"))
            pid = raw.get("pid", "unknown")
            slug = raw.get("book_slug") or "unspecified"
            return f"pid={pid}, book={slug}"
        except Exception:
            return "unreadable lock metadata"

    def _clear_if_stale(self) -> bool:
        """Removes the lock file if the owning PID is no longer alive."""
        try:
            raw = json.loads(self.lock_path.read_text(encoding="utf-8"))
            pid = int(raw.get("pid", 0))
        except Exception:
            logging.warning("Removing corrupt vault lock file: %s", self.lock_path)
            self.lock_path.unlink(missing_ok=True)
            return True

        if pid != self._pid and _is_pid_alive(pid):
            return False
        if pid == self._pid:
            # Another live session in the same process holds this vault.
            return False

        logging.warning(
            "Removing stale vault lock held by dead PID %s: %s",
            pid,
            self.lock_path,
        )
        self.lock_path.unlink(missing_ok=True)
        return True

    def release(self) -> None:
        """Removes the lock file if this instance acquired it."""
        if not self._acquired:
            return
        try:
            self.lock_path.unlink(missing_ok=True)
        finally:
            self._acquired = False


def resolve_basic_memory_command(
    config: Mapping[str, Any] | None = None,
) -> list[str]:
    """
    Resolves the command used to invoke Basic Memory.

    Precedence:
    1. ``api_settings.basic_memory_command`` (string or list of strings)
    2. ``bm`` or ``basic-memory`` on ``PATH``
    3. ``uvx basic-memory`` when ``uvx`` is available on ``PATH``
    """
    api_settings = (config or {}).get("api_settings", {})
    configured = (
        api_settings.get("basic_memory_command")
        if isinstance(api_settings, Mapping)
        else None
    )
    if isinstance(configured, list):
        parts = [str(item).strip() for item in configured if str(item).strip()]
        if parts:
            return parts
    elif isinstance(configured, str) and configured.strip():
        parts = shlex.split(configured.strip())
        if parts:
            return parts

    for binary in ("bm", "basic-memory"):
        found = shutil.which(binary)
        if found:
            return [found]

    uvx_path = shutil.which("uvx")
    if uvx_path:
        return [uvx_path, "basic-memory"]

    raise RuntimeError(
        "Basic Memory executable was not found. Install it with "
        "'uv tool install basic-memory' (or ensure 'uvx' is on PATH), or set "
        "api_settings.basic_memory_command in config.yaml."
    )


def _parse_major_version(output: str) -> tuple[int, str] | None:
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", output)
    if not match:
        return None
    return int(match.group(1)), match.group(0)


def verify_basic_memory(config: Mapping[str, Any] | None = None) -> str:
    """
    Validates that Basic Memory >= 1.0 is callable without touching
    ``~/.basic-memory/``. Returns the detected version string.
    """
    cmd = resolve_basic_memory_command(config)
    with tempfile.TemporaryDirectory(prefix="bm_probe_") as tmp:
        tmp_path = pathlib.Path(tmp)
        env = dict(os.environ)
        env["BASIC_MEMORY_CONFIG_DIR"] = str(tmp_path / CONFIG_DIR_NAME)
        env["BASIC_MEMORY_HOME"] = str(tmp_path)
        env["FASTMCP_SHOW_CLI_BANNER"] = "false"
        try:
            proc = subprocess.run(
                [*cmd, "--version"],
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Configured Basic Memory command {cmd!r} could not be "
                f"executed: {exc}. Install with "
                "'uv tool install basic-memory'."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Timed out checking Basic Memory version via {cmd!r}."
            ) from exc

    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Basic Memory check failed (exit {proc.returncode}): "
            f"{combined or 'no output'}. Ensure basic-memory >= 1.0 is "
            "installed ('uv tool install basic-memory')."
        )

    parsed = _parse_major_version(combined)
    if parsed is None:
        logging.warning(
            "Could not parse Basic Memory version from '%s'; proceeding.",
            combined,
        )
        return combined or "unknown"

    major, version_str = parsed
    if major < 1:
        raise RuntimeError(
            f"Basic Memory {version_str} is too old; version >= 1.0 (with the "
            "bm_* MCP tool surface) is required. Upgrade with "
            "'uv tool upgrade basic-memory'."
        )

    logging.info(
        "Basic Memory verified: version %s via %s.", version_str, " ".join(cmd)
    )
    return version_str


def bootstrap_vault_config(
    vault_dir: pathlib.Path,
    *,
    project_name: str = PROJECT_NAME,
    semantic_search: bool = True,
    embedding_cache_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """
    Prepares ``<vault_dir>/.basic-memory/config.json`` and ``.bmignore`` so
    Basic Memory operates strictly inside ``vault_dir``.
    """
    resolved_vault = pathlib.Path(vault_dir).resolve()
    resolved_vault.mkdir(parents=True, exist_ok=True)
    config_dir = resolved_vault / CONFIG_DIR_NAME
    config_dir.mkdir(parents=True, exist_ok=True)

    config_payload: dict[str, Any] = {
        "projects": {
            project_name: {
                "path": str(resolved_vault),
                "mode": "local",
                "serve_skills": False,
            }
        },
        "default_project": project_name,
        "log_level": "WARNING",
        "cloud_promo_opt_out": True,
        "auto_update": False,
        "index_changes": False,
        "default_search_type": "hybrid" if semantic_search else "text",
        "write_note_overwrite_default": False,
        "enable_project_delete": False,
    }
    if embedding_cache_dir is not None:
        resolved_cache = pathlib.Path(embedding_cache_dir).resolve()
        resolved_cache.mkdir(parents=True, exist_ok=True)
        config_payload["semantic_embedding_cache_dir"] = str(resolved_cache)

    config_path = config_dir / "config.json"
    config_path.write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )

    bmignore_path = resolved_vault / BMIGNORE_FILE_NAME
    required_patterns = [f"{CONFIG_DIR_NAME}/", "*.lock"]
    existing_lines: list[str] = []
    if bmignore_path.exists():
        existing_lines = bmignore_path.read_text(encoding="utf-8").splitlines()
    missing = [p for p in required_patterns if p not in existing_lines]
    if missing:
        updated = existing_lines + missing
        bmignore_path.write_text("\n".join(updated) + "\n", encoding="utf-8")

    return config_dir


def _extract_mcp_text(result: Any) -> ToolCallOutcome:
    """Converts an MCP ``CallToolResult`` into ``ToolCallOutcome``."""
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            parts.append(str(block))
    is_error = bool(
        getattr(result, "is_error", False) or getattr(result, "isError", False)
    )
    return ToolCallOutcome(text="\n".join(parts).strip(), is_error=is_error)


def _tool_spec_from_mcp(tool: Any) -> McpToolSpec:
    """Normalises an MCP SDK ``Tool`` object across SDK versions."""
    schema = getattr(tool, "input_schema", None)
    if schema is None:
        schema = getattr(tool, "inputSchema", None)
    return McpToolSpec(
        name=str(getattr(tool, "name", "")),
        description=str(getattr(tool, "description", "") or ""),
        input_schema=dict(schema) if isinstance(schema, Mapping) else {},
    )


class BasicMemoryMcpSession:
    """
    Persistent per-run MCP client talking to an isolated ``basic-memory``
    subprocess over ``stdio``.

    Hosts a dedicated background ``asyncio`` event loop thread so both
    synchronous orchestrator helpers and Tau ``AgentTool`` coroutines running
    inside fresh ``asyncio.run()`` loops can share one warm MCP session.
    """

    def __init__(
        self,
        vault_dir: pathlib.Path,
        *,
        command: list[str] | None = None,
        config: Mapping[str, Any] | None = None,
        project_name: str = PROJECT_NAME,
        semantic_search: bool = True,
        embedding_cache_dir: pathlib.Path | None = None,
        book_slug: str = "",
        call_timeout_seconds: float = 120.0,
    ) -> None:
        self.vault_dir = pathlib.Path(vault_dir).resolve()
        self.project_name = project_name
        self._command = (
            list(command)
            if command is not None
            else resolve_basic_memory_command(config)
        )
        self._semantic_search = semantic_search
        self._embedding_cache_dir = embedding_cache_dir
        self._book_slug = book_slug
        self._call_timeout = call_timeout_seconds

        self._config_dir = self.vault_dir / CONFIG_DIR_NAME
        self._lock = VaultLock(self._config_dir, book_slug=book_slug)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._stop_event: asyncio.Event | None = None
        self._runner_task: asyncio.Task[None] | None = None
        self._tools: list[McpToolSpec] = []
        self._errlog: Any = None
        self._closed = True
        self._lifecycle_lock = threading.Lock()
        self._atexit_registered = False

    def start(self) -> BasicMemoryMcpSession:
        """Bootstraps the vault, acquires the lock, and launches MCP."""
        with self._lifecycle_lock:
            if not self._closed:
                return self
            self._config_dir = bootstrap_vault_config(
                self.vault_dir,
                project_name=self.project_name,
                semantic_search=self._semantic_search,
                embedding_cache_dir=self._embedding_cache_dir,
            )
            self._lock.acquire()
            try:
                self._start_loop_and_subprocess()
            except Exception:
                self._cleanup_loop_only()
                self._lock.release()
                raise
            self._closed = False
            if not self._atexit_registered:
                atexit.register(self.close)
                self._atexit_registered = True
            return self

    def _start_loop_and_subprocess(self) -> None:
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop_ready.set()
            loop.run_forever()

        thread = threading.Thread(
            target=_run_loop,
            name=f"basic-memory-mcp-{self.vault_dir.name[:24]}",
            daemon=True,
        )
        thread.start()
        loop_ready.wait(timeout=10.0)
        self._loop = loop
        self._thread = thread

        ready_future: concurrent.futures.Future[list[McpToolSpec]] = (
            concurrent.futures.Future()
        )
        self._errlog = open(self._config_dir / "mcp_stderr.log", "a", encoding="utf-8")

        env = dict(os.environ)
        env["BASIC_MEMORY_CONFIG_DIR"] = str(self._config_dir)
        env["BASIC_MEMORY_HOME"] = str(self.vault_dir)
        env["BASIC_MEMORY_DEFAULT_PROJECT"] = self.project_name
        env["BASIC_MEMORY_MCP_PROJECT"] = self.project_name
        env["FASTMCP_SHOW_CLI_BANNER"] = "false"

        server_params = StdioServerParameters(
            command=self._command[0],
            args=[
                *self._command[1:],
                "mcp",
                "--project",
                self.project_name,
            ],
            env=env,
        )

        async def _session_runner() -> None:
            stop_event = asyncio.Event()
            self._stop_event = stop_event
            try:
                async with stdio_client(server_params, errlog=self._errlog) as (
                    read_stream,
                    write_stream,
                ):
                    async with ClientSession(
                        read_stream, write_stream
                    ) as client_session:
                        await client_session.initialize()
                        tools_resp = await client_session.list_tools()
                        specs = [_tool_spec_from_mcp(t) for t in tools_resp.tools]
                        discovered_names = {s.name for s in specs}
                        missing = REQUIRED_BM_TOOLS - discovered_names
                        if missing:
                            raise RuntimeError(
                                "Basic Memory MCP server is missing required "
                                f"1.0+ tools: {sorted(missing)}. Upgrade "
                                "basic-memory to >= 1.0."
                            )
                        self._session = client_session
                        if not ready_future.done():
                            ready_future.set_result(specs)
                        await stop_event.wait()
            except Exception as exc:
                if not ready_future.done():
                    ready_future.set_exception(exc)
                else:
                    logging.warning(
                        "Basic Memory MCP session terminated unexpectedly: %s",
                        exc,
                    )
            finally:
                self._session = None

        async def _spawn() -> None:
            self._runner_task = asyncio.create_task(_session_runner())

        asyncio.run_coroutine_threadsafe(_spawn(), loop).result(timeout=10.0)
        self._tools = ready_future.result(timeout=self._call_timeout)
        logging.info(
            "Started Basic Memory MCP session for vault '%s' (%d tools).",
            self.vault_dir,
            len(self._tools),
        )

    def _restart_subprocess(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("Basic Memory MCP session is closed.")
            logging.warning(
                "Restarting Basic Memory MCP subprocess for vault '%s'...",
                self.vault_dir,
            )
            self._cleanup_loop_only()
            self._start_loop_and_subprocess()

    def _cleanup_loop_only(self) -> None:
        loop = self._loop
        thread = self._thread
        stop_event = self._stop_event
        runner_task = self._runner_task

        if loop is not None and loop.is_running():

            async def _shutdown() -> None:
                if stop_event is not None:
                    stop_event.set()
                if runner_task is not None and not runner_task.done():
                    try:
                        await asyncio.wait_for(runner_task, timeout=10.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        runner_task.cancel()
                    except Exception:
                        pass

            try:
                asyncio.run_coroutine_threadsafe(_shutdown(), loop).result(timeout=12.0)
            except Exception:
                pass
            loop.call_soon_threadsafe(loop.stop)

        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        if loop is not None and not loop.is_closed():
            try:
                loop.close()
            except Exception:
                pass

        if self._errlog is not None:
            try:
                self._errlog.close()
            except Exception:
                pass
            self._errlog = None

        self._loop = None
        self._thread = None
        self._session = None
        self._stop_event = None
        self._runner_task = None

    def close(self) -> None:
        """Stops the MCP subprocess, closes the event loop, and unlocks."""
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            self._cleanup_loop_only()
            self._lock.release()
            if self._atexit_registered:
                atexit.unregister(self.close)
                self._atexit_registered = False

    def __enter__(self) -> BasicMemoryMcpSession:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def list_tools(self) -> list[McpToolSpec]:
        """Returns the cached MCP tool specifications."""
        return list(self._tools)

    def _prepare_arguments(
        self, name: str, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        payload = {k: v for k, v in arguments.items() if v is not None}
        if name not in ("bm_man", "bm_project_list", "bm_project_create"):
            payload.setdefault("project", self.project_name)
        return payload

    def _submit_tool_call(
        self, name: str, arguments: Mapping[str, Any]
    ) -> concurrent.futures.Future[ToolCallOutcome]:
        if self._closed or self._loop is None:
            raise RuntimeError("Basic Memory MCP session is not running.")
        if self._session is None:
            self._restart_subprocess()
        assert self._loop is not None
        payload = self._prepare_arguments(name, arguments)

        async def _invoke() -> ToolCallOutcome:
            if self._session is None:
                raise ConnectionError("Basic Memory MCP client disconnected.")
            result = await self._session.call_tool(name, payload)
            return _extract_mcp_text(result)

        return asyncio.run_coroutine_threadsafe(_invoke(), self._loop)

    def call_tool_sync(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolCallOutcome:
        """Invokes an MCP tool synchronously, reconnecting once on crash."""
        try:
            return self._submit_tool_call(name, arguments).result(
                timeout=self._call_timeout
            )
        except (
            ConnectionError,
            BrokenPipeError,
            EOFError,
            RuntimeError,
        ) as exc:
            if self._closed:
                raise
            logging.warning(
                "Basic Memory call '%s' failed (%s); attempting reconnect.",
                name,
                exc,
            )
            self._restart_subprocess()
            return self._submit_tool_call(name, arguments).result(
                timeout=self._call_timeout
            )

    async def call_tool_async(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolCallOutcome:
        """Invokes an MCP tool safely from any caller asyncio event loop."""
        try:
            future = self._submit_tool_call(name, arguments)
            return await asyncio.wait_for(
                asyncio.wrap_future(future), timeout=self._call_timeout
            )
        except (
            ConnectionError,
            BrokenPipeError,
            EOFError,
            RuntimeError,
        ) as exc:
            if self._closed:
                raise
            logging.warning(
                "Async Basic Memory call '%s' failed (%s); reconnecting.",
                name,
                exc,
            )
            await asyncio.to_thread(self._restart_subprocess)
            future = self._submit_tool_call(name, arguments)
            return await asyncio.wait_for(
                asyncio.wrap_future(future), timeout=self._call_timeout
            )


# ---------------------------------------------------------------------------
# Hermetic in-process FakeMemoryBackend (offline unit test double)
# ---------------------------------------------------------------------------


def _fake_tool_specs() -> list[McpToolSpec]:
    """Returns Basic Memory 1.1-compatible schemas for offline unit tests."""
    proj_prop: dict[str, Any] = {
        "type": "string",
        "minLength": 1,
        "description": "Project name.",
    }
    out_fmt: dict[str, Any] = {
        "enum": ["text", "json"],
        "type": "string",
        "default": "text",
    }
    nullable_str: dict[str, Any] = {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "default": None,
    }
    nullable_obj: dict[str, Any] = {
        "anyOf": [
            {"type": "object", "additionalProperties": True},
            {"type": "null"},
        ],
        "default": None,
    }
    return [
        McpToolSpec(
            name="bm_read",
            description="Read a Basic Memory note by path, permalink or title.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "identifier": {"type": "string", "minLength": 1},
                    "section": nullable_str,
                    "include_frontmatter": {"type": "boolean", "default": True},
                    "include_content": {"type": "boolean", "default": True},
                    "output_format": out_fmt,
                    "project": proj_prop,
                },
                "required": ["identifier", "project"],
            },
        ),
        McpToolSpec(
            name="bm_write",
            description="Create or replace a Basic Memory note.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "content": {"type": "string"},
                    "identifier": nullable_str,
                    "title": nullable_str,
                    "directory": nullable_str,
                    "note_type": {"type": "string", "default": "note"},
                    "tags": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "string"},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                    "metadata": nullable_obj,
                    "overwrite": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": None,
                    },
                    "expected_checksum": nullable_str,
                    "output_format": out_fmt,
                    "project": proj_prop,
                },
                "required": ["content", "project"],
            },
        ),
        McpToolSpec(
            name="bm_edit",
            description="Edit part of an existing Basic Memory note.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "identifier": {"type": "string", "minLength": 1},
                    "command": {
                        "type": "string",
                        "enum": [
                            "append",
                            "prepend",
                            "find_replace",
                            "replace_section",
                            "insert_before_section",
                            "insert_after_section",
                            "set_metadata",
                        ],
                    },
                    "content": nullable_str,
                    "section": nullable_str,
                    "find_text": nullable_str,
                    "expected_replacements": {
                        "type": "integer",
                        "default": 1,
                        "minimum": 1,
                    },
                    "replace_subsections": {
                        "type": "boolean",
                        "default": True,
                    },
                    "metadata": nullable_obj,
                    "expected_checksum": nullable_str,
                    "output_format": out_fmt,
                    "project": proj_prop,
                },
                "required": ["identifier", "command", "project"],
            },
        ),
        McpToolSpec(
            name="bm_list",
            description="List one folder of a Basic Memory project.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "default": "/"},
                    "glob": nullable_str,
                    "sort": nullable_str,
                    "page": {"type": "integer", "default": 1},
                    "page_size": {"type": "integer", "default": 50},
                    "output_format": out_fmt,
                    "project": proj_prop,
                },
                "required": ["project"],
            },
        ),
        McpToolSpec(
            name="bm_find",
            description="Find notes recursively by glob or frontmatter.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "default": "/"},
                    "name": nullable_str,
                    "filters": nullable_obj,
                    "fields": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                    "depth": {"type": "integer", "default": 10},
                    "page": {"type": "integer", "default": 1},
                    "page_size": {"type": "integer", "default": 50},
                    "output_format": out_fmt,
                    "project": proj_prop,
                },
                "required": ["project"],
            },
        ),
        McpToolSpec(
            name="bm_search",
            description="Search notes by text, semantics, tags, or type.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "query": nullable_str,
                    "mode": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": [
                                    "hybrid",
                                    "text",
                                    "semantic",
                                    "title",
                                    "permalink",
                                ],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                    "filters": nullable_obj,
                    "note_types": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                    "path": nullable_str,
                    "compact": {"type": "boolean", "default": False},
                    "min_similarity": {
                        "anyOf": [{"type": "number"}, {"type": "null"}],
                        "default": None,
                    },
                    "projects": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                    "all_projects": {"type": "boolean", "default": False},
                    "page": {"type": "integer", "default": 1},
                    "page_size": {"type": "integer", "default": 10},
                    "output_format": out_fmt,
                    "project": nullable_str,
                },
            },
        ),
        McpToolSpec(
            name="bm_context",
            description="Follow the knowledge graph from a note.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "identifier": {"type": "string", "minLength": 1},
                    "depth": {"type": "integer", "default": 1},
                    "max_related": {"type": "integer", "default": 10},
                    "compact": {"type": "boolean", "default": False},
                    "output_format": {
                        "enum": ["text", "json"],
                        "type": "string",
                        "default": "json",
                    },
                    "project": proj_prop,
                },
                "required": ["identifier", "project"],
            },
        ),
        McpToolSpec(
            name="bm_delete",
            description="Delete a Basic Memory note or directory.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "identifier": nullable_str,
                    "path": nullable_str,
                    "recursive": {"type": "boolean", "default": False},
                    "output_format": out_fmt,
                    "project": proj_prop,
                },
                "required": ["project"],
            },
        ),
    ]


def _split_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Splits YAML frontmatter and Markdown body from a note string."""
    if raw.startswith("---\n") or raw.startswith("---\r\n"):
        lines = raw.splitlines(keepends=True)
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                fm_text = "".join(lines[1:idx])
                body = "".join(lines[idx + 1 :]).lstrip("\r\n")
                parsed = yaml.safe_load(fm_text)
                if isinstance(parsed, dict):
                    return parsed, body
                return {}, body
    return {}, raw


def _render_note(frontmatter: dict[str, Any], body: str) -> str:
    """Serialises YAML frontmatter and Markdown body into a note string."""
    if not frontmatter:
        return body
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()
    cleaned_body = body.lstrip("\r\n")
    return f"---\n{fm_yaml}\n---\n\n{cleaned_body}"


def _make_permalink(project_name: str, rel_path: str) -> str:
    stem = re.sub(r"\.md$", "", rel_path, flags=re.IGNORECASE)
    slug_parts = [
        re.sub(r"[^a-z0-9]+", "-", part.lower()).strip("-")
        for part in stem.split("/")
        if part
    ]
    return "/".join([project_name, *slug_parts])


def _checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _matches_filter(frontmatter: dict[str, Any], filters: dict[str, Any]) -> bool:
    for key, condition in filters.items():
        value = frontmatter.get(key)
        if isinstance(condition, dict):
            if "$in" in condition:
                allowed = condition["$in"]
                if isinstance(value, list):
                    if not any(v in allowed for v in value):
                        return False
                elif value not in allowed:
                    return False
            if "$contains" in condition:
                needle = condition["$contains"]
                if not isinstance(value, list) or needle not in value:
                    return False
            if "$exists" in condition:
                if bool(condition["$exists"]) != (key in frontmatter):
                    return False
        elif isinstance(condition, list):
            if not isinstance(value, list):
                return False
            if not all(item in value for item in condition):
                return False
        elif condition is None:
            if value is not None:
                return False
        else:
            if value != condition:
                return False
    return True


def _tokenise(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower())}


class FakeMemoryBackend:
    """
    Filesystem-backed Basic Memory 1.1 test double for offline unit tests.

    Writes real Markdown files under ``vault_dir``, bootstraps
    ``.basic-memory/config.json`` and ``.bmignore``, enforces ``VaultLock``,
    and implements the ``bm_*`` MCP tool surface without spawning a subprocess.
    """

    def __init__(
        self,
        vault_dir: pathlib.Path,
        *,
        project_name: str = PROJECT_NAME,
        semantic_search: bool = True,
        book_slug: str = "",
        synonym_groups: list[set[str]] | None = None,
    ) -> None:
        self.vault_dir = pathlib.Path(vault_dir).resolve()
        self.project_name = project_name
        self._semantic_search = semantic_search
        self._synonym_groups = synonym_groups or []
        self._config_dir = self.vault_dir / CONFIG_DIR_NAME
        self._lock = VaultLock(self._config_dir, book_slug=book_slug)
        self._tools = _fake_tool_specs()
        self._closed = True

    def start(self) -> FakeMemoryBackend:
        """Bootstraps config and acquires the vault lock."""
        if not self._closed:
            return self
        self._config_dir = bootstrap_vault_config(
            self.vault_dir,
            project_name=self.project_name,
            semantic_search=self._semantic_search,
        )
        self._lock.acquire()
        self._closed = False
        return self

    def close(self) -> None:
        """Releases the vault lock."""
        if self._closed:
            return
        self._closed = True
        self._lock.release()

    def __enter__(self) -> FakeMemoryBackend:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def list_tools(self) -> list[McpToolSpec]:
        return list(self._tools)

    def _iter_md_files(self, base: pathlib.Path | None = None) -> list[pathlib.Path]:
        root = base or self.vault_dir
        if not root.exists():
            return []
        files: list[pathlib.Path] = []
        for path in sorted(root.rglob("*.md")):
            rel = path.relative_to(self.vault_dir)
            if any(part.startswith(".") for part in rel.parts):
                continue
            files.append(path)
        return files

    def _safe_rel(self, rel_path: str) -> pathlib.Path:
        cleaned = rel_path.strip().lstrip("/")
        if cleaned.startswith(f"{self.project_name}/"):
            cleaned = cleaned[len(self.project_name) + 1 :]
        target = (self.vault_dir / cleaned).resolve()
        try:
            target.relative_to(self.vault_dir)
        except ValueError as exc:
            raise ValueError(
                f"Path '{rel_path}' escapes vault root '{self.vault_dir}'."
            ) from exc
        return target

    def _resolve_identifier(self, identifier: str) -> pathlib.Path | None:
        raw = identifier.strip()
        if raw.startswith("memory://"):
            raw = raw[len("memory://") :]
        if raw.startswith(f"{self.project_name}/"):
            raw = raw[len(self.project_name) + 1 :]
        raw = raw.lstrip("/")

        candidates = [raw]
        if not raw.lower().endswith(".md"):
            candidates.append(f"{raw}.md")
        for cand in candidates:
            try:
                p = self._safe_rel(cand)
            except ValueError:
                continue
            if p.is_file():
                return p

        lowered = raw.lower()
        for f in self._iter_md_files():
            rel = f.relative_to(self.vault_dir).as_posix()
            perm = _make_permalink(self.project_name, rel)
            if lowered in (
                rel.lower(),
                f.stem.lower(),
                perm.lower(),
                perm.removeprefix(f"{self.project_name}/").lower(),
            ):
                return f
            fm, _ = _split_frontmatter(f.read_text(encoding="utf-8"))
            title = str(fm.get("title", "")).strip().lower()
            if title and title == lowered:
                return f
        return None

    def _handle_write(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        content = str(args.get("content", ""))
        identifier = args.get("identifier")
        title = args.get("title")
        directory = args.get("directory")
        overwrite = bool(args.get("overwrite"))
        output_format = str(args.get("output_format") or "text")

        if identifier:
            rel = str(identifier).strip().lstrip("/")
            if not rel.lower().endswith(".md"):
                rel += ".md"
        elif title:
            folder = str(directory or "").strip().strip("/")
            filename = f"{str(title).strip()}.md"
            rel = f"{folder}/{filename}" if folder else filename
        else:
            return ToolCallOutcome(
                text="Error: provide 'identifier' or 'title'.", is_error=True
            )

        try:
            target = self._safe_rel(rel)
        except ValueError as exc:
            return ToolCallOutcome(text=f"Error: {exc}", is_error=True)

        existed = target.exists()
        if existed and not overwrite:
            return ToolCallOutcome(
                text=(
                    f"ALREADY_EXISTS: Note '{rel}' already exists. "
                    "Use bm_edit or pass overwrite=true."
                ),
                is_error=True,
            )

        existing_fm: dict[str, Any] = {}
        if existed:
            existing_fm, _ = _split_frontmatter(target.read_text(encoding="utf-8"))

        new_fm, body = _split_frontmatter(content)
        merged_fm = {**existing_fm, **new_fm}
        if title and "title" not in merged_fm:
            merged_fm["title"] = str(title).strip()
        if "title" not in merged_fm:
            merged_fm["title"] = target.stem
        note_type = args.get("note_type")
        if note_type and "type" not in merged_fm:
            merged_fm["type"] = str(note_type)
        tags_arg = args.get("tags")
        if tags_arg is not None and "tags" not in new_fm:
            if isinstance(tags_arg, str):
                merged_fm["tags"] = [
                    t.strip() for t in tags_arg.split(",") if t.strip()
                ]
            elif isinstance(tags_arg, list):
                merged_fm["tags"] = [str(t) for t in tags_arg]
        metadata_arg = args.get("metadata")
        if isinstance(metadata_arg, Mapping):
            merged_fm.update(metadata_arg)

        rel_posix = target.relative_to(self.vault_dir).as_posix()
        permalink = _make_permalink(self.project_name, rel_posix)
        merged_fm.setdefault("permalink", permalink)

        rendered = _render_note(merged_fm, body)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")

        action = "updated" if existed else "created"
        payload = {
            "action": action,
            "title": merged_fm["title"],
            "permalink": permalink,
            "file_path": rel_posix,
            "checksum": _checksum(rendered),
            "similar_notes": [],
        }
        if output_format == "json":
            return ToolCallOutcome(text=json.dumps(payload))
        return ToolCallOutcome(
            text=f"{action.title()} note '{merged_fm['title']}' at {rel_posix}."
        )

    def _handle_read(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        identifier = str(args.get("identifier", ""))
        output_format = str(args.get("output_format") or "text")
        include_fm = bool(args.get("include_frontmatter", True))
        include_content = bool(args.get("include_content", True))

        target = self._resolve_identifier(identifier)
        if target is None:
            return ToolCallOutcome(
                text=f"NOT_FOUND: No note matches '{identifier}'.",
                is_error=False,
            )

        raw = target.read_text(encoding="utf-8")
        fm, body = _split_frontmatter(raw)
        rel_posix = target.relative_to(self.vault_dir).as_posix()
        permalink = str(
            fm.get("permalink") or _make_permalink(self.project_name, rel_posix)
        )
        title = str(fm.get("title") or target.stem)
        text_out = raw if include_fm else body

        if output_format == "json":
            payload: dict[str, Any] = {
                "title": title,
                "permalink": permalink,
                "file_path": rel_posix,
                "frontmatter": fm,
                "checksum": _checksum(raw),
            }
            if include_content:
                payload["content"] = text_out
            return ToolCallOutcome(text=json.dumps(payload))
        return ToolCallOutcome(text=text_out if include_content else rel_posix)

    def _handle_edit(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        identifier = str(args.get("identifier", ""))
        command = str(args.get("command", ""))
        content = args.get("content")
        section = args.get("section")
        find_text = args.get("find_text")
        metadata = args.get("metadata")
        output_format = str(args.get("output_format") or "text")

        target = self._resolve_identifier(identifier)
        if target is None:
            return ToolCallOutcome(
                text=f"NOT_FOUND: No note matches '{identifier}'.",
                is_error=True,
            )

        raw = target.read_text(encoding="utf-8")
        fm, body = _split_frontmatter(raw)
        if isinstance(metadata, Mapping):
            fm.update(metadata)

        content_str = str(content) if content is not None else ""
        if command == "append":
            body = body.rstrip() + "\n" + content_str + "\n"
        elif command == "prepend":
            body = content_str + "\n" + body.lstrip()
        elif command == "find_replace":
            needle = str(find_text or "")
            if not needle or needle not in body:
                return ToolCallOutcome(
                    text=f"Error: find_text not found in '{identifier}'.",
                    is_error=True,
                )
            body = body.replace(needle, content_str)
        elif command in (
            "replace_section",
            "insert_after_section",
            "insert_before_section",
        ):
            heading = str(section or "").strip().lstrip("#").strip()
            pattern = re.compile(
                rf"^(#{{1,6}}\s+{re.escape(heading)}\s*)$",
                re.MULTILINE | re.IGNORECASE,
            )
            match = pattern.search(body)
            if not match:
                if command == "insert_after_section":
                    body = body.rstrip() + f"\n\n## {heading}\n{content_str}\n"
                else:
                    return ToolCallOutcome(
                        text=f"Error: section '{heading}' not found.",
                        is_error=True,
                    )
            else:
                heading_line = match.group(1)
                level = len(heading_line) - len(heading_line.lstrip("#"))
                next_heading = re.search(
                    rf"^#{{1,{level}}}\s+",
                    body[match.end() :],
                    re.MULTILINE,
                )
                sec_end = (
                    match.end() + next_heading.start() if next_heading else len(body)
                )
                if command == "replace_section":
                    body = (
                        body[: match.end()]
                        + "\n"
                        + content_str.strip()
                        + "\n\n"
                        + body[sec_end:].lstrip("\n")
                    )
                elif command == "insert_after_section":
                    body = (
                        body[: match.end()]
                        + "\n"
                        + content_str.strip()
                        + "\n"
                        + body[match.end() :].lstrip("\n")
                    )
                else:
                    body = (
                        body[: match.start()].rstrip("\n")
                        + "\n\n"
                        + content_str.strip()
                        + "\n\n"
                        + body[match.start() :]
                    )
        elif command == "set_metadata":
            pass
        else:
            return ToolCallOutcome(
                text=f"Error: unknown edit command '{command}'.",
                is_error=True,
            )

        rendered = _render_note(fm, body)
        target.write_text(rendered, encoding="utf-8")
        rel_posix = target.relative_to(self.vault_dir).as_posix()
        payload = {
            "action": "edited",
            "title": str(fm.get("title") or target.stem),
            "permalink": str(
                fm.get("permalink") or _make_permalink(self.project_name, rel_posix)
            ),
            "file_path": rel_posix,
            "checksum": _checksum(rendered),
            "command": command,
        }
        if output_format == "json":
            return ToolCallOutcome(text=json.dumps(payload))
        return ToolCallOutcome(text=f"Edited note '{rel_posix}' ({command}).")

    def _handle_list(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        path_arg = str(args.get("path") or "/").strip().strip("/")
        glob_pat = args.get("glob")
        output_format = str(args.get("output_format") or "text")

        folder = self._safe_rel(path_arg) if path_arg else self.vault_dir
        nodes: list[dict[str, Any]] = []
        if folder.is_dir():
            for child in sorted(folder.iterdir()):
                if child.name.startswith("."):
                    continue
                if child.is_dir():
                    rel = child.relative_to(self.vault_dir).as_posix()
                    nodes.append(
                        {
                            "name": child.name,
                            "file_path": None,
                            "directory_path": f"/{rel}",
                            "type": "directory",
                            "title": None,
                        }
                    )
                elif child.is_file():
                    if glob_pat and not fnmatch.fnmatch(child.name, str(glob_pat)):
                        continue
                    rel = child.relative_to(self.vault_dir).as_posix()
                    fm: dict[str, Any] = {}
                    if child.suffix.lower() == ".md":
                        fm, _ = _split_frontmatter(child.read_text(encoding="utf-8"))
                    nodes.append(
                        {
                            "name": child.name,
                            "file_path": rel,
                            "directory_path": f"/{rel}",
                            "type": "file",
                            "title": str(fm.get("title") or child.stem),
                            "permalink": _make_permalink(self.project_name, rel),
                            "note_type": fm.get("type"),
                        }
                    )

        payload = {
            "nodes": nodes,
            "page": 1,
            "page_size": len(nodes) or 10,
            "total": len(nodes),
            "has_more": False,
        }
        if output_format == "json":
            return ToolCallOutcome(text=json.dumps(payload))
        if not nodes:
            return ToolCallOutcome(text=f"No files in '/{path_arg}'.")
        lines = [
            f"- {n['name']}/" if n["type"] == "directory" else f"- {n['file_path']}"
            for n in nodes
        ]
        return ToolCallOutcome(text="\n".join(lines))

    def _handle_find(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        path_arg = str(args.get("path") or "/").strip().strip("/")
        name_glob = args.get("name")
        filters = args.get("filters")
        output_format = str(args.get("output_format") or "text")

        folder = self._safe_rel(path_arg) if path_arg else self.vault_dir
        nodes: list[dict[str, Any]] = []
        for f in self._iter_md_files(folder):
            if name_glob and not fnmatch.fnmatch(f.name, str(name_glob)):
                continue
            fm, _ = _split_frontmatter(f.read_text(encoding="utf-8"))
            if isinstance(filters, dict) and not _matches_filter(fm, filters):
                continue
            rel = f.relative_to(self.vault_dir).as_posix()
            nodes.append(
                {
                    "name": f.name,
                    "file_path": rel,
                    "directory_path": f"/{rel}",
                    "type": "file",
                    "title": str(fm.get("title") or f.stem),
                    "permalink": str(
                        fm.get("permalink") or _make_permalink(self.project_name, rel)
                    ),
                    "note_type": fm.get("type"),
                    "frontmatter": fm,
                }
            )

        payload = {
            "nodes": nodes,
            "page": 1,
            "page_size": max(len(nodes), 10),
            "total": len(nodes),
            "has_more": False,
        }
        if output_format == "json":
            return ToolCallOutcome(text=json.dumps(payload))
        if not nodes:
            return ToolCallOutcome(text=f"No files under '/{path_arg}'.")
        return ToolCallOutcome(
            text="\n".join(f"- {n['file_path']} ({n['title']})" for n in nodes)
        )

    def _expand_tokens(self, tokens: set[str]) -> set[str]:
        expanded = set(tokens)
        if not self._semantic_search:
            return expanded
        for group in self._synonym_groups:
            if expanded & group:
                expanded |= group
        return expanded

    def _handle_search(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        query = str(args.get("query") or "").strip()
        path_arg = str(args.get("path") or "").strip().strip("/")
        note_types = args.get("note_types")
        filters = args.get("filters")
        page_size = int(args.get("page_size") or 10)
        output_format = str(args.get("output_format") or "text")

        folder = self._safe_rel(path_arg) if path_arg else self.vault_dir
        q_tokens = self._expand_tokens(_tokenise(query))

        scored: list[tuple[float, dict[str, Any]]] = []
        for f in self._iter_md_files(folder):
            raw = f.read_text(encoding="utf-8")
            fm, body = _split_frontmatter(raw)
            if note_types and fm.get("type") not in note_types:
                continue
            if isinstance(filters, dict) and not _matches_filter(fm, filters):
                continue

            title = str(fm.get("title") or f.stem)
            aliases = fm.get("aliases") or []
            tags = fm.get("tags") or []
            searchable = " ".join(
                [
                    title,
                    " ".join(str(a) for a in aliases),
                    " ".join(str(t) for t in tags),
                    str(fm.get("summary", "")),
                    body,
                ]
            )
            if query:
                doc_tokens = self._expand_tokens(_tokenise(searchable))
                overlap = len(q_tokens & doc_tokens)
                if overlap == 0:
                    continue
                score = overlap / max(len(q_tokens), 1)
                if query.lower() in title.lower():
                    score = min(1.0, score + 0.35)
            else:
                score = 1.0

            rel = f.relative_to(self.vault_dir).as_posix()
            perm = str(fm.get("permalink") or _make_permalink(self.project_name, rel))
            scored.append(
                (
                    score,
                    {
                        "title": title,
                        "type": "entity",
                        "score": round(score, 4),
                        "permalink": perm,
                        "content": body.strip(),
                        "file_path": rel,
                        "metadata": {"note_type": fm.get("type")},
                    },
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        results = [item[1] for item in scored[:page_size]]
        payload = {
            "results": results,
            "current_page": 1,
            "page_size": page_size,
            "total": len(scored),
            "has_more": len(scored) > page_size,
        }
        if output_format == "json":
            return ToolCallOutcome(text=json.dumps(payload))
        if not results:
            return ToolCallOutcome(text="No matching notes found.")
        return ToolCallOutcome(
            text="\n".join(
                f"- {r['file_path']} ({r['title']}, score={r['score']})"
                for r in results
            )
        )

    def _handle_context(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        identifier = str(args.get("identifier", ""))
        depth = max(1, min(int(args.get("depth") or 1), 5))
        output_format = str(args.get("output_format") or "json")

        target = self._resolve_identifier(identifier)
        if target is None:
            payload: dict[str, Any] = {"results": [], "metadata": {}}
            return ToolCallOutcome(
                text=json.dumps(payload)
                if output_format == "json"
                else f"NOT_FOUND: {identifier}"
            )

        def _extract_note(
            path: pathlib.Path,
        ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
            raw = path.read_text(encoding="utf-8")
            fm, body = _split_frontmatter(raw)
            rel = path.relative_to(self.vault_dir).as_posix()
            obs = []
            for m in re.finditer(r"^\s*-\s*\[([^\]]+)\]\s*(.+)$", body, re.M):
                obs.append({"category": m.group(1), "content": m.group(2)})
            links = re.findall(r"\[\[([^\]]+)\]\]", body)
            primary = {
                "title": str(fm.get("title") or path.stem),
                "file_path": rel,
                "permalink": str(
                    fm.get("permalink") or _make_permalink(self.project_name, rel)
                ),
                "content": body.strip(),
            }
            return primary, obs, links

        primary, observations, links = _extract_note(target)
        visited = {target}
        frontier = list(links)
        related: list[dict[str, Any]] = []
        for _hop in range(depth):
            next_frontier: list[str] = []
            for link_target in frontier:
                resolved = self._resolve_identifier(link_target)
                if resolved is None or resolved in visited:
                    continue
                visited.add(resolved)
                rel_primary, _, rel_links = _extract_note(resolved)
                related.append(rel_primary)
                next_frontier.extend(rel_links)
            frontier = next_frontier

        payload = {
            "results": [
                {
                    "primary_result": primary,
                    "observations": observations,
                    "related_results": related,
                }
            ],
            "metadata": {
                "depth": depth,
                "primary_count": 1,
                "related_count": len(related),
            },
        }
        if output_format == "json":
            return ToolCallOutcome(text=json.dumps(payload))
        lines = [f"# {primary['title']} ({primary['file_path']})", primary["content"]]
        for rel_item in related:
            lines.append(f"\n## Related: {rel_item['title']} ({rel_item['file_path']})")
        return ToolCallOutcome(text="\n".join(lines))

    def _handle_delete(self, args: Mapping[str, Any]) -> ToolCallOutcome:
        identifier = args.get("identifier")
        path_arg = args.get("path")
        recursive = bool(args.get("recursive", False))
        output_format = str(args.get("output_format") or "text")

        if identifier:
            target = self._resolve_identifier(str(identifier))
            if target is None:
                return ToolCallOutcome(text=f"NOT_FOUND: {identifier}", is_error=True)
            rel = target.relative_to(self.vault_dir).as_posix()
            target.unlink()
            return ToolCallOutcome(
                text=json.dumps({"action": "deleted", "file_path": rel})
                if output_format == "json"
                else f"Deleted '{rel}'."
            )
        if path_arg:
            folder = self._safe_rel(str(path_arg))
            if not folder.is_dir():
                return ToolCallOutcome(text=f"NOT_FOUND: {path_arg}", is_error=True)
            if not recursive:
                return ToolCallOutcome(
                    text="Error: recursive=true required to delete directory.",
                    is_error=True,
                )
            shutil.rmtree(folder)
            return ToolCallOutcome(text=f"Deleted directory '{path_arg}'.")
        return ToolCallOutcome(
            text="Error: provide 'identifier' or 'path'.", is_error=True
        )

    def call_tool_sync(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolCallOutcome:
        if self._closed:
            raise RuntimeError("FakeMemoryBackend is closed.")
        handlers = {
            "bm_write": self._handle_write,
            "bm_read": self._handle_read,
            "bm_edit": self._handle_edit,
            "bm_list": self._handle_list,
            "bm_find": self._handle_find,
            "bm_search": self._handle_search,
            "bm_context": self._handle_context,
            "bm_delete": self._handle_delete,
        }
        handler = handlers.get(name)
        if handler is None:
            return ToolCallOutcome(text=f"Error: unknown tool '{name}'.", is_error=True)
        return handler(arguments)

    async def call_tool_async(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolCallOutcome:
        return self.call_tool_sync(name, arguments)
