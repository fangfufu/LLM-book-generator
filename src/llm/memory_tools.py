"""
MCP-to-Tau ``AgentTool`` adapter for Basic Memory.

Dynamically wraps an explicit allow-list of Basic Memory 1.0+ ``bm_*`` MCP
tools into ``tau_agent.AgentTool`` instances with:

- Automatic ``project`` injection (hidden from the LLM JSON schema so the
  agent stays strictly confined to the vault's ``universe`` project).
- Local-model JSON-schema normalisation (flattening Pydantic ``anyOf`` unions
  with ``null`` and stripping unsupported ``$schema``/``$defs`` metadata).
- Temporal Firewall enforcement for Writer and Critic agents
  (``hide_director_notes`` blocks ``books/*/overview/*``; ``future_book_slugs``
  blocks later-era books and strips ``#book-<future_slug>`` observations).
- Cross-book archive protection and internal book-lifecycle file protection on
  ``bm_write`` and ``bm_edit``.
- Layer 2 semantic Create Gate on ``bm_write`` and Layer 3
  ``merge_memory_notes``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import pathlib
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

from tau_agent.messages import TextContent
from tau_agent.tools import AgentTool, AgentToolResult, ToolExecutionMode
from tau_agent.types import JSONValue

from src.llm.provider import get_bm_tool_output_char_cap
from src.memory.backend import McpToolSpec
from src.memory.book_memory import (
    TAXONOMY_PATH,
    extract_note_summary,
    render_markdown_note,
    split_frontmatter,
)

if TYPE_CHECKING:
    from src.memory.book_memory import BookMemoryStore

MemoryToolCore = Callable[[Mapping[str, JSONValue]], Awaitable[AgentToolResult]]

READ_TOOL_NAMES: tuple[str, ...] = (
    "bm_list",
    "bm_find",
    "bm_search",
    "bm_read",
    "bm_context",
)

HIDDEN_MCP_PARAMS: frozenset[str] = frozenset(
    {
        "project",
        "projects",
        "all_projects",
        "destination_project",
    }
)

_TOOL_LABELS: dict[str, str] = {
    "bm_list": "List Memory Folder",
    "bm_find": "Find Memory Notes",
    "bm_search": "Search Memory Notes",
    "bm_read": "Read Memory Note",
    "bm_context": "Build Memory Graph Context",
    "bm_write": "Write Memory Note",
    "bm_edit": "Edit Memory Note",
}


def _text_result(text: str) -> AgentToolResult:
    """Wraps plain text into an ``AgentToolResult``."""
    return AgentToolResult(content=[TextContent(text=text)])


def _error_result(message: str) -> AgentToolResult:
    """Returns a non-throwing tool error message."""
    logging.warning("Basic Memory tool error: %s", message)
    return _text_result(f"Error: {message}")


def _require_str(arguments: Mapping[str, JSONValue], key: str) -> str | None:
    value = arguments.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _truncate_output(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    kept = text[:max_chars].rstrip()
    return (
        f"{kept}\n\n[Truncated at {max_chars} chars of {len(text)}. "
        "Use section, line, or page slicing parameters if you need more.]"
    )


def _clean_vault_path(raw: str, project_name: str) -> str:
    cleaned = str(raw or "").strip()
    if cleaned.startswith("memory://"):
        cleaned = cleaned[len("memory://") :]
    cleaned = cleaned.lstrip("/")
    if cleaned.startswith(f"{project_name}/"):
        cleaned = cleaned[len(project_name) + 1 :]
    return cleaned.lstrip("/")


def _is_director_only_path(rel_path: str) -> bool:
    lowered = rel_path.lower().strip("/")
    return bool(re.match(r"^books/[^/]+/overview(?:/|$)", lowered))


def _is_future_book_path(rel_path: str, future_slugs: tuple[str, ...]) -> bool:
    lowered = rel_path.lower().strip("/")
    for slug in future_slugs:
        slug_l = slug.lower().strip("/")
        if not slug_l:
            continue
        if lowered == f"books/{slug_l}" or lowered.startswith(f"books/{slug_l}/"):
            return True
    return False


def _firewall_block_reason(
    rel_path: str,
    *,
    hide_director_notes: bool,
    future_slugs: tuple[str, ...],
) -> str | None:
    if hide_director_notes and _is_director_only_path(rel_path):
        return (
            f"Access denied by Temporal Firewall for '{rel_path}': "
            "Director-only planning documents under books/*/overview/ are "
            "blocked during writing and critique."
        )
    if future_slugs and _is_future_book_path(rel_path, future_slugs):
        return (
            f"Access denied by Temporal Firewall for '{rel_path}': "
            "chronologically later books in this shared universe are hidden."
        )
    return None


def _strip_future_lines(text: str, future_slugs: tuple[str, ...]) -> str:
    """Removes lines tagged with ``#book-<future_slug>`` or future links."""
    if not text or not future_slugs:
        return text
    slug_patterns = [
        re.compile(rf"#book-{re.escape(s)}\b", re.IGNORECASE) for s in future_slugs if s
    ]
    path_patterns = [
        re.compile(rf"\bbooks/{re.escape(s)}/", re.IGNORECASE)
        for s in future_slugs
        if s
    ]
    kept_lines: list[str] = []
    for line in text.splitlines():
        if any(p.search(line) for p in slug_patterns) or any(
            p.search(line) for p in path_patterns
        ):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def _strip_future_from_note_content(
    raw_content: str,
    future_slugs: tuple[str, ...],
    *,
    include_frontmatter: bool = True,
) -> str:
    if not future_slugs:
        return raw_content
    fm, body = split_frontmatter(raw_content)
    cleaned_body = _strip_future_lines(body, future_slugs)
    if not include_frontmatter or not fm:
        return cleaned_body
    future_tags = {f"book-{s.lower()}" for s in future_slugs if s}
    if isinstance(fm.get("tags"), list):
        fm = dict(fm)
        fm["tags"] = [
            t for t in fm["tags"] if str(t).strip().lower() not in future_tags
        ]
    return render_markdown_note(fm, cleaned_body)


def _simplify_schema_node(node: Any, defs: Mapping[str, Any]) -> Any:
    """Flattens Pydantic ``anyOf``/``$ref`` schema nodes for local models."""
    if not isinstance(node, Mapping):
        return copy.deepcopy(node)

    if "$ref" in node and isinstance(node["$ref"], str):
        ref_name = node["$ref"].rsplit("/", 1)[-1]
        if ref_name in defs:
            resolved = _simplify_schema_node(defs[ref_name], defs)
            if isinstance(resolved, dict) and "description" in node:
                resolved.setdefault("description", node["description"])
            return resolved

    for union_key in ("anyOf", "oneOf"):
        branches = node.get(union_key)
        if isinstance(branches, list):
            non_null = [
                b
                for b in branches
                if not (isinstance(b, Mapping) and b.get("type") == "null")
            ]
            if non_null:
                preferred = next(
                    (
                        b
                        for b in non_null
                        if isinstance(b, Mapping) and b.get("type") == "array"
                    ),
                    non_null[0],
                )
                merged = _simplify_schema_node(preferred, defs)
                if isinstance(merged, dict):
                    if "description" in node and "description" not in merged:
                        merged["description"] = node["description"]
                    if node.get("default") is not None:
                        merged.setdefault("default", node["default"])
                return merged

    out: dict[str, Any] = {}
    for key, val in node.items():
        if key in ("$schema", "$defs", "definitions", "additionalProperties"):
            continue
        if key == "properties" and isinstance(val, Mapping):
            out["properties"] = {
                prop_name: _simplify_schema_node(prop_val, defs)
                for prop_name, prop_val in val.items()
            }
        elif key == "items":
            out["items"] = _simplify_schema_node(val, defs)
        elif key == "default" and val is None:
            continue
        else:
            out[key] = copy.deepcopy(val)
    return out


def normalise_tool_schema(
    raw_schema: Mapping[str, Any],
    *,
    extra_properties: Mapping[str, Any] | None = None,
) -> dict[str, JSONValue]:
    """
    Normalises a Basic Memory MCP JSON schema for Tau and local OpenAI-
    compatible servers, stripping hidden project-scoping parameters.
    """
    defs = raw_schema.get("$defs")
    if not isinstance(defs, Mapping):
        defs = raw_schema.get("definitions")
    defs_map = defs if isinstance(defs, Mapping) else {}

    cleaned = _simplify_schema_node(raw_schema, defs_map)
    if not isinstance(cleaned, dict):
        cleaned = {"type": "object", "properties": {}}

    props = cleaned.get("properties")
    if not isinstance(props, dict):
        props = {}
    filtered_props = {k: v for k, v in props.items() if k not in HIDDEN_MCP_PARAMS}
    if extra_properties:
        filtered_props.update(copy.deepcopy(dict(extra_properties)))
    cleaned["properties"] = filtered_props

    required = cleaned.get("required")
    if isinstance(required, list):
        filtered_req = [r for r in required if r not in HIDDEN_MCP_PARAMS]
        if filtered_req:
            cleaned["required"] = filtered_req
        else:
            cleaned.pop("required", None)

    cleaned.setdefault("type", "object")
    return cleaned


def _make_memory_tool(
    name: str,
    label: str,
    description: str,
    parameters: dict[str, JSONValue],
    core: MemoryToolCore,
    execution_mode: ToolExecutionMode = "parallel",
) -> AgentTool:
    """Builds an ``AgentTool`` with debug logging around ``core``."""

    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: Any = None,
        on_update: Any = None,
    ) -> AgentToolResult:
        logging.debug(
            "Invoking Basic Memory tool '%s' (call_id=%s, cancellation=%s, "
            "updates=%s).",
            name,
            tool_call_id,
            "enabled" if signal is not None else "disabled",
            "enabled" if on_update is not None else "disabled",
        )
        return await core(arguments)

    return AgentTool(
        name=name,
        label=label,
        description=description,
        parameters=parameters,
        execute_fn=execute,
        execution_mode=execution_mode,
    )


def _spec_map(store: BookMemoryStore) -> dict[str, McpToolSpec]:
    return {spec.name: spec for spec in store.backend.list_tools()}


def _clean_mcp_arguments(
    arguments: Mapping[str, JSONValue],
    project_name: str,
    *,
    drop_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in arguments.items():
        if key in HIDDEN_MCP_PARAMS or key in drop_keys or value is None:
            continue
        cleaned[key] = value
    cleaned["project"] = project_name
    return cleaned


def _resolve_target_write_path(arguments: Mapping[str, Any]) -> str:
    identifier = str(arguments.get("identifier") or "").strip().lstrip("/")
    if identifier:
        return identifier if identifier.lower().endswith(".md") else f"{identifier}.md"
    title = str(arguments.get("title") or "").strip()
    directory = str(arguments.get("directory") or "").strip().strip("/")
    if title:
        return f"{directory}/{title}.md" if directory else f"{title}.md"
    return ""


def _extract_proposed_title_and_excerpt(
    arguments: Mapping[str, Any], target_path: str
) -> tuple[str, str]:
    raw_content = str(arguments.get("content") or "")
    fm, body = split_frontmatter(raw_content)
    title = str(fm.get("title") or arguments.get("title") or "").strip()
    if not title:
        heading = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
        if heading:
            title = heading.group(1).strip()
    if not title and target_path:
        title = pathlib.Path(target_path).stem
    excerpt = extract_note_summary(fm, body)
    return title, excerpt


def _is_entry_filtered(
    store: BookMemoryStore,
    rel_path: str,
    *,
    hide_director_notes: bool,
    future_slugs: tuple[str, ...],
) -> bool:
    if _firewall_block_reason(
        rel_path,
        hide_director_notes=hide_director_notes,
        future_slugs=future_slugs,
    ):
        return True
    if future_slugs and store.is_future_only_note(rel_path, future_slugs):
        return True
    return False


def create_memory_read_tools(
    store: BookMemoryStore,
    *,
    hide_director_notes: bool = False,
    future_book_slugs: tuple[str, ...] | list[str] = (),
) -> list[AgentTool]:
    """
    Builds read-only Basic Memory ``AgentTool``s (``bm_list``, ``bm_find``,
    ``bm_search``, ``bm_read``, ``bm_context``) locked to the vault project.

    When ``hide_director_notes`` or ``future_book_slugs`` is set, enforces the
    Temporal Firewall across all five read tools.
    """
    specs = _spec_map(store)
    tools: list[AgentTool] = []
    project_name = store.backend.project_name
    future_slugs = tuple(str(s).strip() for s in future_book_slugs if str(s).strip())
    firewall_active = hide_director_notes or bool(future_slugs)
    output_cap = get_bm_tool_output_char_cap(store.config)

    async def _run_filtered_read(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        raw_id = str(arguments.get("identifier") or "")
        cleaned_id = _clean_vault_path(raw_id, project_name)
        block_msg = _firewall_block_reason(
            cleaned_id,
            hide_director_notes=hide_director_notes,
            future_slugs=future_slugs,
        )
        if block_msg:
            return _error_result(block_msg)

        requested_fmt = str(arguments.get("output_format") or "text")
        include_fm = bool(arguments.get("include_frontmatter", True))
        include_content = bool(arguments.get("include_content", True))

        payload = _clean_mcp_arguments(arguments, project_name)
        payload["output_format"] = "json"
        payload["include_frontmatter"] = True
        payload["include_content"] = True
        try:
            outcome = await store.backend.call_tool_async("bm_read", payload)
        except Exception as exc:
            return _error_result(f"Failed executing bm_read: {exc}")

        if outcome.is_error or outcome.text.startswith("NOT_FOUND"):
            return _text_result(outcome.text or "(empty result)")

        data = outcome.json_data()
        if not isinstance(data, dict):
            cleaned_text = _strip_future_lines(outcome.text, future_slugs)
            return _text_result(_truncate_output(cleaned_text, output_cap))

        file_path = _clean_vault_path(
            str(data.get("file_path") or cleaned_id), project_name
        )
        block_msg = _firewall_block_reason(
            file_path,
            hide_director_notes=hide_director_notes,
            future_slugs=future_slugs,
        )
        if block_msg:
            return _error_result(block_msg)

        raw_content = str(data.get("content") or "")
        fm = data.get("frontmatter")
        if future_slugs and store.is_future_only_note_content(
            file_path,
            fm if isinstance(fm, Mapping) else None,
            raw_content,
            future_slugs,
        ):
            return _error_result(
                f"Access denied by Temporal Firewall for '{file_path}': "
                "note belongs exclusively to a future-era book."
            )

        filtered_raw = _strip_future_from_note_content(
            raw_content, future_slugs, include_frontmatter=include_fm
        )
        if requested_fmt == "json":
            out_data = dict(data)
            if future_slugs and isinstance(out_data.get("frontmatter"), dict):
                f_tags = {f"book-{s.lower()}" for s in future_slugs if s}
                fm_copy = dict(out_data["frontmatter"])
                if isinstance(fm_copy.get("tags"), list):
                    fm_copy["tags"] = [
                        t
                        for t in fm_copy["tags"]
                        if str(t).strip().lower() not in f_tags
                    ]
                out_data["frontmatter"] = fm_copy
            if include_content:
                out_data["content"] = filtered_raw
            else:
                out_data.pop("content", None)
            return _text_result(_truncate_output(json.dumps(out_data), output_cap))

        text_out = filtered_raw if include_content else file_path
        return _text_result(_truncate_output(text_out, output_cap))

    async def _run_filtered_list(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        raw_path = _clean_vault_path(str(arguments.get("path") or "/"), project_name)
        block_msg = _firewall_block_reason(
            raw_path,
            hide_director_notes=hide_director_notes,
            future_slugs=future_slugs,
        )
        if block_msg:
            return _error_result(block_msg)

        requested_fmt = str(arguments.get("output_format") or "text")
        payload = _clean_mcp_arguments(arguments, project_name)
        payload["output_format"] = "json"
        try:
            outcome = await store.backend.call_tool_async("bm_list", payload)
        except Exception as exc:
            return _error_result(f"Failed executing bm_list: {exc}")

        data = outcome.json_data()
        if not isinstance(data, dict):
            return _text_result(_truncate_output(outcome.text, output_cap))

        kept_nodes: list[dict[str, Any]] = []
        for node in data.get("nodes", []) or []:
            if not isinstance(node, Mapping):
                continue
            if node.get("type") == "directory":
                dir_path = _clean_vault_path(
                    str(node.get("directory_path") or node.get("name") or ""),
                    project_name,
                )
                if _firewall_block_reason(
                    dir_path,
                    hide_director_notes=hide_director_notes,
                    future_slugs=future_slugs,
                ):
                    continue
                kept_nodes.append(dict(node))
            else:
                rel = _clean_vault_path(str(node.get("file_path") or ""), project_name)
                if rel and _is_entry_filtered(
                    store,
                    rel,
                    hide_director_notes=hide_director_notes,
                    future_slugs=future_slugs,
                ):
                    continue
                kept_nodes.append(dict(node))

        if requested_fmt == "json":
            out_data = dict(data)
            out_data["nodes"] = kept_nodes
            out_data["total"] = len(kept_nodes)
            return _text_result(_truncate_output(json.dumps(out_data), output_cap))
        if not kept_nodes:
            return _text_result(f"No files in '/{raw_path}'.")
        lines = [
            f"- {n['name']}/"
            if n.get("type") == "directory"
            else f"- {n.get('file_path')}"
            for n in kept_nodes
        ]
        return _text_result(_truncate_output("\n".join(lines), output_cap))

    async def _run_filtered_find(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        raw_path = _clean_vault_path(str(arguments.get("path") or "/"), project_name)
        block_msg = _firewall_block_reason(
            raw_path,
            hide_director_notes=hide_director_notes,
            future_slugs=future_slugs,
        )
        if block_msg:
            return _error_result(block_msg)

        requested_fmt = str(arguments.get("output_format") or "text")
        payload = _clean_mcp_arguments(arguments, project_name)
        payload["output_format"] = "json"
        try:
            outcome = await store.backend.call_tool_async("bm_find", payload)
        except Exception as exc:
            return _error_result(f"Failed executing bm_find: {exc}")

        data = outcome.json_data()
        if not isinstance(data, dict):
            return _text_result(_truncate_output(outcome.text, output_cap))

        kept_nodes: list[dict[str, Any]] = []
        for node in data.get("nodes", []) or []:
            if not isinstance(node, Mapping):
                continue
            rel = _clean_vault_path(str(node.get("file_path") or ""), project_name)
            if rel and _is_entry_filtered(
                store,
                rel,
                hide_director_notes=hide_director_notes,
                future_slugs=future_slugs,
            ):
                continue
            kept_nodes.append(dict(node))

        if requested_fmt == "json":
            out_data = dict(data)
            out_data["nodes"] = kept_nodes
            out_data["total"] = len(kept_nodes)
            return _text_result(_truncate_output(json.dumps(out_data), output_cap))
        if not kept_nodes:
            return _text_result(f"No files under '/{raw_path}'.")
        text = "\n".join(
            f"- {n.get('file_path')} ({n.get('title')})" for n in kept_nodes
        )
        return _text_result(_truncate_output(text, output_cap))

    async def _run_filtered_search(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        raw_path = _clean_vault_path(str(arguments.get("path") or "/"), project_name)
        block_msg = _firewall_block_reason(
            raw_path,
            hide_director_notes=hide_director_notes,
            future_slugs=future_slugs,
        )
        if block_msg:
            return _error_result(block_msg)

        requested_fmt = str(arguments.get("output_format") or "text")
        payload = _clean_mcp_arguments(arguments, project_name)
        payload["output_format"] = "json"
        try:
            outcome = await store.backend.call_tool_async("bm_search", payload)
        except Exception as exc:
            return _error_result(f"Failed executing bm_search: {exc}")

        data = outcome.json_data()
        if not isinstance(data, dict):
            cleaned = _strip_future_lines(outcome.text, future_slugs)
            return _text_result(_truncate_output(cleaned, output_cap))

        kept_results: list[dict[str, Any]] = []
        for item in data.get("results", []) or []:
            if not isinstance(item, Mapping):
                continue
            rel = _clean_vault_path(str(item.get("file_path") or ""), project_name)
            if rel and _is_entry_filtered(
                store,
                rel,
                hide_director_notes=hide_director_notes,
                future_slugs=future_slugs,
            ):
                continue
            copied = dict(item)
            if future_slugs and isinstance(copied.get("content"), str):
                copied["content"] = _strip_future_lines(copied["content"], future_slugs)
            kept_results.append(copied)

        if requested_fmt == "json":
            out_data = dict(data)
            out_data["results"] = kept_results
            out_data["total"] = len(kept_results)
            return _text_result(_truncate_output(json.dumps(out_data), output_cap))
        if not kept_results:
            return _text_result("No matching notes found.")
        text = "\n".join(
            f"- {r.get('file_path')} ({r.get('title')}, score={r.get('score')})"
            for r in kept_results
        )
        return _text_result(_truncate_output(text, output_cap))

    async def _run_filtered_context(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        raw_id = _clean_vault_path(str(arguments.get("identifier") or ""), project_name)
        block_msg = _firewall_block_reason(
            raw_id,
            hide_director_notes=hide_director_notes,
            future_slugs=future_slugs,
        )
        if block_msg:
            return _error_result(block_msg)

        requested_fmt = str(arguments.get("output_format") or "json")
        payload = _clean_mcp_arguments(arguments, project_name)
        payload["output_format"] = "json"
        try:
            outcome = await store.backend.call_tool_async("bm_context", payload)
        except Exception as exc:
            return _error_result(f"Failed executing bm_context: {exc}")

        data = outcome.json_data()
        if not isinstance(data, dict):
            cleaned = _strip_future_lines(outcome.text, future_slugs)
            return _text_result(_truncate_output(cleaned, output_cap))

        filtered_entries: list[dict[str, Any]] = []
        for entry in data.get("results", []) or []:
            if not isinstance(entry, Mapping):
                continue
            primary = entry.get("primary_result")
            if isinstance(primary, Mapping):
                p_path = _clean_vault_path(
                    str(primary.get("file_path") or raw_id), project_name
                )
                p_block = _firewall_block_reason(
                    p_path,
                    hide_director_notes=hide_director_notes,
                    future_slugs=future_slugs,
                )
                if p_block:
                    return _error_result(p_block)
                if future_slugs and store.is_future_only_note(p_path, future_slugs):
                    return _error_result(
                        f"Access denied by Temporal Firewall for '{p_path}': "
                        "note belongs exclusively to a future-era book."
                    )
                primary_out = dict(primary)
                if future_slugs and isinstance(primary_out.get("content"), str):
                    primary_out["content"] = _strip_future_lines(
                        primary_out["content"], future_slugs
                    )
            else:
                primary_out = {}

            obs_out: list[dict[str, Any]] = []
            for obs in entry.get("observations", []) or []:
                if not isinstance(obs, Mapping):
                    continue
                obs_text = str(obs.get("content") or "")
                if future_slugs and not _strip_future_lines(obs_text, future_slugs):
                    continue
                obs_out.append(dict(obs))

            related_out: list[dict[str, Any]] = []
            for rel_item in entry.get("related_results", []) or []:
                if not isinstance(rel_item, Mapping):
                    continue
                r_path = _clean_vault_path(
                    str(rel_item.get("file_path") or ""), project_name
                )
                if r_path and _is_entry_filtered(
                    store,
                    r_path,
                    hide_director_notes=hide_director_notes,
                    future_slugs=future_slugs,
                ):
                    continue
                rel_copy = dict(rel_item)
                if future_slugs and isinstance(rel_copy.get("content"), str):
                    rel_copy["content"] = _strip_future_lines(
                        rel_copy["content"], future_slugs
                    )
                related_out.append(rel_copy)

            filtered_entries.append(
                {
                    "primary_result": primary_out,
                    "observations": obs_out,
                    "related_results": related_out,
                }
            )

        out_data = dict(data)
        out_data["results"] = filtered_entries
        if requested_fmt == "json":
            return _text_result(_truncate_output(json.dumps(out_data), output_cap))
        if not filtered_entries:
            return _text_result(f"NOT_FOUND: {raw_id}")
        lines: list[str] = []
        for entry in filtered_entries:
            prim = entry.get("primary_result") or {}
            lines.append(f"# {prim.get('title')} ({prim.get('file_path')})")
            lines.append(str(prim.get("content") or ""))
            for rel_item in entry.get("related_results", []):
                lines.append(
                    f"\n## Related: {rel_item.get('title')} "
                    f"({rel_item.get('file_path')})"
                )
        return _text_result(_truncate_output("\n".join(lines), output_cap))

    filtered_dispatch: dict[str, MemoryToolCore] = {
        "bm_read": _run_filtered_read,
        "bm_list": _run_filtered_list,
        "bm_find": _run_filtered_find,
        "bm_search": _run_filtered_search,
        "bm_context": _run_filtered_context,
    }

    for tool_name in READ_TOOL_NAMES:
        spec = specs.get(tool_name)
        if spec is None:
            logging.warning(
                "Expected Basic Memory read tool '%s' not advertised by MCP.",
                tool_name,
            )
            continue

        if firewall_active:
            core = filtered_dispatch[tool_name]
        else:

            def _build_reader(mcp_name: str) -> MemoryToolCore:
                async def _core(
                    arguments: Mapping[str, JSONValue],
                ) -> AgentToolResult:
                    payload = _clean_mcp_arguments(arguments, project_name)
                    try:
                        outcome = await store.backend.call_tool_async(mcp_name, payload)
                    except Exception as exc:
                        return _error_result(f"Failed executing {mcp_name}: {exc}")
                    return _text_result(
                        _truncate_output(outcome.text or "(empty result)", output_cap)
                    )

                return _core

            core = _build_reader(tool_name)

        tools.append(
            _make_memory_tool(
                name=tool_name,
                label=_TOOL_LABELS.get(tool_name, tool_name),
                description=spec.description,
                parameters=normalise_tool_schema(spec.input_schema),
                core=core,
                execution_mode="parallel",
            )
        )

    return tools


def _make_edit_tool(
    store: BookMemoryStore,
    spec: McpToolSpec,
    stats: dict[str, Any],
) -> AgentTool:
    async def _edit_core(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        identifier = _require_str(arguments, "identifier")
        if not identifier:
            return _error_result("Missing required argument 'identifier' for bm_edit.")
        cleaned_id = _clean_vault_path(identifier, store.backend.project_name)
        if store.is_other_book_path(cleaned_id):
            return _error_result(
                f"Refused to edit '{identifier}': notes under other books' "
                "archives are read-only in a shared universe."
            )
        if store.is_protected_lifecycle_path(cleaned_id):
            return _error_result(
                f"Refused to edit '{identifier}': internal book lifecycle "
                "files are managed by dedicated pipeline tools."
            )
        # Resolve canonical path if identifier was a title/permalink.
        probe = await store.backend.call_tool_async(
            "bm_read",
            {
                "identifier": identifier,
                "include_content": False,
                "output_format": "json",
                "project": store.backend.project_name,
            },
        )
        probe_data = probe.json_data()
        if isinstance(probe_data, Mapping) and probe_data.get("file_path"):
            resolved_path = _clean_vault_path(
                str(probe_data["file_path"]), store.backend.project_name
            )
            if store.is_other_book_path(resolved_path):
                return _error_result(
                    f"Refused to edit '{resolved_path}': notes under other "
                    "books' archives are read-only in a shared universe."
                )
            if store.is_protected_lifecycle_path(resolved_path):
                return _error_result(
                    f"Refused to edit '{resolved_path}': internal book "
                    "lifecycle files are protected."
                )

        payload = _clean_mcp_arguments(arguments, store.backend.project_name)
        try:
            outcome = await store.backend.call_tool_async("bm_edit", payload)
        except Exception as exc:
            return _error_result(f"Failed executing bm_edit: {exc}")
        if not outcome.is_error:
            store.invalidate_index()
            stats["edits"] += 1
            stats["paths"].append(identifier)
        return _text_result(outcome.text or "Edited note.")

    return _make_memory_tool(
        name="bm_edit",
        label=_TOOL_LABELS["bm_edit"],
        description=spec.description,
        parameters=normalise_tool_schema(spec.input_schema),
        core=_edit_core,
        execution_mode="sequential",
    )


def _make_merge_tool(store: BookMemoryStore, stats: dict[str, Any]) -> AgentTool:
    async def _merge_core(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        source_path = _require_str(arguments, "source_path")
        target_path = _require_str(arguments, "target_path")
        reason = _require_str(arguments, "reason") or ""
        if not source_path or not target_path:
            return _error_result(
                "merge_memory_notes requires non-empty 'source_path' and "
                "'target_path' arguments."
            )
        try:
            summary = await asyncio.to_thread(
                store.merge_notes, source_path, target_path, reason
            )
        except Exception as exc:
            return _error_result(f"Failed to merge notes: {exc}")
        stats["merges"] += 1
        stats["paths"].append(target_path)
        return _text_result(summary)

    parameters: dict[str, JSONValue] = {
        "type": "object",
        "properties": {
            "source_path": {
                "type": "string",
                "description": (
                    "Project-relative path of the duplicate or superseded "
                    "note to merge from (will be removed after merging)."
                ),
            },
            "target_path": {
                "type": "string",
                "description": (
                    "Project-relative path of the canonical note to keep "
                    "(receives merged aliases, tags, observations, relations)."
                ),
            },
            "reason": {
                "type": "string",
                "description": (
                    "Brief reason why the two notes represent the same "
                    "concept (for example an identity reveal or synonym)."
                ),
            },
        },
        "required": ["source_path", "target_path"],
    }
    return _make_memory_tool(
        name="merge_memory_notes",
        label="Merge Duplicate Memory Notes",
        description=(
            "Merge two notes that describe the exact same entity or concept "
            "into one canonical file, preserving all aliases, tags, "
            "observations, and relations and rewriting [[WikiLinks]] across "
            "referencing notes."
        ),
        parameters=parameters,
        core=_merge_core,
        execution_mode="sequential",
    )


def create_memory_write_tools(
    store: BookMemoryStore,
    chapter_num: int,
) -> tuple[list[AgentTool], dict[str, Any]]:
    """
    Builds sequential mutating Basic Memory ``AgentTool``s (``bm_write`` with
    the Layer 2 semantic Create Gate, ``bm_edit``, and Layer 3
    ``merge_memory_notes``) plus a mutable stats dictionary.
    """
    specs = _spec_map(store)
    stats: dict[str, Any] = {
        "writes": 0,
        "edits": 0,
        "merges": 0,
        "paths": [],
        "chapter_num": chapter_num,
    }
    tools: list[AgentTool] = []

    write_spec = specs.get("bm_write")
    if write_spec is not None:

        async def _write_core(
            arguments: Mapping[str, JSONValue],
        ) -> AgentToolResult:
            confirm_new = bool(arguments.get("confirm_new", False))
            target_path = _clean_vault_path(
                _resolve_target_write_path(arguments),
                store.backend.project_name,
            )
            if not target_path:
                return _error_result(
                    "bm_write requires 'identifier' (file path) or 'title'."
                )
            if store.is_other_book_path(target_path):
                return _error_result(
                    f"Refused to write '{target_path}': notes under other "
                    "books' archives are read-only in a shared universe."
                )
            if store.is_protected_lifecycle_path(target_path):
                return _error_result(
                    f"Refused to write '{target_path}': internal book "
                    "lifecycle files are managed by dedicated pipeline tools."
                )

            is_universe_note = (
                target_path != TAXONOMY_PATH and not target_path.startswith("books/")
            )
            if is_universe_note:
                existing_check = await store.backend.call_tool_async(
                    "bm_read",
                    {
                        "identifier": target_path,
                        "include_content": False,
                        "output_format": "json",
                        "project": store.backend.project_name,
                    },
                )
                target_exists = (
                    not existing_check.is_error
                    and not existing_check.text.startswith("NOT_FOUND")
                )

                if not target_exists:
                    proposed_title, excerpt = _extract_proposed_title_and_excerpt(
                        arguments, target_path
                    )
                    folder = (
                        target_path.split("/", 1)[0] if "/" in target_path else None
                    )

                    # Layer 2a: Deterministic exact/canonical/alias redirect.
                    canon = await asyncio.to_thread(
                        store.resolve_canonical_note,
                        proposed_title,
                        folder=folder,
                    )
                    if canon is not None:
                        return _text_result(
                            f"DUPLICATE_REDIRECT: A canonical note for "
                            f"'{proposed_title}' already exists at "
                            f"'{canon.file_path}' (title: '{canon.title}', "
                            f"aliases: {list(canon.aliases)}). Do NOT create "
                            f"a duplicate file; call bm_edit on "
                            f"'{canon.file_path}' instead (and record "
                            f"'{proposed_title}' under aliases if new)."
                        )

                    # Layer 2b: Semantic Create Gate soft refusal.
                    if not confirm_new:
                        candidates = await asyncio.to_thread(
                            store.find_semantic_candidates,
                            proposed_title,
                            excerpt,
                            exclude_path=target_path,
                            limit=3,
                        )
                        if candidates:
                            cand_lines = [
                                f"- `{c.file_path}` (title: '{c.title}', "
                                f"aliases: {list(c.aliases)}, {c.reason}): "
                                f"{c.summary}"
                                for c in candidates
                            ]
                            return _text_result(
                                "POSSIBLE_DUPLICATE_FOUND before creating "
                                f"'{target_path}' ('{proposed_title}'):\n"
                                + "\n".join(cand_lines)
                                + "\n\nIf this refers to the SAME concept, "
                                "call bm_edit on the canonical note above and "
                                f"add '{proposed_title}' to its YAML aliases. "
                                "If it is genuinely a DIFFERENT concept, "
                                "re-call bm_write with confirm_new=true."
                            )

            payload = _clean_mcp_arguments(
                arguments,
                store.backend.project_name,
                drop_keys=frozenset({"confirm_new"}),
            )
            try:
                outcome = await store.backend.call_tool_async("bm_write", payload)
            except Exception as exc:
                return _error_result(f"Failed executing bm_write: {exc}")
            if not outcome.is_error:
                store.invalidate_index()
                stats["writes"] += 1
                stats["paths"].append(target_path)
            return _text_result(outcome.text or f"Saved '{target_path}'.")

        write_schema = normalise_tool_schema(
            write_spec.input_schema,
            extra_properties={
                "confirm_new": {
                    "type": "boolean",
                    "description": (
                        "Set to true ONLY after reviewing a "
                        "POSSIBLE_DUPLICATE_FOUND warning and confirming this "
                        "note describes a genuinely distinct concept."
                    ),
                }
            },
        )
        tools.append(
            _make_memory_tool(
                name="bm_write",
                label=_TOOL_LABELS["bm_write"],
                description=write_spec.description,
                parameters=write_schema,
                core=_write_core,
                execution_mode="sequential",
            )
        )

    edit_spec = specs.get("bm_edit")
    if edit_spec is not None:
        tools.append(_make_edit_tool(store, edit_spec, stats))

    tools.append(_make_merge_tool(store, stats))
    return tools, stats


def create_consolidation_tools(
    store: BookMemoryStore,
) -> tuple[list[AgentTool], dict[str, Any]]:
    """Builds tools for Layer 3 periodic duplicate consolidation."""
    specs = _spec_map(store)
    stats: dict[str, Any] = {"edits": 0, "merges": 0, "paths": []}
    tools: list[AgentTool] = []

    edit_spec = specs.get("bm_edit")
    if edit_spec is not None:
        tools.append(_make_edit_tool(store, edit_spec, stats))
    tools.append(_make_merge_tool(store, stats))
    return tools, stats
