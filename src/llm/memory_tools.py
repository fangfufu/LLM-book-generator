"""
MCP-to-Tau ``AgentTool`` adapter for Basic Memory.

Dynamically wraps an explicit allow-list of Basic Memory 1.0+ ``bm_*`` MCP
tools into ``tau_agent.AgentTool`` instances with:

- Automatic ``project`` injection (hidden from the LLM JSON schema so the
  agent stays strictly confined to the vault's ``universe`` project).
- Local-model JSON-schema normalisation (flattening Pydantic ``anyOf`` unions
  with ``null`` and stripping unsupported ``$schema``/``$defs`` metadata).
- Cross-book archive protection preventing edits or overwrites to other books
  under ``books/<other_slug>/`` in shared-universe vaults.
- Layer 2 semantic Create Gate on ``bm_write`` (deterministic title/alias
  redirect + semantic candidate soft refusal with ``confirm_new`` override).
- Layer 3 ``merge_memory_notes`` tool for mid-story identity reveals and
  periodic duplicate consolidation.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import pathlib
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

from tau_agent.messages import TextContent
from tau_agent.tools import AgentTool, AgentToolResult, ToolExecutionMode
from tau_agent.types import JSONValue

from src.memory.backend import McpToolSpec
from src.memory.book_memory import (
    TAXONOMY_PATH,
    extract_note_summary,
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
                # Prefer array<string> over raw string for multi-format tags.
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


def create_memory_read_tools(store: BookMemoryStore) -> list[AgentTool]:
    """
    Builds read-only Basic Memory ``AgentTool``s (``bm_list``, ``bm_find``,
    ``bm_search``, ``bm_read``, ``bm_context``) locked to the vault project.
    """
    specs = _spec_map(store)
    tools: list[AgentTool] = []

    for tool_name in READ_TOOL_NAMES:
        spec = specs.get(tool_name)
        if spec is None:
            logging.warning(
                "Expected Basic Memory read tool '%s' not advertised by MCP.",
                tool_name,
            )
            continue

        def _build_reader(mcp_name: str) -> MemoryToolCore:
            async def _core(
                arguments: Mapping[str, JSONValue],
            ) -> AgentToolResult:
                payload = _clean_mcp_arguments(arguments, store.backend.project_name)
                try:
                    outcome = await store.backend.call_tool_async(mcp_name, payload)
                except Exception as exc:
                    return _error_result(f"Failed executing {mcp_name}: {exc}")
                return _text_result(outcome.text or "(empty result)")

            return _core

        tools.append(
            _make_memory_tool(
                name=tool_name,
                label=_TOOL_LABELS.get(tool_name, tool_name),
                description=spec.description,
                parameters=normalise_tool_schema(spec.input_schema),
                core=_build_reader(tool_name),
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
        if store.is_other_book_path(identifier):
            return _error_result(
                f"Refused to edit '{identifier}': notes under other books' "
                "archives are read-only in a shared universe."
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
            target_path = _resolve_target_write_path(arguments)
            if not target_path:
                return _error_result(
                    "bm_write requires 'identifier' (file path) or 'title'."
                )
            if store.is_other_book_path(target_path):
                return _error_result(
                    f"Refused to write '{target_path}': notes under other "
                    "books' archives are read-only in a shared universe."
                )

            # Check whether this write targets a brand-new universe concept.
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
