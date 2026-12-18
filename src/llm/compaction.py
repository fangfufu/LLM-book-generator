"""
Context-window token estimation and history compaction helpers.

Replaces the legacy coding-agent ``context_window`` module used before the
``pydantic-ai-slim`` migration. All functions operate purely on
``pydantic_ai.messages`` objects and are deterministic, so the 3-tier
compaction behaviour in ``src.llm.api`` stays unit-testable offline.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.tools import Tool

COMPACTION_SUMMARY_PREFIX = "Previous conversation summary:\n"

_PRUNE_MIN_CHARS = 200
_MESSAGE_OVERHEAD_TOKENS = 4
_TOOL_OVERHEAD_TOKENS = 16
_SUMMARY_MESSAGE_CHAR_LIMIT = 500

SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a context summarisation assistant for an automated book "
    "generation agent. Read the conversation history between the user and "
    "the agent, including its research notes and tool calls, then produce a "
    "concise structured summary that another model can use to continue the "
    "work.\n\n"
    "Do NOT continue the conversation. Do NOT answer any questions within "
    "it. ONLY output the structured summary."
)

SUMMARIZATION_PROMPT = (
    "The messages above are a conversation to summarise. Create a structured "
    "context checkpoint summary that another LLM will use to continue the "
    "book generation work.\n\n"
    "Use this EXACT format:\n\n"
    "## Goal\n"
    "[What is the agent trying to accomplish?]\n\n"
    "## Constraints & Preferences\n"
    "- [Any constraints, preferences, or requirements mentioned]\n"
    '- [Or "(none)" if none were mentioned]\n\n'
    "## Progress\n"
    "- [Research findings, notes written, and tool calls already completed]\n\n"
    "## Key Decisions\n"
    "- **[Decision]**: [Brief rationale]\n\n"
    "## Next Steps\n"
    "1. [Ordered list of what should happen next]\n\n"
    "## Critical Context\n"
    "- [Any data, quotations, or references needed to continue]\n"
    '- [Or "(none)" if not applicable]\n\n'
    "Keep each section concise. Preserve exact titles, paths, and figures."
)


def estimate_text_tokens(text: str) -> int:
    """Returns a deterministic rough token estimate for text."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def tool_return_text(content: Any) -> str:
    """Stringifies a ``ToolReturnPart`` content value for logging/estimation."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except Exception:
        return str(content)


def estimate_message_tokens(message: ModelMessage) -> int:
    """Returns a rough token estimate for one provider-neutral message."""
    tokens = _MESSAGE_OVERHEAD_TOKENS
    for part in message.parts:
        if isinstance(part, UserPromptPart):
            tokens += estimate_text_tokens(str(part.content))
        elif isinstance(part, SystemPromptPart):
            tokens += estimate_text_tokens(str(part.content))
        elif isinstance(part, RetryPromptPart):
            tokens += estimate_text_tokens(str(part.content))
        elif isinstance(part, TextPart):
            tokens += estimate_text_tokens(str(part.content))
        elif isinstance(part, ThinkingPart):
            tokens += estimate_text_tokens(str(part.content or ""))
        elif isinstance(part, ToolReturnPart):
            tokens += estimate_text_tokens(str(part.tool_name or ""))
            tokens += estimate_text_tokens(tool_return_text(part.content))
        elif isinstance(part, ToolCallPart):
            tokens += estimate_text_tokens(str(part.tool_name or ""))
            tokens += estimate_text_tokens(part.args_as_json_str())
    return tokens


def estimate_tool_tokens(tool: Tool[Any]) -> int:
    """Returns a rough token estimate for one tool definition."""
    schema = getattr(getattr(tool, "function_schema", None), "json_schema", None)
    return (
        _TOOL_OVERHEAD_TOKENS
        + estimate_text_tokens(str(getattr(tool, "name", "") or ""))
        + estimate_text_tokens(str(getattr(tool, "description", "") or ""))
        + estimate_text_tokens(str(schema or ""))
    )


def estimate_context_tokens(
    *,
    system: str,
    messages: Sequence[ModelMessage],
    tools: Sequence[Tool[Any]],
) -> int:
    """Returns a rough estimate of the active provider context size."""
    tokens = estimate_text_tokens(system or "")
    tokens += sum(estimate_message_tokens(message) for message in messages)
    tokens += sum(estimate_tool_tokens(tool) for tool in tools)
    return tokens


def find_recent_turn_start(
    messages: Sequence[ModelMessage],
    *,
    keep_turns: int,
) -> int | None:
    """
    Returns the index of the earliest ``ModelResponse`` among the last
    ``keep_turns`` turns (excluding ``messages[0]``), or ``None`` when the
    whole history fits within ``keep_turns`` turns.

    Each tool turn is a ``ModelResponse(ToolCallPart)`` paired with the
    following ``ModelRequest(ToolReturnPart)``, so slicing at a
    ``ModelResponse`` boundary guarantees the surviving prefix ends on a
    complete ``ModelRequest`` and every retained ``ToolCallPart`` keeps its
    paired tool returns. ``messages[0]`` is always the initial
    ``ModelRequest`` carrying the original ``UserPromptPart``.
    """
    response_indices = [
        idx
        for idx, msg in enumerate(messages)
        if idx > 0 and isinstance(msg, ModelResponse)
    ]
    if len(response_indices) <= keep_turns:
        return None
    return response_indices[-keep_turns]


def prune_old_tool_results(
    messages: Sequence[ModelMessage],
    *,
    keep_turns: int = 2,
) -> tuple[list[ModelMessage], int, int]:
    """
    Tier 1 zero-cost pruning: replaces bulky ``ToolReturnPart`` bodies prior
    to the most recent ``keep_turns`` turns with concise stubs.

    Returns ``(updated_messages, pruned_count, chars_saved)``. Tool-call IDs,
    tool names, and timestamps are preserved so provider-side request/response
    pairing stays intact.
    """
    cutoff = find_recent_turn_start(messages, keep_turns=keep_turns)
    if cutoff is None or cutoff <= 1:
        return list(messages), 0, 0

    pruned_count = 0
    chars_saved = 0
    updated: list[ModelMessage] = []
    for idx, msg in enumerate(messages):
        if 0 < idx < cutoff and isinstance(msg, ModelRequest):
            new_parts: list[Any] = []
            changed = False
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    raw_text = tool_return_text(part.content)
                    if len(raw_text) > _PRUNE_MIN_CHARS and not raw_text.startswith(
                        "[Compacted earlier "
                    ):
                        stub = (
                            f"[Compacted earlier {part.tool_name} result "
                            "— re-read if needed]"
                        )
                        chars_saved += max(0, len(raw_text) - len(stub))
                        pruned_count += 1
                        new_parts.append(dataclasses.replace(part, content=stub))
                        changed = True
                        continue
                new_parts.append(part)
            if changed:
                updated.append(dataclasses.replace(msg, parts=new_parts))
                continue
        updated.append(msg)
    return updated, pruned_count, chars_saved


def _message_role(message: ModelMessage) -> str:
    if isinstance(message, ModelResponse):
        return "assistant"
    if any(isinstance(part, ToolReturnPart) for part in message.parts):
        return "tool"
    return "user"


def _message_text(message: ModelMessage) -> str:
    texts: list[str] = []
    for part in message.parts:
        if isinstance(part, UserPromptPart):
            texts.append(str(part.content))
        elif isinstance(part, SystemPromptPart):
            texts.append(str(part.content))
        elif isinstance(part, RetryPromptPart):
            texts.append(str(part.content))
        elif isinstance(part, TextPart):
            texts.append(str(part.content))
        elif isinstance(part, ToolReturnPart):
            texts.append(f"{part.tool_name}: {tool_return_text(part.content)}")
        elif isinstance(part, ToolCallPart):
            texts.append(f"[tool call: {part.tool_name} {part.args_as_json_str()}]")
    return _truncate_summary_text(" ".join(texts))


def _truncate_summary_text(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= _SUMMARY_MESSAGE_CHAR_LIMIT:
        return collapsed
    return collapsed[: _SUMMARY_MESSAGE_CHAR_LIMIT - 3].rstrip() + "..."


def serialize_messages_for_compaction(messages: Sequence[ModelMessage]) -> str:
    """Serialises provider-neutral messages for the compaction summariser."""
    if not messages:
        return "(no new messages)"
    lines: list[str] = []
    for index, message in enumerate(messages, start=1):
        lines.append(f"<message index={index} role={_message_role(message)}>")
        text = _message_text(message)
        if text:
            lines.append(text)
        lines.append("</message>")
    return "\n".join(lines)


def build_compaction_summary_prompt(messages: Sequence[ModelMessage]) -> str:
    """Builds the model prompt used to summarise compacted history."""
    conversation = serialize_messages_for_compaction(messages)
    return f"<conversation>\n{conversation}\n</conversation>\n\n{SUMMARIZATION_PROMPT}"


def summarize_messages_for_compaction(messages: Sequence[ModelMessage]) -> str:
    """Builds a deterministic compact summary without calling the model."""
    if not messages:
        return "No prior messages."
    lines = [f"Automatically compacted {len(messages)} prior message(s)."]
    for index, message in enumerate(messages, start=1):
        lines.append(f"{index}. {_message_role(message)}: {_message_text(message)}")
    return "\n".join(lines)
