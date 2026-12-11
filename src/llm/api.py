"""
LLM API interaction layer built on the Tau (``tau-ai``) agent framework.

Sends prompts through ``tau_agent.AgentHarness``, supporting single-turn
generation (``tools=[]``) and multi-turn agentic runs with custom
``AgentTool``s, unlimited local turns with duplicate-call loop detection,
3-tier ``tau_coding`` context compaction, completion nudges, and per-stage
telemetry.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import pathlib
import re
import sys
import time
from collections.abc import Callable
from typing import Any

from tau_agent.events import (
    MessageEndEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from tau_agent.harness import AgentHarness, AgentHarnessConfig
from tau_agent.messages import (
    AgentMessage,
    AssistantMessage,
    TextContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from tau_agent.tools import AgentTool
from tau_agent.turns import AgentTurnContext, AgentTurnDecision
from tau_ai.events import (
    AssistantDoneEvent,
    AssistantErrorEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
)
from tau_coding.context_window import (
    COMPACTION_SUMMARY_PREFIX,
    SUMMARIZATION_SYSTEM_PROMPT,
    build_compaction_summary_prompt,
    estimate_context_tokens,
    estimate_message_tokens,
    summarize_messages_for_compaction,
)

from src.llm.provider import (
    build_model_provider,
    get_configured_model_name,
    get_resolved_context_window,
)
from src.models import RunTelemetry
from src.utils import sanitize_filename

_READ_ONLY_MEMORY_TOOLS: frozenset[str] = frozenset(
    {
        "bm_list",
        "bm_find",
        "bm_search",
        "bm_read",
        "bm_context",
    }
)
_TIER1_FILL_RATIO = 0.70
_TIER2_FILL_RATIO = 0.85
_MAX_COMPACTIONS_PER_SESSION = 2
_PRUNE_MIN_CHARS = 200
_DUPLICATE_CALL_LIMIT = 3


# --- Caching Mechanism ---


def get_cache_path(
    prompt_text: str,
    cache_dir: str | pathlib.Path,
    cache_prefix: str | None = None,
) -> pathlib.Path:
    """Generates the cache file path, optionally prepending a prefix."""
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)

    filename_base = prompt_hash
    if cache_prefix:
        sanitized_prefix = sanitize_filename(cache_prefix, max_length=50)
        if sanitized_prefix:
            filename_base = f"{sanitized_prefix}_{prompt_hash}"
            logging.debug("Using cache prefix: '%s'", sanitized_prefix)
        else:
            logging.error(
                "Cache prefix '%s' sanitised to empty string. Using hash only.",
                cache_prefix,
            )

    return pathlib.Path(cache_dir) / f"{filename_base}.json"


def load_from_cache(
    prompt_text: str,
    cache_dir: str | pathlib.Path,
    cache_prefix: str | None = None,
) -> str | None:
    """Loads response from cache if available."""
    cache_file = get_cache_path(prompt_text, cache_dir, cache_prefix)
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as handle:
                cached_data = json.load(handle)
            if "prompt" in cached_data and "response" in cached_data:
                logging.info("Cache hit for file: %s", cache_file.name)
                return str(cached_data["response"])
            logging.error("Invalid cache file format: %s. Ignoring.", cache_file)
            return None
        except Exception as exc:
            logging.error("Error reading cache file %s: %s", cache_file, exc)
            return None
    logging.debug("Cache miss for file: %s", cache_file.name)
    return None


def save_to_cache(
    prompt_text: str,
    response_text: str,
    cache_dir: str | pathlib.Path,
    cache_prefix: str | None = None,
) -> None:
    """Saves the API response to the cache."""
    cache_file = get_cache_path(prompt_text, cache_dir, cache_prefix)
    try:
        cache_data = {"prompt": prompt_text, "response": response_text}
        with open(cache_file, "w", encoding="utf-8") as handle:
            json.dump(cache_data, handle, ensure_ascii=False, indent=4)
        logging.info("Response saved to cache: %s", cache_file)
    except Exception as exc:
        logging.error("Error saving response to cache file %s: %s", cache_file, exc)


# --- Response Cleaning & Logging Helpers ---


def _clean_response_text(text: str | None, strip_thinking: bool = True) -> str | None:
    """
    Cleans generated text by stripping leaked special tokens and optionally
    reasoning/thinking blocks.
    """
    if not text:
        return text
    cleaned = text
    if strip_thinking:
        cleaned = re.sub(r"(?is)<think>.*?</think>", "", cleaned)
        cleaned = re.sub(r"(?is)<\|channel>thought.*?<channel\|>", "", cleaned)
        cleaned = re.sub(r"(?is)<\|channel\|>thought.*?<\|channel\|>", "", cleaned)
        cleaned = re.sub(r"(?i)</?think>", "", cleaned)
    cleaned = re.sub(r"<\|?channel\|?>[a-zA-Z0-9_-]*", "", cleaned)
    cleaned = re.sub(r"<channel\|?>", "", cleaned)
    cleaned = (
        cleaned.replace("</end_of_turn>", "")
        .replace("<end_of_turn>", "")
        .replace("</start_of_turn>", "")
        .replace("<start_of_turn>", "")
        .replace("<bos>", "")
        .replace("<eos>", "")
        .strip()
    )
    return cleaned


def _summarize_tool_args(args: Any) -> str:
    """Returns a concise one-line summary of tool call arguments."""
    if not args:
        return "{}"
    try:
        parts: list[str] = []
        for key, value in list(args.items())[:6]:
            text = str(value)
            if len(text) > 80:
                text = text[:77] + "..."
            parts.append(f"{key}={text!r}")
        suffix = ", ..." if len(args) > 6 else ""
        return "{" + ", ".join(parts) + "}" + suffix
    except Exception:
        return "<unprintable args>"


def _result_text_length(result: Any) -> int:
    """Returns the total text length of an ``AgentToolResult``."""
    try:
        return sum(
            len(block.text) for block in result.content if hasattr(block, "text")
        )
    except Exception:
        return 0


# --- Context Pressure & Compaction Helpers ---


def _find_recent_turn_start(
    messages: tuple[AgentMessage, ...] | list[AgentMessage],
    *,
    keep_turns: int,
) -> int | None:
    """
    Returns the index of the earliest ``AssistantMessage`` among the last
    ``keep_turns`` turns (excluding ``messages[0]``).
    """
    assistant_indices = [
        idx
        for idx, msg in enumerate(messages)
        if idx > 0 and isinstance(msg, AssistantMessage)
    ]
    if len(assistant_indices) <= keep_turns:
        return None
    return assistant_indices[-keep_turns]


def _prune_old_tool_results(
    messages: list[AgentMessage],
    *,
    keep_turns: int = 2,
) -> tuple[list[AgentMessage], int, int]:
    """
    Tier 1 zero-cost pruning: replaces bulky ``ToolResultMessage`` bodies
    prior to the most recent ``keep_turns`` turns with concise stubs.
    """
    cutoff = _find_recent_turn_start(messages, keep_turns=keep_turns)
    if cutoff is None or cutoff <= 1:
        return messages, 0, 0

    pruned_count = 0
    chars_saved = 0
    updated: list[AgentMessage] = []
    for idx, msg in enumerate(messages):
        if 0 < idx < cutoff and isinstance(msg, ToolResultMessage):
            raw_text = msg.text
            if len(raw_text) > _PRUNE_MIN_CHARS and not raw_text.startswith(
                "[Compacted earlier "
            ):
                stub = f"[Compacted earlier {msg.tool_name} result — re-read if needed]"
                chars_saved += max(0, len(raw_text) - len(stub))
                pruned_count += 1
                updated.append(
                    ToolResultMessage(
                        tool_call_id=msg.tool_call_id,
                        tool_name=msg.tool_name,
                        content=[TextContent(text=stub)],
                        details=msg.details,
                        is_error=msg.is_error,
                    )
                )
                continue
        updated.append(msg)
    return updated, pruned_count, chars_saved


async def _summarise_middle_history(
    provider: Any,
    model: str,
    middle: tuple[AgentMessage, ...],
) -> str:
    """
    Summarises middle history via ``tau_coding.context_window`` prompt,
    falling back deterministically to ``summarize_messages_for_compaction``.
    """
    prompt_text = build_compaction_summary_prompt(middle)
    try:
        chunks: list[str] = []
        async for event in provider.stream_response(
            model=model,
            system=SUMMARIZATION_SYSTEM_PROMPT,
            messages=[UserMessage(content=prompt_text)],
            tools=[],
        ):
            if isinstance(event, AssistantDoneEvent):
                done_text = event.message.text.strip()
                if done_text:
                    return done_text
            elif isinstance(event, TextDeltaEvent):
                chunks.append(event.delta)
            elif isinstance(event, AssistantErrorEvent):
                break
        joined = "".join(chunks).strip()
        if joined:
            return joined
    except Exception as exc:
        logging.debug(
            "Middle-history summarisation call failed (%s); "
            "falling back to deterministic summary.",
            exc,
        )
    return summarize_messages_for_compaction(middle)


# --- Agent Runner ---


async def _run_tau_agent_async(
    prompt: str,
    config: dict[str, Any],
    *,
    system_prompt: str = "",
    tools: list[AgentTool] | None = None,
    max_turns: int | None = None,
    provider_override: Any = None,
    completion_check: Callable[[], str | None] | None = None,
    max_nudges: int = 2,
    telemetry: RunTelemetry | None = None,
    stage: str = "",
) -> str | None:
    """
    Runs a single prompt (and optional tool loop / nudges) through
    ``tau_agent.AgentHarness`` and returns the cleaned final text.
    """
    verbose_debug = bool(config.get("debug_options", {}).get("verbose_debug", False))
    tool_list = list(tools or [])
    ctx_window = get_resolved_context_window(config)

    owns_provider = provider_override is None
    model = get_configured_model_name(config)
    if owns_provider:
        provider, model = build_model_provider(config)
    else:
        provider = provider_override

    call_counts: dict[tuple[str, str], int] = {}
    read_gate_active = False
    compactions_done = 0
    needs_continue = False
    wrap_up_notice_sent = False
    turns_completed = 0
    run_start = time.monotonic()

    harness: AgentHarness | None = None

    async def before_tool_call(call: ToolCall) -> tuple[bool, str | None]:
        if read_gate_active and call.name in _READ_ONLY_MEMORY_TOOLS:
            return (
                True,
                "CONTEXT_LIMIT_APPROACHING: Context window capacity is "
                "nearly exhausted. Do not execute additional read or search "
                "calls; use the notes already gathered to call your required "
                "output tool or return your final response immediately.",
            )

        try:
            args_key = json.dumps(call.arguments, sort_keys=True, default=str)
        except Exception:
            args_key = str(call.arguments)
        call_key = (call.name, args_key)
        count = call_counts.get(call_key, 0) + 1
        call_counts[call_key] = count
        if count >= _DUPLICATE_CALL_LIMIT:
            logging.warning(
                "Duplicate tool call loop detected: %s called %d times with "
                "identical arguments.",
                call.name,
                count,
            )
            return (
                True,
                f"LOOP_DETECTED: You have already called '{call.name}' with "
                f"these exact arguments {count - 1} time(s). Stop repeating "
                "this call and proceed with the information already available "
                "to complete your task.",
            )
        return False, None

    async def finish_turn(
        turn_ctx: AgentTurnContext, _signal: Any
    ) -> AgentTurnDecision | None:
        nonlocal read_gate_active, compactions_done, needs_continue
        nonlocal wrap_up_notice_sent, turns_completed
        turns_completed += 1

        if harness is None:
            return None

        if (
            max_turns is not None
            and turns_completed >= max_turns
            and turn_ctx.tool_results
        ):
            return AgentTurnDecision(action="end")

        usage = turn_ctx.message.usage
        reported_input = usage.input or usage.total_tokens
        if reported_input > 0:
            trailing = sum(
                estimate_message_tokens(msg) for msg in turn_ctx.tool_results
            )
            current_tokens = reported_input + trailing
        else:
            current_tokens = estimate_context_tokens(
                system=system_prompt,
                messages=turn_ctx.messages,
                tools=tuple(tool_list),
            )

        fill_ratio = current_tokens / max(1, ctx_window)
        if fill_ratio < _TIER1_FILL_RATIO:
            return None

        working_msgs = list(turn_ctx.messages)
        msgs_changed = False

        # Tier 1: Zero-cost tool-result pruning.
        pruned_msgs, pruned_count, chars_saved = _prune_old_tool_results(
            working_msgs, keep_turns=2
        )
        if pruned_count > 0:
            working_msgs = pruned_msgs
            msgs_changed = True
            logging.info(
                "Context pressure Tier 1: pruned %d earlier tool result(s), "
                "saving ~%d chars.",
                pruned_count,
                chars_saved,
            )

        post_prune_tokens = max(0, current_tokens - (chars_saved // 4))
        post_prune_ratio = post_prune_tokens / max(1, ctx_window)

        # Tier 2: tau_coding middle-history compaction (max 2 per session).
        if post_prune_ratio >= _TIER2_FILL_RATIO:
            if compactions_done < _MAX_COMPACTIONS_PER_SESSION:
                recent_start = _find_recent_turn_start(working_msgs, keep_turns=2)
                if recent_start is None:
                    recent_start = _find_recent_turn_start(working_msgs, keep_turns=1)
                if recent_start is not None and recent_start > 1:
                    middle = tuple(working_msgs[1:recent_start])
                    summary_text = await _summarise_middle_history(
                        provider, model, middle
                    )
                    max_ts = max(
                        (int(getattr(m, "timestamp", 0) or 0) for m in working_msgs),
                        default=0,
                    )
                    summary_msg = UserMessage(
                        content=f"{COMPACTION_SUMMARY_PREFIX}{summary_text}",
                        timestamp=max(max_ts + 1, int(time.time() * 1000)),
                    )
                    working_msgs = [
                        working_msgs[0],
                        summary_msg,
                        *working_msgs[recent_start:],
                    ]
                    compactions_done += 1
                    msgs_changed = True
                    logging.info(
                        "Context pressure Tier 2: compacted %d middle "
                        "message(s) (compaction %d/%d).",
                        len(middle),
                        compactions_done,
                        _MAX_COMPACTIONS_PER_SESSION,
                    )
                    estimated_after = estimate_context_tokens(
                        system=system_prompt,
                        messages=tuple(working_msgs),
                        tools=tuple(tool_list),
                    )
                    if estimated_after / max(1, ctx_window) >= _TIER2_FILL_RATIO:
                        read_gate_active = True
                else:
                    read_gate_active = True
            else:
                read_gate_active = True

            if read_gate_active:
                logging.warning(
                    "Context pressure Tier 3: enabling read-tool gate at "
                    "%.0f%% context fill.",
                    post_prune_ratio * 100,
                )

        if (
            msgs_changed
            and not wrap_up_notice_sent
            and working_msgs
            and isinstance(working_msgs[-1], ToolResultMessage)
        ):
            working_msgs.append(
                UserMessage(
                    content=(
                        "Context notice: earlier tool outputs were compacted "
                        "to preserve workspace. Please finish up and produce "
                        "your final output or terminal tool call."
                    )
                )
            )
            wrap_up_notice_sent = True

        if msgs_changed:
            harness.replace_messages(working_msgs)
            if turn_ctx.tool_results:
                needs_continue = True
                return AgentTurnDecision(action="end")
        return None

    try:
        harness = AgentHarness(
            AgentHarnessConfig(
                provider=provider,
                model=model,
                system=system_prompt,
                tools=tool_list,
                max_turns=max_turns,
                before_tool_call=before_tool_call if tool_list else None,
                finish_turn=finish_turn if tool_list else None,
            )
        )

        last_assistant_message: AssistantMessage | None = None
        reasoning_parts: list[str] = []
        stream_section: str | None = None
        nudges_used = 0
        next_prompt: str | None = prompt

        while True:
            needs_continue = False
            if next_prompt is not None:
                stream = harness.prompt(next_prompt)
                next_prompt = None
            else:
                stream = harness.continue_()

            async for event in stream:
                if isinstance(event, MessageUpdateEvent):
                    inner = event.assistant_message_event
                    if isinstance(inner, ThinkingDeltaEvent):
                        reasoning_parts.append(inner.delta)
                        if verbose_debug:
                            if stream_section != "thinking":
                                print("\n[Thinking] ", end="", flush=True)
                                stream_section = "thinking"
                            print(inner.delta, end="", flush=True)
                    elif isinstance(inner, TextDeltaEvent):
                        if verbose_debug:
                            if stream_section != "response":
                                print("\n[Response] ", end="", flush=True)
                                stream_section = "response"
                            print(inner.delta, end="", flush=True)
                elif isinstance(event, ToolExecutionStartEvent):
                    logging.info(
                        "Tool call started: %s (args: %s)",
                        event.tool_name,
                        _summarize_tool_args(event.args),
                    )
                    if verbose_debug:
                        stream_section = None
                elif isinstance(event, ToolExecutionEndEvent):
                    status = "error" if event.is_error else "completed"
                    logging.info(
                        "Tool call %s: %s (result: %d chars)",
                        status,
                        event.tool_name,
                        _result_text_length(event.result),
                    )
                elif isinstance(event, MessageEndEvent):
                    if isinstance(event.message, AssistantMessage):
                        message = event.message
                        usage = message.usage
                        logging.info(
                            "Assistant message finished "
                            "(stop_reason='%s'). Token usage: input=%d, "
                            "output=%d, reasoning=%s, total=%d, cost=$%.6f.",
                            message.stop_reason,
                            usage.input,
                            usage.output,
                            usage.reasoning,
                            usage.total_tokens,
                            usage.cost.total,
                        )
                        if message.timing is not None:
                            logging.info(
                                "Response timing: first output in %s ms, total %s ms.",
                                message.timing.time_to_first_output_ms,
                                message.timing.total_duration_ms,
                            )
                        if telemetry is not None:
                            telemetry.record_usage(
                                stage or "general",
                                input_tokens=usage.input,
                                output_tokens=usage.output,
                                reasoning_tokens=usage.reasoning or 0,
                                total_tokens=usage.total_tokens,
                                cost=usage.cost.total,
                            )
                        if message.stop_reason == "error":
                            if verbose_debug:
                                print("\n--- End Stream (Error) ---")
                            raise RuntimeError(
                                message.error_message
                                or "Assistant message ended with an error."
                            )
                        last_assistant_message = message

            if needs_continue:
                if max_turns is not None and turns_completed >= max_turns:
                    break
                continue

            if completion_check is not None:
                nudge = completion_check()
                if nudge and nudges_used < max_nudges:
                    nudges_used += 1
                    logging.info(
                        "Sending completion_check nudge %d/%d for stage '%s'.",
                        nudges_used,
                        max_nudges,
                        stage or "general",
                    )
                    next_prompt = nudge
                    continue
            break

        if telemetry is not None:
            telemetry.record_usage(
                stage or "general",
                duration_seconds=time.monotonic() - run_start,
                increment_calls=False,
            )

        if verbose_debug:
            print("\n--- End Stream (Done) ---")

        reasoning_text = "".join(reasoning_parts).strip()
        if reasoning_text:
            logging.info("Reasoning process captured (%d chars).", len(reasoning_text))
            logging.debug("Reasoning text:\n%s", reasoning_text)

        final_text = last_assistant_message.text if last_assistant_message else ""
        cleaned = _clean_response_text(final_text, strip_thinking=True)
        return cleaned if cleaned else None
    finally:
        if owns_provider:
            aclose = getattr(provider, "aclose", None)
            if aclose is not None:
                await aclose()


def call_llm_api(
    prompt: str,
    config: dict[str, Any],
    cache_prefix: str | None = None,
    *,
    system_prompt: str = "",
    tools: list[AgentTool] | None = None,
    max_turns: int | None = None,
    use_cache: bool = True,
    completion_check: Callable[[], str | None] | None = None,
    max_nudges: int = 2,
    telemetry: RunTelemetry | None = None,
    stage: str = "",
) -> str | None:
    """
    Calls the configured LLM via the Tau agent harness, with optional caching.

    The SHA-256 prompt cache is only used for single-turn calls (``use_cache``
    is ``True`` and no ``tools`` are provided). Agentic tool runs always hit
    the live provider.

    When ``api_settings.max_turns`` is ``0`` or omitted (and ``max_turns`` is
    not passed explicitly), passes ``max_turns=None`` to ``AgentHarness`` for
    unlimited turns protected by loop detection and 3-tier compaction.
    """
    api_settings = config.get("api_settings", {})
    cache_dir = config.get("cache_dir", "api_cache")
    effective_telemetry = (
        telemetry if telemetry is not None else config.get("_telemetry")
    )

    cache_enabled = bool(use_cache) and not tools
    if cache_enabled:
        cached_response = load_from_cache(prompt, cache_dir, cache_prefix)
        if cached_response is not None:
            return cached_response

    default_max_retries = max(1, int(api_settings.get("default_max_retries", 3)))
    retry_delay = int(api_settings.get("default_retry_delay_seconds", 5))
    terminate_on_failure = bool(api_settings.get("terminate_on_api_failure", False))

    effective_max_turns: int | None = None
    if tools:
        raw_turns = (
            max_turns if max_turns is not None else api_settings.get("max_turns", 0)
        )
        parsed_turns = int(raw_turns or 0)
        effective_max_turns = parsed_turns if parsed_turns > 0 else None

    for attempt in range(default_max_retries):
        try:
            response_text = asyncio.run(
                _run_tau_agent_async(
                    prompt,
                    config,
                    system_prompt=system_prompt,
                    tools=tools,
                    max_turns=effective_max_turns,
                    completion_check=completion_check,
                    max_nudges=max_nudges,
                    telemetry=effective_telemetry,
                    stage=stage,
                )
            )
            if response_text:
                if cache_enabled:
                    save_to_cache(prompt, response_text, cache_dir, cache_prefix)
                return response_text
            if completion_check is not None and completion_check() is None:
                return ""
            logging.error(
                "API call attempt %d/%d returned an empty response.",
                attempt + 1,
                default_max_retries,
            )
        except Exception as exc:
            logging.error(
                "API call attempt %d/%d failed: %s",
                attempt + 1,
                default_max_retries,
                exc,
                exc_info=True,
            )

        if attempt < default_max_retries - 1:
            logging.info("Retrying API call in %d seconds...", retry_delay)
            time.sleep(retry_delay)

    logging.error("API call failed after %d attempts.", default_max_retries)
    if terminate_on_failure:
        logging.critical("Terminating program due to repeated API failures.")
        sys.exit(1)
    return None
