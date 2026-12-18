"""
LLM API interaction layer built on the ``pydantic-ai-slim`` agent framework.

Sends prompts through ``pydantic_ai.Agent``, supporting single-turn
generation (``tools=[]``) and multi-turn agentic runs with flat-schema
tools, unlimited local turns with duplicate-call loop detection, 3-tier
context compaction via ``BookPipelineCapability``, completion nudges, and
per-stage telemetry.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import pathlib
import re
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

from genai_prices import calc_price
from pydantic_ai import Agent, AgentRunResultEvent, Tool, UsageLimits
from pydantic_ai.capabilities import (
    AbstractCapability,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext, ToolDefinition

from src.llm.compaction import (
    COMPACTION_SUMMARY_PREFIX,
    SUMMARIZATION_SYSTEM_PROMPT,
    build_compaction_summary_prompt,
    estimate_context_tokens,
    estimate_message_tokens,
    find_recent_turn_start,
    prune_old_tool_results,
    summarize_messages_for_compaction,
    tool_return_text,
)
from src.llm.provider import (
    ModelBundle,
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
_DUPLICATE_CALL_LIMIT = 3

_CONTEXT_WRAP_UP_NOTICE = (
    "Context notice: earlier tool outputs were compacted "
    "to preserve workspace. Please finish up and produce "
    "your final output or terminal tool call."
)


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


def _result_text_length(content: Any) -> int:
    """Returns the text length of a tool result content value."""
    try:
        return len(tool_return_text(content))
    except Exception:
        return 0


def _record_response_usage(
    telemetry: RunTelemetry,
    stage: str,
    request_usage: Any,
    model_name: str,
) -> None:
    """Records one telemetry entry for a single ``ModelResponse`` usage."""
    input_tokens = request_usage.input_tokens or 0
    output_tokens = request_usage.output_tokens or 0
    details = request_usage.details or {}
    reasoning_tokens = int(
        details.get("thinking_tokens")
        or details.get("reasoning_tokens")
        or getattr(request_usage, "output_reasoning_tokens", 0)
        or 0
    )
    total_tokens = request_usage.total_tokens or (input_tokens + output_tokens)
    cost = 0.0
    try:
        cost = float(calc_price(request_usage, model_ref=model_name).total_price)
    except Exception:
        # Local / unlisted models have no genai-prices entry.
        cost = 0.0
    telemetry.record_usage(
        stage,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        cost=cost,
    )


# --- Pipeline Capability: loop detection, read gate, compaction ---


class BookPipelineCapability(AbstractCapability[None]):
    """
    Per-run pipeline guards for book generation agent runs.

    ``wrap_tool_execute`` intercepts Tier 3 read-gated memory calls and
    duplicate-call loops, returning the warning strings directly as tool
    outputs so Pydantic AI's retry counters are never burned.
    ``process_history`` implements the 3-tier context compaction: Tier 1
    prunes bulky old tool results, Tier 2 summarises the middle history, and
    Tier 3 activates the read-tool gate.
    """

    def __init__(
        self,
        *,
        ctx_window: int,
        system_prompt: str,
        tools: Sequence[Tool[Any]],
        model: Model,
        model_settings: ModelSettings | None = None,
    ) -> None:
        self.ctx_window = ctx_window
        self.system_prompt = system_prompt
        self.tools = list(tools)
        self.model = model
        self.model_settings = model_settings
        self.call_counts: dict[tuple[str, str], int] = {}
        self.read_gate_active = False
        self.compactions_done = 0
        self.wrap_up_notice_sent = False

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if self.read_gate_active and call.tool_name in _READ_ONLY_MEMORY_TOOLS:
            return (
                "CONTEXT_LIMIT_APPROACHING: Context window capacity is "
                "nearly exhausted. Do not execute additional read or search "
                "calls; use the notes already gathered to call your required "
                "output tool or return your final response immediately."
            )

        try:
            args_key = json.dumps(args, sort_keys=True, default=str)
        except Exception:
            args_key = str(args)
        call_key = (call.tool_name, args_key)
        count = self.call_counts.get(call_key, 0) + 1
        self.call_counts[call_key] = count
        if count >= _DUPLICATE_CALL_LIMIT:
            logging.warning(
                "Duplicate tool call loop detected: %s called %d times with "
                "identical arguments.",
                call.tool_name,
                count,
            )
            return (
                f"LOOP_DETECTED: You have already called '{call.tool_name}' "
                f"with these exact arguments {count - 1} time(s). Stop "
                "repeating this call and proceed with the information already "
                "available to complete your task."
            )
        return await handler(args)

    async def process_history(
        self, ctx: RunContext[None], messages: list[ModelMessage]
    ) -> list[ModelMessage]:
        working = list(messages)
        if len(working) <= 1:
            return messages

        # Current context size: prefer the provider-reported prompt size of
        # the latest model response plus the trailing tool returns received
        # since, falling back to a full heuristic estimate.
        current_tokens = 0
        last_response_idx: int | None = None
        for idx in range(len(working) - 1, -1, -1):
            if isinstance(working[idx], ModelResponse):
                last_response_idx = idx
                break
        if last_response_idx is not None:
            response_usage = working[last_response_idx].usage
            reported_input = int(
                response_usage.input_tokens or response_usage.total_tokens or 0
            )
            if reported_input > 0:
                trailing = sum(
                    estimate_message_tokens(msg)
                    for msg in working[last_response_idx + 1 :]
                )
                current_tokens = reported_input + trailing
        if current_tokens <= 0:
            current_tokens = estimate_context_tokens(
                system=self.system_prompt,
                messages=working,
                tools=self.tools,
            )

        fill_ratio = current_tokens / max(1, self.ctx_window)
        if fill_ratio < _TIER1_FILL_RATIO:
            return messages

        msgs_changed = False

        # Tier 1: Zero-cost tool-result pruning.
        pruned_msgs, pruned_count, chars_saved = prune_old_tool_results(
            working, keep_turns=2
        )
        if pruned_count > 0:
            working = pruned_msgs
            msgs_changed = True
            logging.info(
                "Context pressure Tier 1: pruned %d earlier tool result(s), "
                "saving ~%d chars.",
                pruned_count,
                chars_saved,
            )

        post_prune_tokens = max(0, current_tokens - (chars_saved // 4))
        post_prune_ratio = post_prune_tokens / max(1, self.ctx_window)

        # Tier 2: middle-history compaction (max 2 per session).
        if post_prune_ratio >= _TIER2_FILL_RATIO:
            if self.compactions_done < _MAX_COMPACTIONS_PER_SESSION:
                recent_start = find_recent_turn_start(working, keep_turns=2)
                if recent_start is None:
                    recent_start = find_recent_turn_start(working, keep_turns=1)
                if recent_start is not None and recent_start > 1:
                    middle = working[1:recent_start]
                    summary_text = await self._summarise_middle_history(middle)
                    summary_request = ModelRequest(
                        parts=[
                            UserPromptPart(
                                content=(f"{COMPACTION_SUMMARY_PREFIX}{summary_text}")
                            )
                        ]
                    )
                    working = [
                        working[0],
                        summary_request,
                        *working[recent_start:],
                    ]
                    self.compactions_done += 1
                    msgs_changed = True
                    logging.info(
                        "Context pressure Tier 2: compacted %d middle "
                        "message(s) (compaction %d/%d).",
                        len(middle),
                        self.compactions_done,
                        _MAX_COMPACTIONS_PER_SESSION,
                    )
                    estimated_after = estimate_context_tokens(
                        system=self.system_prompt,
                        messages=working,
                        tools=self.tools,
                    )
                    if estimated_after / max(1, self.ctx_window) >= _TIER2_FILL_RATIO:
                        self.read_gate_active = True
                else:
                    self.read_gate_active = True
            else:
                self.read_gate_active = True

            if self.read_gate_active:
                logging.warning(
                    "Context pressure Tier 3: enabling read-tool gate at "
                    "%.0f%% context fill.",
                    post_prune_ratio * 100,
                )

        # Wrap-up notice: nudge the model to finish once after compaction.
        if (
            msgs_changed
            and not self.wrap_up_notice_sent
            and working
            and isinstance(working[-1], ModelRequest)
            and any(isinstance(part, ToolReturnPart) for part in working[-1].parts)
        ):
            last_request = working[-1]
            working[-1] = dataclasses.replace(
                last_request,
                parts=[
                    *last_request.parts,
                    UserPromptPart(content=_CONTEXT_WRAP_UP_NOTICE),
                ],
            )
            self.wrap_up_notice_sent = True

        return working if msgs_changed else messages

    async def _summarise_middle_history(self, middle: Sequence[ModelMessage]) -> str:
        """
        Summarises middle history via a lightweight summariser ``Agent``,
        falling back deterministically to
        ``summarize_messages_for_compaction``.
        """
        prompt_text = build_compaction_summary_prompt(middle)
        try:
            summariser: Agent[None, str] = Agent(
                model=self.model,
                instructions=SUMMARIZATION_SYSTEM_PROMPT,
                model_settings=self.model_settings,
                output_type=str,
            )
            result = await summariser.run(prompt_text)
            summary = (result.output or "").strip()
            if summary:
                return summary
        except Exception as exc:
            logging.debug(
                "Middle-history summarisation call failed (%s); "
                "falling back to deterministic summary.",
                exc,
            )
        return summarize_messages_for_compaction(middle)


# --- Agent Runner ---


async def _run_pydantic_agent_async(
    prompt: str,
    config: dict[str, Any],
    *,
    system_prompt: str = "",
    tools: list[Tool[Any]] | None = None,
    max_turns: int | None = None,
    model_override: Model | None = None,
    completion_check: Callable[[], str | None] | None = None,
    max_nudges: int = 2,
    telemetry: RunTelemetry | None = None,
    stage: str = "",
) -> str | None:
    """
    Runs a single prompt (and optional tool loop / nudges) through a
    ``pydantic_ai.Agent`` and returns the cleaned final text.
    """
    verbose_debug = bool(config.get("debug_options", {}).get("verbose_debug", False))
    tool_list = list(tools or [])
    ctx_window = get_resolved_context_window(config)

    owns_bundle = model_override is None
    model_name = get_configured_model_name(config)
    bundle: ModelBundle | None = None
    if owns_bundle:
        bundle, model_name = build_model_provider(config)
        active_model: Model = bundle.model
        bundle_settings = bundle.model_settings
        bundle_capabilities = bundle.capabilities
    else:
        active_model = model_override
        bundle_settings = None
        bundle_capabilities = ()

    pipeline_capability = BookPipelineCapability(
        ctx_window=ctx_window,
        system_prompt=system_prompt,
        tools=tool_list,
        model=active_model,
        model_settings=bundle_settings,
    )

    agent: Agent[None, str] = Agent(
        model=active_model,
        instructions=system_prompt or None,
        tools=tool_list,
        model_settings=bundle_settings,
        capabilities=[*bundle_capabilities, pipeline_capability],
        output_type=str,
    )

    reasoning_parts: list[str] = []
    message_history: list[ModelMessage] | None = None
    seen_message_count = 0
    nudges_used = 0
    current_prompt = prompt
    used_requests = 0
    final_text = ""
    run_start = time.monotonic()

    try:
        while True:
            if max_turns is not None and used_requests >= max_turns:
                logging.warning(
                    "Agentic run stopped: reached the max_turns limit (%d).",
                    max_turns,
                )
                break
            run_limits = UsageLimits(
                request_limit=(
                    None if max_turns is None else max(1, max_turns - used_requests)
                )
            )
            stream_section: str | None = None
            run_result = None
            try:
                async with agent.run_stream_events(
                    current_prompt,
                    message_history=message_history,
                    usage_limits=run_limits,
                ) as events:
                    async for event in events:
                        if isinstance(event, PartStartEvent):
                            part = event.part
                            if isinstance(part, ThinkingPart):
                                chunk = part.content or ""
                                reasoning_parts.append(chunk)
                                if verbose_debug and chunk:
                                    if stream_section != "thinking":
                                        print("\n[Thinking] ", end="", flush=True)
                                        stream_section = "thinking"
                                    print(chunk, end="", flush=True)
                            elif isinstance(part, TextPart):
                                if verbose_debug and part.content:
                                    if stream_section != "response":
                                        print("\n[Response] ", end="", flush=True)
                                        stream_section = "response"
                                    print(part.content, end="", flush=True)
                        elif isinstance(event, PartDeltaEvent):
                            delta = event.delta
                            if isinstance(delta, ThinkingPartDelta):
                                chunk = delta.content_delta or ""
                                reasoning_parts.append(chunk)
                                if verbose_debug and chunk:
                                    if stream_section != "thinking":
                                        print("\n[Thinking] ", end="", flush=True)
                                        stream_section = "thinking"
                                    print(chunk, end="", flush=True)
                            elif isinstance(delta, TextPartDelta):
                                if verbose_debug and delta.content_delta:
                                    if stream_section != "response":
                                        print("\n[Response] ", end="", flush=True)
                                        stream_section = "response"
                                    print(delta.content_delta, end="", flush=True)
                        elif isinstance(event, FunctionToolCallEvent):
                            logging.info(
                                "Tool call started: %s (args: %s)",
                                event.part.tool_name,
                                _summarize_tool_args(event.part.args_as_dict()),
                            )
                            if verbose_debug:
                                stream_section = None
                        elif isinstance(event, FunctionToolResultEvent):
                            logging.info(
                                "Tool call completed: %s (result: %d chars)",
                                event.part.tool_name,
                                _result_text_length(event.part.content),
                            )
                        elif isinstance(event, AgentRunResultEvent):
                            run_result = event.result
                            message_history = run_result.all_messages()
            except UsageLimitExceeded:
                logging.warning(
                    "Agentic run reached the request limit (%s); using the "
                    "latest output available.",
                    max_turns,
                )
                break

            if run_result is not None:
                usage = run_result.usage
                used_requests += usage.requests or 0
                all_messages = run_result.all_messages()
                new_messages = all_messages[seen_message_count:]
                seen_message_count = len(all_messages)
                if telemetry is not None:
                    # Record one telemetry entry per model response, matching
                    # the per-request accounting of the previous harness.
                    for msg in new_messages:
                        if not isinstance(msg, ModelResponse):
                            continue
                        request_usage = msg.usage
                        _record_response_usage(
                            telemetry,
                            stage or "general",
                            request_usage,
                            model_name,
                        )
                input_tokens = usage.input_tokens or 0
                output_tokens = usage.output_tokens or 0
                details = usage.details or {}
                reasoning_tokens = int(
                    details.get("thinking_tokens")
                    or details.get("reasoning_tokens")
                    or getattr(usage, "output_reasoning_tokens", 0)
                    or 0
                )
                total_tokens = usage.total_tokens or (input_tokens + output_tokens)
                logging.info(
                    "Model run finished. Token usage: input=%d, output=%d, "
                    "reasoning=%d, total=%d, requests=%d.",
                    input_tokens,
                    output_tokens,
                    reasoning_tokens,
                    total_tokens,
                    usage.requests or 0,
                )
                final_text = run_result.output or ""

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
                    current_prompt = nudge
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

        cleaned = _clean_response_text(final_text, strip_thinking=True)
        return cleaned if cleaned else None
    finally:
        if bundle is not None:
            await bundle.aclose()


def call_llm_api(
    prompt: str,
    config: dict[str, Any],
    cache_prefix: str | None = None,
    *,
    system_prompt: str = "",
    tools: list[Tool[Any]] | None = None,
    max_turns: int | None = None,
    use_cache: bool = True,
    completion_check: Callable[[], str | None] | None = None,
    max_nudges: int = 2,
    telemetry: RunTelemetry | None = None,
    stage: str = "",
) -> str | None:
    """
    Calls the configured LLM via the Pydantic AI agent, with optional caching.

    The SHA-256 prompt cache is only used for single-turn calls (``use_cache``
    is ``True`` and no ``tools`` are provided). Agentic tool runs always hit
    the live provider.

    When ``api_settings.max_turns`` is ``0`` or omitted (and ``max_turns`` is
    not passed explicitly), passes ``UsageLimits(request_limit=None)`` to the
    agent for unlimited turns protected by loop detection and 3-tier
    compaction.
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
                _run_pydantic_agent_async(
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
