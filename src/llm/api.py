"""
LLM API interaction layer built on the Tau (`tau-ai`) agent framework.

Sends prompts through ``tau_agent.AgentHarness``, which supports single-turn
generation (``tools=[]``) and multi-turn agentic runs with custom
``AgentTool``s. Token usage is reported natively by the provider ``Usage``
objects; client-side token counting is no longer needed.
"""

import asyncio
import hashlib
import json
import logging
import pathlib
import re
import sys
import time

from tau_agent.events import (
    MessageEndEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from tau_agent.harness import AgentHarness, AgentHarnessConfig
from tau_agent.messages import AssistantMessage
from tau_agent.tools import AgentTool
from tau_ai.events import TextDeltaEvent, ThinkingDeltaEvent

from src.llm.provider import build_model_provider, get_configured_model_name
from src.utils import sanitize_filename


# --- Caching Mechanism ---
def get_cache_path(prompt_text, cache_dir, cache_prefix=None):
    """Generates the cache file path, optionally prepending a prefix."""
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)

    filename_base = prompt_hash
    if cache_prefix:
        # Sanitize the prefix to make it filename-safe and limit length
        # Use a shorter length limit for prefixes to avoid overly long filenames
        sanitized_prefix = sanitize_filename(cache_prefix, max_length=50)
        if sanitized_prefix:  # Ensure sanitization didn't result in an empty string
            filename_base = f"{sanitized_prefix}_{prompt_hash}"
            logging.debug(f"Using cache prefix: '{sanitized_prefix}'")
        else:
            logging.error(
                f"Cache prefix '{cache_prefix}' sanitized to empty string. Using hash only."
            )

    return pathlib.Path(cache_dir) / f"{filename_base}.json"


def load_from_cache(prompt_text, cache_dir, cache_prefix=None):
    """Loads response from cache if available."""
    cache_file = get_cache_path(prompt_text, cache_dir, cache_prefix)
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
            if "prompt" in cached_data and "response" in cached_data:
                # Log the actual filename for clarity
                logging.info(f"Cache hit for file: {cache_file.name}")
                return cached_data["response"]
            else:
                logging.error(f"Invalid cache file format: {cache_file}. Ignoring.")
                return None
        except Exception as e:
            logging.error(f"Error reading cache file {cache_file}: {e}")
            return None
    logging.debug(f"Cache miss for file: {cache_file.name}")
    return None


def save_to_cache(prompt_text, response_text, cache_dir, cache_prefix=None):
    """Saves the API response to the cache."""
    cache_file = get_cache_path(prompt_text, cache_dir, cache_prefix)
    try:
        cache_data = {"prompt": prompt_text, "response": response_text}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=4)
        logging.info(f"Response saved to cache: {cache_file}")
    except Exception as e:
        logging.error(f"Error saving response to cache file {cache_file}: {e}")


# --- LLM API Interaction ---


def _clean_response_text(text, strip_thinking=True):
    """
    Cleans generated text by stripping leaked special tokens and optionally reasoning/thinking blocks.

    Defensive cleanup for local models that may emit stray <think></think> blocks
    or chat-template channel tokens inside ``TextDeltaEvent`` text.

    Args:
        text (str): The raw text from the LLM.
        strip_thinking (bool): Whether to strip <think>...</think> blocks.

    Returns:
        str: Cleaned text.
    """
    if not text:
        return text
    cleaned = text
    if strip_thinking:
        cleaned = re.sub(r"(?is)<think>.*?</think>", "", cleaned)
        cleaned = re.sub(r"(?is)<\|channel>thought.*?<channel\|>", "", cleaned)
        cleaned = re.sub(r"(?is)<\|channel\|>thought.*?<\|channel\|>", "", cleaned)
        cleaned = re.sub(r"(?i)</?think>", "", cleaned)
    # Strip any leaked channel tokens or chat template delimiters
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


def _summarize_tool_args(args) -> str:
    """Returns a concise one-line summary of tool call arguments for logging."""
    if not args:
        return "{}"
    try:
        parts = []
        for key, value in list(args.items())[:6]:
            text = str(value)
            if len(text) > 80:
                text = text[:77] + "..."
            parts.append(f"{key}={text!r}")
        suffix = ", ..." if len(args) > 6 else ""
        return "{" + ", ".join(parts) + "}" + suffix
    except Exception:
        return "<unprintable args>"


def _result_text_length(result) -> int:
    """Returns the total text length of an ``AgentToolResult``."""
    try:
        return sum(
            len(block.text) for block in result.content if hasattr(block, "text")
        )
    except Exception:
        return 0


async def _run_tau_agent_async(
    prompt: str,
    config: dict,
    *,
    system_prompt: str = "",
    tools: list[AgentTool] | None = None,
    max_turns: int | None = None,
    provider_override=None,
):
    """
    Runs a single prompt through ``tau_agent.AgentHarness`` and returns the
    cleaned final assistant text (or ``None`` when empty).

    Streams thinking and text deltas to stdout when ``verbose_debug`` is
    enabled, logs tool executions, and records native token ``Usage``.

    Args:
        prompt: The user prompt.
        config: The application configuration.
        system_prompt: Optional system prompt for the agent harness.
        tools: Optional list of ``AgentTool``s for agentic multi-turn runs.
        max_turns: Optional maximum number of agent turns.
        provider_override: Optional pre-built ``ModelProvider``, helpful for
            unit tests injecting ``tau_ai.FakeProvider``. The model name is
            still resolved from the configuration.
    """
    verbose_debug = bool(config.get("debug_options", {}).get("verbose_debug", False))

    owns_provider = provider_override is None
    model = get_configured_model_name(config)
    if owns_provider:
        provider, model = build_model_provider(config)
    else:
        provider = provider_override

    try:
        harness = AgentHarness(
            AgentHarnessConfig(
                provider=provider,
                model=model,
                system=system_prompt,
                tools=list(tools or []),
                max_turns=max_turns,
            )
        )

        last_assistant_message: AssistantMessage | None = None
        reasoning_parts: list[str] = []
        stream_section = None

        async for event in harness.prompt(prompt):
            if isinstance(event, MessageUpdateEvent):
                inner_event = event.assistant_message_event
                if isinstance(inner_event, ThinkingDeltaEvent):
                    reasoning_parts.append(inner_event.delta)
                    if verbose_debug:
                        if stream_section != "thinking":
                            print("\n[Thinking] ", end="", flush=True)
                            stream_section = "thinking"
                        print(inner_event.delta, end="", flush=True)
                elif isinstance(inner_event, TextDeltaEvent):
                    if verbose_debug:
                        if stream_section != "response":
                            print("\n[Response] ", end="", flush=True)
                            stream_section = "response"
                        print(inner_event.delta, end="", flush=True)
            elif isinstance(event, ToolExecutionStartEvent):
                logging.info(
                    f"Tool call started: {event.tool_name} "
                    f"(args: {_summarize_tool_args(event.args)})"
                )
                if verbose_debug:
                    stream_section = None
            elif isinstance(event, ToolExecutionEndEvent):
                status = "error" if event.is_error else "completed"
                logging.info(
                    f"Tool call {status}: {event.tool_name} "
                    f"(result: {_result_text_length(event.result)} chars)"
                )
            elif isinstance(event, MessageEndEvent):
                if isinstance(event.message, AssistantMessage):
                    message = event.message
                    usage = message.usage
                    logging.info(
                        f"Assistant message finished (stop_reason='{message.stop_reason}'). "
                        f"Token usage: input={usage.input}, output={usage.output}, "
                        f"reasoning={usage.reasoning}, total={usage.total_tokens}, "
                        f"cost=${usage.cost.total:.6f}."
                    )
                    if message.timing is not None:
                        logging.info(
                            f"Response timing: first output in "
                            f"{message.timing.time_to_first_output_ms} ms, "
                            f"total {message.timing.total_duration_ms} ms."
                        )
                    if message.stop_reason == "error":
                        if verbose_debug:
                            print("\n--- End Stream (Error) ---")
                        raise RuntimeError(
                            message.error_message
                            or "Assistant message ended with an error."
                        )
                    last_assistant_message = message

        if verbose_debug:
            print("\n--- End Stream (Done) ---")

        reasoning_text = "".join(reasoning_parts).strip()
        if reasoning_text:
            logging.info(f"Reasoning process captured ({len(reasoning_text)} chars).")
            logging.debug(f"Reasoning text:\n{reasoning_text}")

        final_text = last_assistant_message.text if last_assistant_message else ""
        cleaned = _clean_response_text(final_text, strip_thinking=True)
        return cleaned if cleaned else None
    finally:
        if owns_provider:
            # Real Tau providers own an HTTP client; test doubles like
            # tau_ai.FakeProvider may not implement aclose() at all.
            aclose = getattr(provider, "aclose", None)
            if aclose is not None:
                await aclose()


def call_llm_api(
    prompt,
    config,
    cache_prefix=None,
    *,
    system_prompt="",
    tools=None,
    max_turns=None,
    use_cache=True,
):
    """
    Calls the configured LLM via the Tau agent harness, with optional caching.

    The SHA-256 prompt cache is only used for single-turn calls (``use_cache``
    is ``True`` and no ``tools`` are provided). Agentic tool runs always hit
    the live provider.

    Args:
        prompt: The prompt text.
        config: The application configuration.
        cache_prefix: Optional contextual cache prefix.
        system_prompt: Optional system prompt for the agent harness.
        tools: Optional ``AgentTool`` list enabling multi-turn agentic runs.
        max_turns: Optional agent turn limit; defaults to
            ``api_settings.max_turns`` (8) when tools are provided.
        use_cache: When ``False``, bypasses the prompt cache entirely.

    Returns:
        str or None: The response text, or ``None`` if generation failed.
    """
    api_settings = config.get("api_settings", {})
    cache_dir = config.get("cache_dir", "api_cache")

    cache_enabled = bool(use_cache) and not tools
    if cache_enabled:
        cached_response = load_from_cache(prompt, cache_dir, cache_prefix)
        if cached_response is not None:
            return cached_response

    default_max_retries = max(1, int(api_settings.get("default_max_retries", 3)))
    retry_delay = int(api_settings.get("default_retry_delay_seconds", 5))
    terminate_on_failure = bool(api_settings.get("terminate_on_api_failure", False))

    effective_max_turns = max_turns
    if tools and effective_max_turns is None:
        effective_max_turns = int(api_settings.get("max_turns", 8))

    for attempt in range(default_max_retries):
        try:
            response_text = asyncio.run(
                _run_tau_agent_async(
                    prompt,
                    config,
                    system_prompt=system_prompt,
                    tools=tools,
                    max_turns=effective_max_turns,
                )
            )
            if response_text:
                if cache_enabled:
                    save_to_cache(prompt, response_text, cache_dir, cache_prefix)
                return response_text
            logging.error(
                f"API call attempt {attempt + 1}/{default_max_retries} returned an "
                f"empty response."
            )
        except Exception as e:
            logging.error(
                f"API call attempt {attempt + 1}/{default_max_retries} failed: {e}",
                exc_info=True,
            )

        if attempt < default_max_retries - 1:
            logging.info(f"Retrying API call in {retry_delay} seconds...")
            time.sleep(retry_delay)

    logging.error(f"API call failed after {default_max_retries} attempts.")
    if terminate_on_failure:
        logging.critical("Terminating program due to repeated API failures.")
        sys.exit(1)
    return None
