"""
Shared offline test helpers for the ``pydantic-ai-slim`` LLM layer.

Provides ``ScriptedModel``, a ``pydantic_ai.models.function.FunctionModel``
driven by a fixed script of turns. It supports both the synchronous
``function`` callback (used by non-streaming summariser runs) and the
streaming ``stream_function`` callback (used by ``run_stream_events()``),
so tests observe real ``PartDeltaEvent``s including ``ThinkingPartDelta``
and ``TextPartDelta``, and deterministic per-turn token usage.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx2
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.models.function import (
    DeltaThinkingPart,
    DeltaToolCall,
    FunctionModel,
    FunctionStreamedResponse,
)
from pydantic_ai.usage import RequestUsage

from src.llm.provider import ModelBundle


@dataclass(frozen=True)
class ScriptedTurn:
    """One scripted model response within a ``ScriptedModel`` run."""

    text: str = ""
    reasoning: str = ""
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    tool_call_id: str = "call_1"
    error: str | None = None
    input_tokens: int = 20
    output_tokens: int = 12
    reasoning_tokens: int = 0


def text_turn(
    text: str,
    reasoning: str = "",
    *,
    input_tokens: int = 20,
    output_tokens: int = 12,
    reasoning_tokens: int = 0,
) -> ScriptedTurn:
    """Builds a plain text response turn (optionally with reasoning)."""
    return ScriptedTurn(
        text=text,
        reasoning=reasoning,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def tool_call_turn(
    tool_name: str,
    arguments: dict[str, Any],
    call_id: str = "call_1",
    *,
    input_tokens: int = 15,
    output_tokens: int = 8,
    reasoning_tokens: int = 0,
) -> ScriptedTurn:
    """Builds a tool-call response turn."""
    return ScriptedTurn(
        tool_name=tool_name,
        tool_arguments=dict(arguments),
        tool_call_id=call_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def error_turn(message: str = "simulated failure") -> ScriptedTurn:
    """Builds a turn whose model call raises ``RuntimeError(message)``."""
    return ScriptedTurn(error=message)


class ScriptedModel(FunctionModel):
    """``FunctionModel`` driven by a fixed script of ``ScriptedTurn``s.

    Every incoming ``messages`` list is recorded in ``calls`` so tests can
    assert exact compaction, ``LOOP_DETECTED``, ``CONTEXT_LIMIT_APPROACHING``,
    and ``COMPACTION_SUMMARY_PREFIX`` presence. Streamed responses patch the
    auto-estimated usage with the turn's scripted token counts once the
    event stream is exhausted.
    """

    def __init__(
        self,
        turns: Sequence[ScriptedTurn],
        *,
        model_name: str = "scripted-model",
    ) -> None:
        self.turns = list(turns)
        self.calls: list[list[ModelMessage]] = []
        self.instructions_seen: list[str] = []
        self._index = 0
        self._pending_usage: RequestUsage | None = None
        super().__init__(
            function=self._sync_call,
            stream_function=self._stream_call,
            model_name=model_name,
        )

    def _next_turn(self, messages: Sequence[ModelMessage]) -> ScriptedTurn:
        self.calls.append(list(messages))
        if self._index >= len(self.turns):
            raise AssertionError(
                f"ScriptedModel exhausted after {self._index} call(s); "
                "extend the turn script."
            )
        turn = self.turns[self._index]
        self._index += 1
        return turn

    def _record_info(self, info: Any) -> None:
        instructions = getattr(info, "instructions", None)
        if isinstance(instructions, str):
            self.instructions_seen.append(instructions)

    @staticmethod
    def _usage_for(turn: ScriptedTurn) -> RequestUsage:
        return RequestUsage(
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            output_reasoning_tokens=turn.reasoning_tokens,
        )

    def _sync_call(self, messages: list[ModelMessage], info: Any) -> ModelResponse:
        self._record_info(info)
        turn = self._next_turn(messages)
        if turn.error is not None:
            raise RuntimeError(turn.error)
        parts: list[Any] = []
        if turn.reasoning:
            parts.append(ThinkingPart(content=turn.reasoning))
        if turn.text:
            parts.append(TextPart(content=turn.text))
        if turn.tool_name is not None:
            parts.append(
                ToolCallPart(
                    tool_name=turn.tool_name,
                    args=turn.tool_arguments,
                    tool_call_id=turn.tool_call_id,
                )
            )
        return ModelResponse(parts=parts, usage=self._usage_for(turn))

    async def _stream_call(self, messages: list[ModelMessage], info: Any):
        self._record_info(info)
        turn = self._next_turn(messages)
        if turn.error is not None:
            raise RuntimeError(turn.error)
        self._pending_usage = self._usage_for(turn)
        if turn.reasoning:
            yield {0: DeltaThinkingPart(content=turn.reasoning)}
        if turn.text:
            yield turn.text
        if turn.tool_name is not None:
            yield {
                0: DeltaToolCall(
                    name=turn.tool_name,
                    json_args=json.dumps(turn.tool_arguments),
                    tool_call_id=turn.tool_call_id,
                )
            }

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: Any,
        model_request_parameters: Any,
        run_context: Any = None,
    ):
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as response:
            scripted_usage = self._pending_usage
            if scripted_usage is not None and isinstance(
                response, FunctionStreamedResponse
            ):
                original_iterator = response._get_event_iterator

                async def _patched_iterator():
                    async for event in original_iterator():
                        yield event
                    response._usage = scripted_usage

                response._get_event_iterator = _patched_iterator
            yield response


def make_scripted_model(
    turns: Sequence[ScriptedTurn],
) -> tuple[ScriptedModel, list[list[ModelMessage]]]:
    """Returns a ``ScriptedModel`` plus the live ``calls`` recording list."""
    model = ScriptedModel(turns)
    return model, model.calls


def make_fake_bundle(
    model: ScriptedModel,
    *,
    model_name: str = "qwen4:Q8",
    provider_name: str = "llama_cpp",
) -> ModelBundle:
    """Builds a lightweight ``ModelBundle`` wrapping a scripted model."""
    return ModelBundle(
        model=model,
        model_name=model_name,
        provider_name=provider_name,
        model_settings=None,
        capabilities=(),
        http_client=httpx2.AsyncClient(),
        config_snapshot={},
    )


def make_scripted_bundle(
    turns: Sequence[ScriptedTurn],
    *,
    model_name: str = "qwen4:Q8",
    provider_name: str = "llama_cpp",
) -> tuple[ScriptedModel, ModelBundle]:
    """Returns a ``ScriptedModel`` plus a ``ModelBundle`` wrapping it."""
    model = ScriptedModel(turns)
    return model, make_fake_bundle(
        model, model_name=model_name, provider_name=provider_name
    )
