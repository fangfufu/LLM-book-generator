"""Helpers for building flat-schema ``pydantic-ai`` tools from raw JSON schemas.

All book-pipeline and Basic Memory tools keep their hand-written flat-primitive
JSON schemas (no ``$defs``, ``$ref``, ``anyOf``, or ``oneOf``) so smaller local
``llama.cpp`` / Ollama models can consume them reliably. ``Tool.from_schema``
passes the schema through verbatim.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from pydantic_ai.tools import Tool


def make_flat_tool(
    *,
    name: str,
    description: str,
    parameters: Mapping[str, Any],
    execute_fn: Callable[[Mapping[str, Any]], Awaitable[str]],
    sequential: bool = True,
) -> Tool[Any]:
    """
    Wraps ``execute_fn`` into a ``Tool`` backed by the flat JSON schema.

    ``execute_fn`` receives the raw keyword arguments as a mapping and returns
    the tool result text. ``sequential=True`` prevents Pydantic AI from
    running parallel instances of the tool (required for vault writes).
    """

    async def _runner(**kwargs: Any) -> str:
        return await execute_fn(kwargs)

    return Tool.from_schema(
        function=_runner,
        name=name,
        description=description,
        json_schema=dict(parameters),
        takes_ctx=False,
        sequential=sequential,
    )


def tool_parameters(tool: Tool[Any]) -> dict[str, Any]:
    """Returns a copy of the tool's raw JSON schema (for tests/inspection)."""
    return dict(tool.function_schema.json_schema)
