"""
Custom scratchpad ``AgentTool``s for the Tau agent harness.

Two factory functions expose the book-generation scratchpad (character notes,
location notes, and prior chapter summaries) as read-only and read+write
``AgentTool``s. All tools are strictly scoped to their ``scratchpad_dir`` —
there is no arbitrary filesystem access.

Scratchpad helpers are imported lazily inside the factories to avoid a
circular import with ``src.generators.scratchpad`` (which itself imports the
LLM layer).
"""

import logging
import pathlib
from collections.abc import Awaitable, Callable, Mapping

from tau_agent.messages import TextContent
from tau_agent.tools import AgentTool, AgentToolResult, ToolExecutionMode
from tau_agent.types import JSONValue

# A tool core receives only the validated JSON arguments and returns a result.
ScratchpadToolCore = Callable[[Mapping[str, JSONValue]], Awaitable[AgentToolResult]]


def _text_result(text: str) -> AgentToolResult:
    """Wraps plain text into an ``AgentToolResult``."""
    return AgentToolResult(content=[TextContent(text=text)])


def _error_result(message: str) -> AgentToolResult:
    """Returns a helpful error result instead of raising uncaught exceptions."""
    logging.warning(f"Scratchpad tool error: {message}")
    return _text_result(f"Error: {message}")


def _require_str(arguments, key: str) -> str | None:
    """Returns a stripped non-empty string argument, or ``None`` if invalid."""
    value = arguments.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _make_scratchpad_tool(
    name: str,
    label: str,
    description: str,
    parameters: dict[str, JSONValue],
    core: ScratchpadToolCore,
    execution_mode: ToolExecutionMode = "parallel",
) -> AgentTool:
    """
    Builds an ``AgentTool`` whose executor debug-logs every invocation and
    delegates to the given ``core`` function.
    """

    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal=None,
        on_update=None,
    ) -> AgentToolResult:
        logging.debug(
            "Invoking scratchpad tool '%s' (call_id=%s, cancellation=%s, updates=%s).",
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


def _available_characters_text(character_dir: pathlib.Path) -> str:
    """Lists available character note filenames for error messages."""
    names = sorted(f.stem for f in character_dir.glob("*.md") if f.name != "summary.md")
    if not names:
        return "No character notes are available yet."
    return "Available characters: " + ", ".join(names)


def _available_locations_text(location_dir: pathlib.Path) -> str:
    """Lists available location note filenames for error messages."""
    names = sorted(f.stem for f in location_dir.glob("*.md") if f.name != "summary.md")
    if not names:
        return "No location notes are available yet."
    return "Available locations: " + ", ".join(names)


_OBJECT_SCHEMA: dict[str, JSONValue] = {"type": "object"}
_NO_PARAMS_SCHEMA: dict[str, JSONValue] = {"type": "object", "properties": {}}


def create_scratchpad_read_tools(scratchpad_dir: pathlib.Path) -> list[AgentTool]:
    """
    Builds read-only scratchpad ``AgentTool``s scoped to ``scratchpad_dir``:

    - ``list_characters``: returns ``character/summary.md``.
    - ``read_character_note``: returns one character's full markdown note.
    - ``list_locations``: returns ``location/summary.md``.
    - ``read_location_note``: returns one location's full markdown note.
    - ``list_chapter_summaries``: lists saved chapter numbers and titles.
    - ``read_chapter_summary``: returns one chapter's summary markdown.
    """
    from src.generators.scratchpad import (
        find_existing_character_file,
        find_existing_location_file,
        get_character_dir,
        get_chapters_dir,
        get_location_dir,
        load_character_summary_text,
        load_location_summary_text,
    )

    scratchpad_dir = pathlib.Path(scratchpad_dir)

    async def list_characters(arguments: Mapping[str, JSONValue]) -> AgentToolResult:
        summary_text = load_character_summary_text(scratchpad_dir)
        if not summary_text:
            return _text_result(
                _available_characters_text(get_character_dir(scratchpad_dir))
            )
        return _text_result(summary_text)

    async def read_character_note(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        name = _require_str(arguments, "name")
        if not name:
            return _error_result(
                "Missing required argument 'name' (string) for read_character_note."
            )
        char_dir = get_character_dir(scratchpad_dir)
        char_file = find_existing_character_file(char_dir, name)
        if char_file is None:
            return _text_result(
                f"No character note found for '{name}'. "
                + _available_characters_text(char_dir)
            )
        return _text_result(char_file.read_text(encoding="utf-8").strip())

    async def list_locations(arguments: Mapping[str, JSONValue]) -> AgentToolResult:
        summary_text = load_location_summary_text(scratchpad_dir)
        if not summary_text:
            return _text_result(
                _available_locations_text(get_location_dir(scratchpad_dir))
            )
        return _text_result(summary_text)

    async def read_location_note(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        name = _require_str(arguments, "name")
        if not name:
            return _error_result(
                "Missing required argument 'name' (string) for read_location_note."
            )
        loc_dir = get_location_dir(scratchpad_dir)
        loc_file = find_existing_location_file(loc_dir, name)
        if loc_file is None:
            return _text_result(
                f"No location note found for '{name}'. "
                + _available_locations_text(loc_dir)
            )
        return _text_result(loc_file.read_text(encoding="utf-8").strip())

    async def list_chapter_summaries(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        chap_dir = get_chapters_dir(scratchpad_dir)
        entries = []
        for f in sorted(chap_dir.glob("chapter_*_summary.md")):
            # chapter_01_Some_Title_summary.md
            stem = f.name[: -len("_summary.md")]
            parts = stem.split("_", 2)
            if len(parts) >= 3 and parts[0] == "chapter":
                entries.append(f"Chapter {int(parts[1])}: {parts[2].replace('_', ' ')}")
            elif len(parts) >= 2 and parts[0] == "chapter":
                try:
                    entries.append(f"Chapter {int(parts[1])}")
                except ValueError:
                    continue
        if not entries:
            return _text_result("No chapter summaries have been saved yet.")
        return _text_result("\n".join(entries))

    async def read_chapter_summary(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        raw_num = arguments.get("chapter_num")
        if not isinstance(raw_num, (str, int, float)):
            return _error_result(
                "Missing or invalid required argument 'chapter_num' (integer) "
                "for read_chapter_summary."
            )
        try:
            chapter_num = int(raw_num)
        except (TypeError, ValueError):
            return _error_result(
                "Missing or invalid required argument 'chapter_num' (integer) "
                "for read_chapter_summary."
            )
        chap_dir = get_chapters_dir(scratchpad_dir)
        matches = sorted(chap_dir.glob(f"chapter_{chapter_num:02d}_*_summary.md"))
        if not matches:
            return _text_result(
                f"No chapter summary found for chapter {chapter_num}. "
                "Use list_chapter_summaries to see saved chapters."
            )
        return _text_result(matches[0].read_text(encoding="utf-8").strip())

    name_schema: dict[str, JSONValue] = {
        "type": "string",
        "description": "Character or location name to look up.",
    }

    return [
        _make_scratchpad_tool(
            name="list_characters",
            label="List Characters",
            description=(
                "List all known characters with their short summaries from the "
                "novel's scratchpad."
            ),
            parameters=_NO_PARAMS_SCHEMA,
            core=list_characters,
        ),
        _make_scratchpad_tool(
            name="read_character_note",
            label="Read Character Note",
            description=(
                "Read the full markdown note (summary, personality, relationship "
                "and story development notes) for one character."
            ),
            parameters={
                **_OBJECT_SCHEMA,
                "properties": {"name": name_schema},
                "required": ["name"],
            },
            core=read_character_note,
        ),
        _make_scratchpad_tool(
            name="list_locations",
            label="List Locations",
            description=(
                "List all known locations with their short summaries from the "
                "novel's scratchpad."
            ),
            parameters=_NO_PARAMS_SCHEMA,
            core=list_locations,
        ),
        _make_scratchpad_tool(
            name="read_location_note",
            label="Read Location Note",
            description=(
                "Read the full markdown note (summary, atmosphere, and story "
                "development notes) for one location."
            ),
            parameters={
                **_OBJECT_SCHEMA,
                "properties": {"name": name_schema},
                "required": ["name"],
            },
            core=read_location_note,
        ),
        _make_scratchpad_tool(
            name="list_chapter_summaries",
            label="List Chapter Summaries",
            description=(
                "List the chapter numbers and titles of all previously written "
                "chapters saved in the scratchpad."
            ),
            parameters=_NO_PARAMS_SCHEMA,
            core=list_chapter_summaries,
        ),
        _make_scratchpad_tool(
            name="read_chapter_summary",
            label="Read Chapter Summary",
            description=(
                "Read the summary of one previously written chapter, given its "
                "chapter number."
            ),
            parameters={
                **_OBJECT_SCHEMA,
                "properties": {
                    "chapter_num": {
                        "type": "integer",
                        "description": "Chapter number (e.g. 1 for chapter one).",
                    }
                },
                "required": ["chapter_num"],
            },
            core=read_chapter_summary,
        ),
    ]


def create_scratchpad_write_tools(
    scratchpad_dir: pathlib.Path, chapter_num: int
) -> tuple[list[AgentTool], dict[str, int]]:
    """
    Builds read+write scratchpad ``AgentTool``s scoped to ``scratchpad_dir``:

    - ``upsert_character_note``: creates or updates one character's note.
    - ``upsert_location_note``: creates or updates one location's note.

    Returns the write tools and a mutable invocation stats dict
    (``{"character_updates": 0, "location_updates": 0}``) that the executors
    increment on each successful write.
    """
    from src.generators.scratchpad import (
        upsert_character_entity,
        upsert_location_entity,
    )

    scratchpad_dir = pathlib.Path(scratchpad_dir)
    stats = {"character_updates": 0, "location_updates": 0}

    async def upsert_character_note(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        name = _require_str(arguments, "name")
        summary = _require_str(arguments, "summary")
        development_note = _require_str(arguments, "development_note")
        if not name or not summary or not development_note:
            return _error_result(
                "upsert_character_note requires non-empty string arguments "
                "'name', 'summary', and 'development_note'."
            )
        try:
            char_file = upsert_character_entity(
                scratchpad_dir, name, summary, development_note, chapter_num
            )
        except Exception as exc:
            return _error_result(f"Failed to upsert character note for '{name}': {exc}")
        stats["character_updates"] += 1
        return _text_result(
            f"Character note for '{name}' saved to scratchpad ({char_file.name})."
        )

    async def upsert_location_note(
        arguments: Mapping[str, JSONValue],
    ) -> AgentToolResult:
        name = _require_str(arguments, "name")
        summary = _require_str(arguments, "summary")
        development_note = _require_str(arguments, "development_note")
        if not name or not summary or not development_note:
            return _error_result(
                "upsert_location_note requires non-empty string arguments "
                "'name', 'summary', and 'development_note'."
            )
        try:
            loc_file = upsert_location_entity(
                scratchpad_dir, name, summary, development_note, chapter_num
            )
        except Exception as exc:
            return _error_result(f"Failed to upsert location note for '{name}': {exc}")
        stats["location_updates"] += 1
        return _text_result(
            f"Location note for '{name}' saved to scratchpad ({loc_file.name})."
        )

    entity_schema: dict[str, JSONValue] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": (
                    "Exact existing name if the entity is already tracked; "
                    "otherwise the full new name."
                ),
            },
            "summary": {
                "type": "string",
                "description": "Updated 1-2 sentence summary of the entity.",
            },
            "development_note": {
                "type": "string",
                "description": (
                    f"Concise notes on what happened to the entity in Chapter "
                    f"{chapter_num} (actions, discoveries, current status)."
                ),
            },
        },
        "required": ["name", "summary", "development_note"],
    }

    tools = [
        _make_scratchpad_tool(
            name="upsert_character_note",
            label="Upsert Character Note",
            description=(
                "Create or update the scratchpad note for a character affected "
                "in this chapter. Use the character's exact existing name when "
                "updating a known character."
            ),
            parameters=entity_schema,
            core=upsert_character_note,
            execution_mode="sequential",
        ),
        _make_scratchpad_tool(
            name="upsert_location_note",
            label="Upsert Location Note",
            description=(
                "Create or update the scratchpad note for a location that "
                "appeared in this chapter. Use the location's exact existing "
                "name when updating a known location."
            ),
            parameters=entity_schema,
            core=upsert_location_note,
            execution_mode="sequential",
        ),
    ]
    return tools, stats
