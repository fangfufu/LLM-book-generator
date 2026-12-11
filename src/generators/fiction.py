"""
Fiction content generation functions backed by per-book or shared-universe
Basic Memory knowledge graphs.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from src.llm import call_llm_api
from src.llm.memory_tools import create_memory_read_tools
from src.memory.book_memory import (
    CategorySpec,
    is_memory_tools_enabled,
    normalise_location_key,
    slugify_category,
    title_case_location_name,
)
from src.utils import sanitize_filename

if TYPE_CHECKING:
    from src.memory.book_memory import BookMemoryStore

FICTION_WRITER_SYSTEM_PROMPT = (
    "You are a celebrated novelist writing a coherent, gripping novel in "
    "British English. Before writing, you use the available Basic Memory "
    "tools (bm_search, bm_context, bm_read, bm_list, bm_find) to inspect "
    "character dossiers, locations, lore, plot threads, and prior chapter "
    "summaries so every chapter stays consistent with established canon, "
    "personalities, relationships, and settings. You follow the user's "
    "chapter instructions exactly and output only polished chapter prose."
)


def generate_overall_story(
    config: dict[str, Any],
    writing_tone: str = "",
    universe_context: str = "",
) -> str | None:
    """Generates the overall story for a fiction book."""
    logging.info("Generating overall story...")
    main_topic = config.get("generation_params", {}).get(
        "main_topic", "[No Main Topic Provided]"
    )
    setting = config.get("generation_params", {}).get(
        "setting", "[No Setting Provided]"
    )

    universe_block = ""
    if universe_context and universe_context.strip():
        universe_block = (
            "\nThis book takes place in an established shared universe. "
            "Respect its canon, returning characters, locations, and prior "
            "book events while telling a distinct new story:\n"
            "--- SHARED UNIVERSE CONTEXT ---\n"
            f"{universe_context.strip()}\n"
            "--- END SHARED UNIVERSE CONTEXT ---\n"
        )

    prompt = f"""
Based on the main topic '{main_topic}', a setting described as:
"{setting}".
{universe_block}
Write a detailed overall story of about 2000 words.
This story will serve as the master plot for the entire book.
Do not include chapter headings in the output.
The writing tone should be: {writing_tone}.
Output only the story text. Do not add introductory text.
Output in British English.
"""
    story_text = call_llm_api(prompt, config, cache_prefix="overall_story")

    if story_text:
        cleaned_story = story_text.strip()
        if cleaned_story:
            logging.info("Successfully generated overall story.")
            return cleaned_story
        logging.error("Generated overall story was empty after cleaning.")
        return None
    logging.error("Failed to generate overall story via API.")
    return None


def generate_universe_taxonomy(
    config: dict[str, Any], overall_story: str
) -> list[CategorySpec]:
    """
    Asks the LLM to propose 2–5 genre-appropriate universe categories beyond
    core ``characters`` and ``locations`` based on the master plot and setting.
    """
    if not overall_story:
        return []
    logging.info("Generating genre-appropriate universe taxonomy categories...")
    gen_params = config.get("generation_params", {})
    main_topic = gen_params.get("main_topic", "")
    setting = gen_params.get("setting", "")

    prompt = f"""
Based on this fiction premise and master plot:
- Main Topic: '{main_topic}'
- Setting: "{setting}"

--- STORY START ---
{overall_story}
--- STORY END ---

We already track `characters` and `locations` as core story-bible categories.
Propose 2 to 5 additional genre-appropriate knowledge-graph categories for this
story's universe (for example: `organisations`, `operations`, `artefacts`,
`factions`, `magic-systems`, `technology`, `plot-threads`, `lore`).

Format each category on its own Markdown bullet line strictly as:
* **folder-slug** (type: singular-type): Short 1-sentence description. [tags: tag1, tag2, tag3]

Output only the Markdown bullet list. Do not add introductory text.
Output in British English.
"""
    response = call_llm_api(prompt, config, cache_prefix="universe_taxonomy")
    if not response:
        logging.warning(
            "Failed to generate universe taxonomy; using core categories only."
        )
        return []

    categories: list[CategorySpec] = []
    seen: set[str] = {"characters", "locations", "books"}
    pattern = re.compile(
        r"^[\*\-]\s*\*\*([a-zA-Z0-9_\-\s]+)\*\*\s*"
        r"(?:\(type:\s*([a-zA-Z0-9_\-\s]+)\))?\s*:\s*(.+)$"
    )
    for line in response.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        folder = slugify_category(match.group(1))
        if not folder or folder in seen:
            continue
        seen.add(folder)
        raw_type = match.group(2) or folder.rstrip("s") or folder
        note_type = slugify_category(raw_type)
        rest = match.group(3).strip()
        example_tags: tuple[str, ...] = ()
        tag_match = re.search(r"\[tags:\s*([^\]]+)\]\s*$", rest, re.IGNORECASE)
        if tag_match:
            example_tags = tuple(
                slugify_category(t) for t in tag_match.group(1).split(",") if t.strip()
            )
            rest = rest[: tag_match.start()].strip()
        categories.append(
            CategorySpec(
                folder=folder,
                note_type=note_type,
                description=rest or f"Universe notes for {folder}.",
                example_tags=example_tags,
            )
        )
        if len(categories) >= 5:
            break

    logging.info(
        "Proposed %d additional universe taxonomy categories: %s",
        len(categories),
        ", ".join(c.folder for c in categories) or "none",
    )
    return categories


def generate_fiction_chapter_outline(
    config: dict[str, Any],
    overall_story: str,
    character_context: str = "",
    location_context: str = "",
    fiction_chapter_count: int = 20,
    writing_tone: str = "",
) -> list[dict[str, str]] | None:
    """Generates a list of chapter titles and summaries for a fiction book."""
    logging.info("Generating fiction chapter outline (titles and summaries)...")
    prompt = f"""
Based on the following overall story:
--- STORY START ---
{overall_story}
--- STORY END ---

And the following characters:
{character_context}

And the following locations:
{location_context}

Break down the story into {fiction_chapter_count} chapters. For each chapter,
provide a title and a one-paragraph summary.
The chapters should logically follow the progression of the story.
The writing tone for the summaries should be: {writing_tone}.

Format the output as a numbered list of chapters. For each chapter, provide the
title and then the summary.
Example:
1.  **Chapter Title One:** A one-paragraph summary of the first chapter.
2.  **Chapter Title Two:** A one-paragraph summary of the second chapter.

Output only the list of chapters. Do not add any introductory text.
Output in British English.
"""
    outline_text = call_llm_api(prompt, config, cache_prefix="fiction_chapter_outline")

    if outline_text:
        chapters: list[dict[str, str]] = []
        pattern = re.compile(r"^\d+\.\s+\*\*(.*?):\*\*\s*(.*)", re.MULTILINE)
        for match in pattern.finditer(outline_text):
            title = match.group(1).strip()
            summary = match.group(2).strip()
            if title and summary:
                chapters.append({"title": title, "summary": summary})

        if chapters:
            logging.info("Successfully generated %d chapter outlines.", len(chapters))
            return chapters
        logging.error(
            "Could not parse chapter outline from API response: %s",
            outline_text,
        )
        return None
    logging.error("Failed to generate fiction chapter outline via API.")
    return None


def generate_fiction_chapter(
    config: dict[str, Any],
    previous_chapters_summary: str,
    chapter_title: str,
    chapter_summary: str,
    character_summary: str = "",
    location_summary: str = "",
    writing_tone: str = "",
    chapter_num: int = 1,
    book_memory: BookMemoryStore | None = None,
) -> str:
    """
    Generates the content of a single fiction chapter in one pass.

    When ``book_memory`` is provided and ``api_settings.enable_memory_tools``
    is enabled, runs a single agentic Tau harness session equipped with
    read-only Basic Memory ``AgentTool``s (``bm_list``, ``bm_find``,
    ``bm_search``, ``bm_read``, ``bm_context``). Otherwise, falls back to a
    single-turn cached prompt with statically retrieved context notes.
    """
    logging.info("Generating Chapter %d: '%s'...", chapter_num, chapter_title)
    enable_tools = is_memory_tools_enabled(config)

    if book_memory is not None and enable_tools:
        read_tools = create_memory_read_tools(book_memory)
        taxonomy_text = book_memory.format_taxonomy_for_prompt()
        other_concepts = book_memory.build_other_concepts_overview()
        other_block = (
            f"\n--- Other Universe Concepts ---\n{other_concepts}\n"
            "--- End Other Universe Concepts ---\n"
            if other_concepts
            else ""
        )
        prompt = f"""
Write the next chapter of '{book_memory.book_title}' based on the context below.

--- Summary of Previous Chapters ---
{previous_chapters_summary}
--- End Summary of Previous Chapters ---

--- Current Chapter ---
Chapter Number: {chapter_num}
Title: {chapter_title}
Summary: {chapter_summary}
--- End Current Chapter ---

--- Characters Overview ---
{character_summary}
--- End Characters Overview ---

--- Locations Overview ---
{location_summary}
--- End Locations Overview ---
{other_block}
--- Universe Categories ---
{taxonomy_text}
--- End Universe Categories ---

Writing Tone: {writing_tone}

Before writing, use the available Basic Memory read tools (`bm_read`,
`bm_search`, `bm_context`, `bm_find`, `bm_list`) to inspect detailed dossiers,
linked plot threads, factions/lore, and prior chapter summaries (stored under
`{book_memory.chapters_folder}/`, or prior books under `books/`) relevant to
this chapter so the prose stays consistent with established canon, voices,
relationships, and settings.

Then write the full content of this chapter:
- The chapter must logically and narratively continue from the previous chapter.
- Write about 2000 words.
- Avoid repeating the structure and content of the previous chapter.
- Output *only* the text content for this chapter as your final message.
- Do *not* include the main chapter title in the output itself. Start directly
  with the chapter's content.
- Format the output using standard Markdown (paragraphs, lists, bold, italics).
- Write the entire output in British English.
"""
        content = call_llm_api(
            prompt,
            config,
            system_prompt=FICTION_WRITER_SYSTEM_PROMPT,
            tools=read_tools,
            use_cache=False,
        )
    else:
        retrieved_notes = ""
        if book_memory is not None:
            retrieved_notes = book_memory.retrieve_chapter_context(
                chapter_title, chapter_summary
            )
            logging.info(
                "Chapter %d statically retrieved Basic Memory context (%d chars).",
                chapter_num,
                len(retrieved_notes),
            )

        prompt = f"""
You are a fiction writer. Your task is to write a single chapter of a book.

Here is the context for your writing:

--- Summary of Previous Chapters ---
{previous_chapters_summary}
--- End Summary of Previous Chapters ---

--- Current Chapter ---
Title: {chapter_title}
Summary: {chapter_summary}
--- End Current Chapter ---

--- Characters Overview ---
{character_summary}
--- End Characters Overview ---

--- Locations Overview ---
{location_summary}
--- End Locations Overview ---

{retrieved_notes}

Writing Tone: {writing_tone}

Based on all the context provided, write the full content of the current
chapter.

Instructions:
- The chapter must logically and narratively continue from the previous chapter.
- Ensure characters behave consistently with their personalities, backgrounds,
  voice, and motivations.
- Ensure locations and environments are vividly depicted with their specific
  details and atmosphere.
- Write about 2000 words.
- Avoid repeating the structure and content of the previous chapter.
- Output *only* the text content for this chapter.
- Do *not* include the main chapter title in the output itself. Start directly
  with the chapter's content.
- Format the output using standard Markdown (paragraphs, lists, bold, italics).
- Write the entire output in British English.
"""
        cache_prefix = (
            f"fiction_chapter_{chapter_num:02d}_"
            f"{sanitize_filename(chapter_title, max_length=30)}"
        )
        content = call_llm_api(prompt, config, cache_prefix=cache_prefix)

    return (
        content
        if content
        else f"**Content generation failed for Chapter '{chapter_title}'.**"
    )


def generate_location_list(
    config: dict[str, Any],
    overall_story: str,
    existing_locations_context: str = "",
) -> list[dict[str, str]] | None:
    """Generates a deduplicated list of physical locations from the story."""
    logging.info("Attempting to generate location list...")

    if not overall_story:
        logging.error(
            "Cannot generate location list: 'overall_story' is missing. Skipping."
        )
        return None

    existing_block = ""
    if existing_locations_context and existing_locations_context.strip():
        existing_block = (
            "\nExisting locations already established in this shared universe "
            "(reuse their exact canonical names when they appear; add newly "
            "introduced locations as well):\n"
            f"{existing_locations_context.strip()}\n"
        )

    prompt = f"""
Based on the following overall story:
--- STORY START ---
{overall_story}
--- STORY END ---
{existing_block}
Generate a list of physical locations that appear in this story.
For each location, provide its name and a brief description of its significance
within the story.

Format the output as a Markdown bulleted list. Each location should be an item.
Start the item with the location's name in bold, followed by a colon, and then
the description.

Example:
*   **Location Name One:** A brief description of this location's role or significance.
*   **Another Location:** Its description and connection to the story.

Provide *only* the Markdown list of physical locations. Do not add introductory
text.
Output in British English.
"""

    location_list_text = call_llm_api(prompt, config, cache_prefix="location_list")

    if location_list_text:
        cleaned_text = location_list_text.strip()
        locations: list[dict[str, str]] = []
        for line in cleaned_text.split("\n"):
            line = line.strip()
            match = re.match(r"^\*\s*\*\*(.*?)\*\*:\s*(.*)", line)
            if match:
                name = match.group(1).strip()
                description = match.group(2).strip()
                if name and description:
                    locations.append({"name": name, "description": description})
            elif line.startswith("* "):
                parts = line[2:].split(":", 1)
                if len(parts) == 2 and parts[0].strip():
                    name = parts[0].strip()
                    description = parts[1].strip()
                    locations.append({"name": name, "description": description})

        if locations:
            deduped_locations: list[dict[str, str]] = []
            seen_keys: set[str] = set()
            for loc in locations:
                key = normalise_location_key(loc["name"])
                if key and key not in seen_keys:
                    seen_keys.add(key)
                    canon_name = title_case_location_name(loc["name"])
                    deduped_locations.append(
                        {"name": canon_name, "description": loc["description"]}
                    )
            logging.info(
                "Successfully generated and parsed %d locations.",
                len(deduped_locations),
            )
            return deduped_locations
        logging.error(
            "Could not parse location list from API response. Response:\n%s",
            cleaned_text,
        )
        return None
    logging.error("Failed to generate location list via API.")
    return None


def summarize_fiction_chapter(
    config: dict[str, Any],
    chapter_title: str,
    chapter_content: str,
    writing_tone: str = "",
) -> str | None:
    """Summarises the content of a fiction chapter."""
    logging.info("Summarising content for chapter '%s'...", chapter_title)
    tone_hint = f"\nWriting tone: {writing_tone}" if writing_tone else ""

    prompt = f"""
The following is the full text of a chapter titled '{chapter_title}'.{tone_hint}
--- CHAPTER CONTENT START ---
{chapter_content}
--- CHAPTER CONTENT END ---

Your task is to summarise this chapter in a short paragraph.
The summary should capture the key events, character developments, and plot
advancements.

Output only the summary paragraph. Do not add any introductory text.
Output in British English.
"""
    cache_prefix = f"fiction_summary_{sanitize_filename(chapter_title, max_length=40)}"
    summary = call_llm_api(prompt, config, cache_prefix=cache_prefix)

    if summary:
        cleaned_summary = summary.strip()
        if cleaned_summary:
            logging.info(
                "Successfully generated summary for chapter '%s'.",
                chapter_title,
            )
            return cleaned_summary
    logging.error("Failed to generate summary for chapter '%s'.", chapter_title)
    return None
