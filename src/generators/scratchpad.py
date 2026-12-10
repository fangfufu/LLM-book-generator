"""
This module manages the scratchpad system for book generation.
It maintains character and location notes in dedicated markdown files,
short summaries, and chapter drafts, enabling state tracking and resumption
upon interruption.
"""

import hashlib
import logging
import pathlib
import re

from src.llm.api import call_llm_api
from src.llm.provider import get_configured_model_name
from src.llm.tools import create_scratchpad_read_tools, create_scratchpad_write_tools
from src.utils import sanitize_filename


def get_scratchpad_dir(config: dict) -> pathlib.Path:
    """
    Computes and creates the topic- and model-specific scratchpad directory.
    Uses the same subfolder naming scheme as api_cache (<sanitized_model_name>/<topic_dir_name>).
    """
    if "scratchpad_dir_resolved" in config and isinstance(
        config["scratchpad_dir_resolved"], pathlib.Path
    ):
        return config["scratchpad_dir_resolved"]

    api_settings = config.get("api_settings", {})
    generation_params = config.get("generation_params", {})
    main_topic = generation_params.get("main_topic", "untitled_topic")

    sanitized_topic = sanitize_filename(main_topic, 64)
    topic_hash = hashlib.sha1(main_topic.encode("utf-8")).hexdigest()[:8]
    topic_dir_name = f"{sanitized_topic}_{topic_hash}"

    model_name = get_configured_model_name(config)
    sanitized_model_name = sanitize_filename(model_name, 30)

    base_scratchpad_dir = (
        api_settings.get("base_scratchpad_dir")
        or config.get("base_scratchpad_dir")
        or config.get("scratchpad_dir")
        or "scratchpad"
    )

    scratchpad_dir = (
        pathlib.Path(base_scratchpad_dir) / sanitized_model_name / topic_dir_name
    )
    scratchpad_dir.mkdir(parents=True, exist_ok=True)
    config["scratchpad_dir"] = str(scratchpad_dir)
    config["scratchpad_dir_resolved"] = scratchpad_dir
    return scratchpad_dir


def get_character_dir(scratchpad_dir: pathlib.Path) -> pathlib.Path:
    """Returns the character subfolder inside scratchpad."""
    char_dir = scratchpad_dir / "character"
    char_dir.mkdir(parents=True, exist_ok=True)
    return char_dir


def get_location_dir(scratchpad_dir: pathlib.Path) -> pathlib.Path:
    """Returns the location subfolder inside scratchpad."""
    loc_dir = scratchpad_dir / "location"
    loc_dir.mkdir(parents=True, exist_ok=True)
    return loc_dir


def get_chapters_dir(scratchpad_dir: pathlib.Path) -> pathlib.Path:
    """Returns the chapters subfolder inside scratchpad."""
    chap_dir = scratchpad_dir / "chapters"
    chap_dir.mkdir(parents=True, exist_ok=True)
    return chap_dir


def has_initialized_scratchpad(scratchpad_dir: pathlib.Path) -> bool:
    """Checks if character and location summaries exist and are populated."""
    char_summary_file = get_character_dir(scratchpad_dir) / "summary.md"
    loc_summary_file = get_location_dir(scratchpad_dir) / "summary.md"

    if char_summary_file.exists() and loc_summary_file.exists():
        char_text = char_summary_file.read_text(encoding="utf-8").strip()
        loc_text = loc_summary_file.read_text(encoding="utf-8").strip()
        return bool(char_text and loc_text)
    return False


def normalize_location_key(name: str) -> str:
    """
    Normalizes a location name or filename stem to a canonical lookup key.
    Handles leading articles (The, A, An), case differences, underscores,
    hyphens, extra spaces, and punctuation.
    """
    if not name:
        return ""
    # Strip extension if passed (.md)
    s = re.sub(r"\.md$", "", str(name).strip(), flags=re.IGNORECASE)
    # Strip markdown bold/italics, quotes
    s = s.strip("*_`'\"")
    # Replace underscores, hyphens, and slashes with spaces
    s = re.sub(r"[_\-/]+", " ", s)
    # Remove common punctuation
    s = re.sub(r"[.,;:!?'\"`\(\)\[\]\{\}]", "", s)
    # Collapse whitespace and lowercase
    s = re.sub(r"\s+", " ", s).strip().lower()
    # Strip leading articles ('the', 'a', 'an')
    stripped = re.sub(r"^(?:the|a|an)\s+", "", s)
    if stripped:
        return stripped.strip()
    return s.strip()


def canonicalize_location_name(name: str) -> str:
    """
    Returns a clean, canonical display name for a location.
    Removes leading articles ('The', 'A', 'An') and normalizes whitespace/underscores.
    """
    if not name:
        return ""
    s = re.sub(r"\.md$", "", str(name).strip(), flags=re.IGNORECASE)
    s = s.strip("*_`'\"")
    # Strip leading article if followed by more text
    m = re.match(r"^(?:the|a|an)[_\s]+(.+)$", s, flags=re.IGNORECASE)
    if m and m.group(1).strip():
        s = m.group(1).strip()
    s = re.sub(r"_+", " ", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def title_case_location_name(name: str) -> str:
    """
    Formats a location name into Title Case, preserving existing uppercase acronyms.
    e.g. 'victorian service tunnels' -> 'Victorian Service Tunnels'
    'the victorian service tunnels' -> 'Victorian Service Tunnels'
    """
    cleaned = canonicalize_location_name(name)
    words = cleaned.split(" ")
    formatted_words = []
    for w in words:
        if not w:
            continue
        # Preserve acronyms like MI6, UK, HQ
        if w.isupper() and len(w) > 1:
            formatted_words.append(w)
        else:
            formatted_words.append(w[:1].upper() + w[1:])
    return " ".join(formatted_words)


def find_existing_character_file(
    char_dir: pathlib.Path, name: str
) -> pathlib.Path | None:
    """Finds an existing markdown file in char_dir matching character name."""
    if not char_dir.exists() or not name:
        return None
    safe_name = sanitize_filename(name, max_length=50)
    exact_file = char_dir / f"{safe_name}.md"
    if exact_file.is_file() and exact_file.name != "summary.md":
        return exact_file

    def _char_key(s: str) -> str:
        return re.sub(r"[^\w]+", " ", str(s)).strip().lower()

    target_k = _char_key(name)
    if not target_k:
        return None
    for f in char_dir.glob("*.md"):
        if f.name == "summary.md":
            continue
        if _char_key(f.stem) == target_k:
            return f
    return None


def find_existing_location_file(
    loc_dir: pathlib.Path, name: str
) -> pathlib.Path | None:
    """
    Finds an existing markdown file in loc_dir that matches the given location name.
    Matches by exact filename, canonicalized name, or normalized location key.
    Also handles parenthetical variants (e.g. 'Location (Details)' vs 'Location').
    """
    if not loc_dir.exists() or not name:
        return None

    # 1. Exact sanitized filename match
    safe_name = sanitize_filename(name, max_length=50)
    exact_file = loc_dir / f"{safe_name}.md"
    if exact_file.is_file() and exact_file.name != "summary.md":
        return exact_file

    # 2. Canonical title-cased filename match
    canon_title = title_case_location_name(name)
    canon_safe = sanitize_filename(canon_title, max_length=50)
    canon_file = loc_dir / f"{canon_safe}.md"
    if canon_file.is_file() and canon_file.name != "summary.md":
        return canon_file

    target_key = normalize_location_key(name)
    if not target_key:
        return None

    all_files = [f for f in loc_dir.glob("*.md") if f.name != "summary.md"]

    # 3. Match by normalized key across existing files
    for f in all_files:
        if normalize_location_key(f.stem) == target_key:
            return f

    # 4. Check if title inside file matches target_key
    for f in all_files:
        try:
            content = f.read_text(encoding="utf-8")
            title_match = re.search(r"^#\s*(.+)$", content, re.MULTILINE)
            if title_match:
                title = title_match.group(1).strip()
                if normalize_location_key(title) == target_key:
                    return f
        except Exception:
            continue

    # 5. Check if query has parenthetical suffix matching an existing base
    query_base = re.sub(r"\s*\([^)]*\)$", "", name).strip()
    query_base_key = normalize_location_key(query_base)
    if query_base_key and query_base_key != target_key:
        for f in all_files:
            if normalize_location_key(f.stem) == query_base_key:
                return f

    # 6. Check if an existing file has parenthetical suffix matching query
    for f in all_files:
        f_base = re.sub(r"\s*\([^)]*\)$", "", f.stem).strip()
        f_base_key = normalize_location_key(f_base)
        if f_base_key == target_key:
            return f

    return None


def init_scratchpad(
    scratchpad_dir: pathlib.Path,
    character_list: list[dict[str, str]] | None,
    location_list: list[dict[str, str]] | None,
):
    """
    Initializes the scratchpad folder structure with separate markdown files
    for each character and location, plus short summary.md files.
    """
    char_dir = get_character_dir(scratchpad_dir)
    loc_dir = get_location_dir(scratchpad_dir)
    get_chapters_dir(scratchpad_dir)

    # Initialize characters
    char_summary_lines = ["# Characters Summary\n"]
    if character_list:
        seen_char_keys = set()
        for char in character_list:
            name = char.get("name", "").strip()
            desc = char.get("description", "").strip()
            if not name:
                continue

            k = re.sub(r"[^\w]+", " ", name).strip().lower()
            if k in seen_char_keys:
                continue
            seen_char_keys.add(k)

            char_summary_lines.append(f"* **{name}**: {desc}")
            char_file = find_existing_character_file(char_dir, name)
            if not char_file:
                char_file = char_dir / f"{sanitize_filename(name, max_length=50)}.md"
            if not char_file.exists():
                char_content = f"""# {name}

## Short Summary
{desc}

## Character Notes & Development
- **Role & Significance:** {desc}
- **Status:** Active
- **Key Relationships & Traits:** Consistent with story background.
- **Story Developments:**
  - Initial introduction.
"""
                char_file.write_text(char_content, encoding="utf-8")
                logging.info(f"Created scratchpad character note: {char_file.name}")

    char_summary_path = char_dir / "summary.md"
    if (
        not char_summary_path.exists()
        or not char_summary_path.read_text(encoding="utf-8").strip()
    ):
        char_summary_path.write_text(
            "\n".join(char_summary_lines) + "\n", encoding="utf-8"
        )
        logging.info(
            f"Initialized character summary in scratchpad: {char_summary_path}"
        )

    # Initialize locations
    loc_summary_lines = ["# Locations Summary\n"]
    if location_list:
        seen_loc_keys = set()
        for loc in location_list:
            name = loc.get("name", "").strip()
            desc = loc.get("description", "").strip()
            if not name:
                continue

            loc_key = normalize_location_key(name)
            if loc_key in seen_loc_keys:
                continue
            seen_loc_keys.add(loc_key)

            canon_name = title_case_location_name(name)
            loc_summary_lines.append(f"* **{canon_name}**: {desc}")
            loc_file = find_existing_location_file(loc_dir, name)
            if not loc_file:
                safe_name = sanitize_filename(canon_name, max_length=50)
                loc_file = loc_dir / f"{safe_name}.md"
            if not loc_file.exists():
                loc_content = f"""# {canon_name}

## Short Summary
{desc}

## Location Details & Atmosphere
- **Significance:** {desc}
- **Atmosphere & Features:** Key physical setting in the narrative.
- **Story Developments:**
  - Initial introduction.
"""
                loc_file.write_text(loc_content, encoding="utf-8")
                logging.info(f"Created scratchpad location note: {loc_file.name}")

    loc_summary_path = loc_dir / "summary.md"
    if (
        not loc_summary_path.exists()
        or not loc_summary_path.read_text(encoding="utf-8").strip()
    ):
        loc_summary_path.write_text(
            "\n".join(loc_summary_lines) + "\n", encoding="utf-8"
        )
        logging.info(f"Initialized location summary in scratchpad: {loc_summary_path}")


def load_character_summary_text(scratchpad_dir: pathlib.Path) -> str:
    """Loads the character summary markdown text."""
    summary_file = get_character_dir(scratchpad_dir) / "summary.md"
    if summary_file.exists():
        return summary_file.read_text(encoding="utf-8").strip()
    return ""


def load_location_summary_text(scratchpad_dir: pathlib.Path) -> str:
    """Loads the location summary markdown text."""
    summary_file = get_location_dir(scratchpad_dir) / "summary.md"
    if summary_file.exists():
        return summary_file.read_text(encoding="utf-8").strip()
    return ""


def load_characters_from_scratchpad(
    scratchpad_dir: pathlib.Path,
) -> list[dict[str, str]]:
    """Loads character list from character/summary.md or character markdown files."""
    summary_text = load_character_summary_text(scratchpad_dir)
    characters = []
    seen_keys = set()
    if summary_text:
        for line in summary_text.splitlines():
            line = line.strip()
            match = re.match(r"^[\*\-]\s*\*\*(.*?)\*\*:\s*(.*)", line)
            if match:
                raw_name = match.group(1).strip()
                k = re.sub(r"[^\w]+", " ", raw_name).strip().lower()
                if k and k not in seen_keys:
                    seen_keys.add(k)
                    characters.append(
                        {
                            "name": raw_name,
                            "description": match.group(2).strip(),
                        }
                    )

    if not characters:
        char_dir = get_character_dir(scratchpad_dir)
        for f in sorted(char_dir.glob("*.md")):
            if f.name == "summary.md":
                continue
            k = re.sub(r"[^\w]+", " ", f.stem).strip().lower()
            if k in seen_keys:
                continue
            seen_keys.add(k)
            content = f.read_text(encoding="utf-8")
            name_match = re.search(r"^#\s*(.+)$", content, re.MULTILINE)
            summary_match = re.search(r"##\s*Short Summary\s*\n+([^\n#]+)", content)
            name = name_match.group(1).strip() if name_match else f.stem
            desc = summary_match.group(1).strip() if summary_match else ""
            characters.append({"name": name, "description": desc})

    return characters


def load_locations_from_scratchpad(
    scratchpad_dir: pathlib.Path,
) -> list[dict[str, str]]:
    """Loads location list from location/summary.md or location markdown files."""
    summary_text = load_location_summary_text(scratchpad_dir)
    locations = []
    seen_keys = set()
    if summary_text:
        for line in summary_text.splitlines():
            line = line.strip()
            match = re.match(r"^[\*\-]\s*\*\*(.*?)\*\*:\s*(.*)", line)
            if match:
                raw_name = match.group(1).strip()
                k = normalize_location_key(raw_name)
                if k and k not in seen_keys:
                    seen_keys.add(k)
                    locations.append(
                        {
                            "name": title_case_location_name(raw_name),
                            "description": match.group(2).strip(),
                        }
                    )

    if not locations:
        loc_dir = get_location_dir(scratchpad_dir)
        for f in sorted(loc_dir.glob("*.md")):
            if f.name == "summary.md":
                continue
            k = normalize_location_key(f.stem)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            content = f.read_text(encoding="utf-8")
            name_match = re.search(r"^#\s*(.+)$", content, re.MULTILINE)
            summary_match = re.search(r"##\s*Short Summary\s*\n+([^\n#]+)", content)
            name = name_match.group(1).strip() if name_match else f.stem
            desc = summary_match.group(1).strip() if summary_match else ""
            locations.append(
                {"name": title_case_location_name(name), "description": desc}
            )

    return locations


def detect_relevant_entities(
    scratchpad_dir: pathlib.Path,
    chapter_title: str,
    chapter_summary: str,
    chapter_text: str,
) -> tuple[list[str], list[str]]:
    """
    Detects which characters and locations from the scratchpad are featured or referenced
    in the chapter summary or draft.
    """
    all_characters = load_characters_from_scratchpad(scratchpad_dir)
    all_locations = load_locations_from_scratchpad(scratchpad_dir)

    search_corpus = f"{chapter_title}\n{chapter_summary}\n{chapter_text}".lower()

    detected_chars = []
    seen_char_keys = set()
    for char in all_characters:
        name = char.get("name", "").strip()
        if not name:
            continue
        k = re.sub(r"[^\w]+", " ", name).strip().lower()
        if k in seen_char_keys:
            continue

        matched = False
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", search_corpus):
            matched = True
        else:
            tokens = [t for t in re.split(r"\s+", name) if len(t) > 3]
            if any(
                re.search(r"\b" + re.escape(t.lower()) + r"\b", search_corpus)
                for t in tokens
            ):
                matched = True

        if matched:
            seen_char_keys.add(k)
            detected_chars.append(name)

    detected_locs = []
    seen_loc_keys = set()
    for loc in all_locations:
        name = loc.get("name", "").strip()
        if not name:
            continue
        k = normalize_location_key(name)
        if k in seen_loc_keys:
            continue

        matched = False
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", search_corpus):
            matched = True
        elif k and re.search(r"\b" + re.escape(k) + r"\b", search_corpus):
            matched = True
        else:
            tokens = [t for t in re.split(r"\s+", k) if len(t) > 3]
            if any(
                re.search(r"\b" + re.escape(t.lower()) + r"\b", search_corpus)
                for t in tokens
            ):
                matched = True

        if matched:
            seen_loc_keys.add(k)
            detected_locs.append(name)

    # Fallback if detection found nothing
    if not detected_chars and all_characters:
        detected_chars = [c["name"] for c in all_characters[:4] if c.get("name")]
    if not detected_locs and all_locations:
        detected_locs = [loc["name"] for loc in all_locations[:3] if loc.get("name")]

    return detected_chars, detected_locs


def load_specific_character_notes(
    scratchpad_dir: pathlib.Path, character_names: list[str]
) -> str:
    """Loads and formats specific character markdown files for prompt injection."""
    char_dir = get_character_dir(scratchpad_dir)
    notes_blocks = []
    seen_files = set()

    for name in character_names:
        char_file = find_existing_character_file(char_dir, name)
        if char_file and char_file.exists():
            if char_file in seen_files:
                continue
            seen_files.add(char_file)
            content = char_file.read_text(encoding="utf-8").strip()
            notes_blocks.append(content)
        else:
            notes_blocks.append(f"# {name}\nNo detailed notes recorded yet.")

    if not notes_blocks:
        return ""

    joined_notes = "\n\n---\n\n".join(notes_blocks)
    return f"""--- Specific Character Notes (from Scratchpad) ---
{joined_notes}
--- End Specific Character Notes ---"""


def load_specific_location_notes(
    scratchpad_dir: pathlib.Path, location_names: list[str]
) -> str:
    """Loads and formats specific location markdown files for prompt injection."""
    loc_dir = get_location_dir(scratchpad_dir)
    notes_blocks = []
    seen_files = set()

    for name in location_names:
        loc_file = find_existing_location_file(loc_dir, name)
        if loc_file and loc_file.exists():
            if loc_file in seen_files:
                continue
            seen_files.add(loc_file)
            content = loc_file.read_text(encoding="utf-8").strip()
            notes_blocks.append(content)
        else:
            canon_name = title_case_location_name(name)
            notes_blocks.append(f"# {canon_name}\nNo detailed notes recorded yet.")

    if not notes_blocks:
        return ""

    joined_notes = "\n\n---\n\n".join(notes_blocks)
    return f"""--- Specific Location Notes (from Scratchpad) ---
{joined_notes}
--- End Specific Location Notes ---"""


def save_chapter_content(
    scratchpad_dir: pathlib.Path,
    chapter_num: int,
    chapter_title: str,
    content: str,
):
    """Saves a completed single-pass chapter to scratchpad/chapters."""
    chap_dir = get_chapters_dir(scratchpad_dir)
    safe_title = sanitize_filename(chapter_title, max_length=40)
    file_path = chap_dir / f"chapter_{chapter_num:02d}_{safe_title}.md"
    file_path.write_text(content, encoding="utf-8")
    logging.info(f"Saved Chapter {chapter_num} content to scratchpad: {file_path.name}")


def save_chapter_summary(
    scratchpad_dir: pathlib.Path,
    chapter_num: int,
    chapter_title: str,
    summary: str,
):
    """Saves a chapter's final summary to scratchpad/chapters."""
    chap_dir = get_chapters_dir(scratchpad_dir)
    safe_title = sanitize_filename(chapter_title, max_length=40)
    file_path = chap_dir / f"chapter_{chapter_num:02d}_{safe_title}_summary.md"
    file_path.write_text(summary, encoding="utf-8")
    logging.info(f"Saved Chapter {chapter_num} summary to scratchpad: {file_path.name}")


def load_chapter_from_scratchpad(
    scratchpad_dir: pathlib.Path, chapter_num: int
) -> dict[str, str] | None:
    """
    Checks if a completed chapter already exists in scratchpad.
    Prefers single-pass ``chapter_NN_*.md`` files and falls back to legacy
    ``*_pass2.md`` files for backward compatibility.
    Returns a dict with 'content' and 'summary' if found, enabling resumption upon interruption.
    """
    chap_dir = get_chapters_dir(scratchpad_dir)
    candidates = [
        f
        for f in chap_dir.glob(f"chapter_{chapter_num:02d}_*.md")
        if not f.name.endswith(("_summary.md", "_pass1.md"))
    ]
    single_pass_files = sorted(
        f for f in candidates if not f.name.endswith("_pass2.md")
    )
    legacy_pass2_files = sorted(f for f in candidates if f.name.endswith("_pass2.md"))
    chapter_files = single_pass_files or legacy_pass2_files
    if not chapter_files:
        return None

    chapter_file = chapter_files[0]
    content = chapter_file.read_text(encoding="utf-8").strip()
    if not content or "Content generation failed" in content:
        return None

    # Look for matching summary
    summary = ""
    summary_files = list(chap_dir.glob(f"chapter_{chapter_num:02d}_*_summary.md"))
    if summary_files:
        summary = summary_files[0].read_text(encoding="utf-8").strip()

    return {"content": content, "summary": summary}


def update_scratchpad_entities(
    config: dict,
    scratchpad_dir: pathlib.Path,
    chapter_title: str,
    chapter_content: str,
    chapter_num: int,
):
    """
    Updates character and location markdown files and summaries based on the
    events of the latest chapter.

    When ``api_settings.enable_scratchpad_tools`` is enabled (the default),
    the update runs as an agentic Tau harness session equipped with
    read+write scratchpad ``AgentTool``s; the agent inspects existing notes
    on demand and persists changes via JSON-schema-validated
    ``upsert_character_note`` / ``upsert_location_note`` tool calls. If the
    model emits zero write-tool calls but returns Markdown in the legacy
    ``--- CHARACTERS UPDATE ---`` format, the Markdown parser is applied as a
    fallback. When tools are disabled, the legacy single-shot Markdown prompt
    path is used.
    """
    char_summary_text = load_character_summary_text(scratchpad_dir)
    loc_summary_text = load_location_summary_text(scratchpad_dir)
    api_settings = config.get("api_settings", {})
    enable_tools = bool(api_settings.get("enable_scratchpad_tools", True))

    if enable_tools:
        read_tools = create_scratchpad_read_tools(scratchpad_dir)
        write_tools, stats = create_scratchpad_write_tools(scratchpad_dir, chapter_num)

        tool_prompt = f"""
You are the continuity editor for a novel. Chapter {chapter_num} titled '{chapter_title}' has just been written.

--- Current Characters Overview ---
{char_summary_text}

--- Current Locations Overview ---
{loc_summary_text}

--- Chapter Content ---
{chapter_content}
--- End Chapter Content ---

Update the scratchpad notes to reflect what happened in this chapter:
1. You may call list_characters, read_character_note, list_locations, read_location_note,
   list_chapter_summaries, or read_chapter_summary first to inspect existing notes if needed.
2. For EVERY character who appeared or had a development in this chapter, call
   upsert_character_note with their exact existing name (or full name if new), an updated
   1-2 sentence summary, and a concise development_note describing their actions, discoveries,
   or status in Chapter {chapter_num}.
3. For EVERY location that appeared in this chapter, call upsert_location_note with its exact
   existing name (do not add leading articles like 'The' or change capitalization), an updated
   1-2 sentence summary, and a concise development_note describing events, atmosphere, or
   changes there in Chapter {chapter_num}.
4. Include newly introduced significant characters and locations as well.

After all tool calls, briefly confirm in one sentence which notes you updated.
Write summaries and notes in British English.
"""
        system_prompt = (
            "You are a meticulous continuity editor for a novel. You keep the "
            "story's character and location notes accurate by persisting every "
            "change through the provided upsert tools rather than prose alone."
        )
        max_turns = max(int(api_settings.get("max_turns", 8)), 12)
        response = call_llm_api(
            tool_prompt,
            config,
            system_prompt=system_prompt,
            tools=read_tools + write_tools,
            max_turns=max_turns,
            use_cache=False,
        )

        logging.info(
            f"Scratchpad update tool invocations for Chapter {chapter_num}: {stats}"
        )
        if stats["character_updates"] + stats["location_updates"] == 0:
            if response and (
                "--- CHARACTERS UPDATE ---" in response
                or "--- LOCATIONS UPDATE ---" in response
            ):
                logging.info(
                    "No write-tool calls were made for Chapter "
                    f"{chapter_num}; falling back to Markdown parsing."
                )
                _apply_scratchpad_updates(scratchpad_dir, response, chapter_num)
            else:
                logging.warning(
                    f"No scratchpad updates generated for Chapter {chapter_num}."
                )
        return

    prompt = f"""
You are an assistant tracking characters, locations, and continuity for a novel.
Review the following chapter text for Chapter {chapter_num} titled '{chapter_title}'.

--- Current Characters Overview ---
{char_summary_text}

--- Current Locations Overview ---
{loc_summary_text}

--- Chapter Content ---
{chapter_content}
--- End Chapter Content ---

Your task is to update our scratchpad notes based on what happened in this chapter.
1. Identify characters who appeared or had developments in this chapter. If a character is already listed above, reuse their exact name. For each, give an updated 1-2 sentence summary and concise bullet point notes on what happened to them / their current status in Chapter {chapter_num}.
2. If any new significant character was introduced, provide their full name, short 1-2 sentence summary, and initial notes.
3. Identify locations that appeared in this chapter. If a location is already listed above in Current Locations Overview, reuse its exact name (do not add leading articles like 'The' or change capitalization). For each, give an updated 1-2 sentence summary and concise bullet point notes on events, atmosphere, or changes that took place there in Chapter {chapter_num}.
4. If any new significant physical location was introduced, provide its name (avoid unnecessary leading articles like 'The' or 'A'), short 1-2 sentence summary, and initial notes.

Format your response strictly using this Markdown structure:

--- CHARACTERS UPDATE ---
* **Character Name**: Updated 1-2 sentence summary.
  - Notes: What happened to them, their actions, discoveries, or status in Chapter {chapter_num}.

--- LOCATIONS UPDATE ---
* **Location Name**: Updated 1-2 sentence summary.
  - Notes: Key events, description, or changes at this location in Chapter {chapter_num}.
--- END UPDATE ---

Provide only the formatted updates. Do not add introductory text.
Output in British English.
"""

    safe_title = sanitize_filename(chapter_title, max_length=30)
    cache_prefix = f"scratchpad_update_ch{chapter_num:02d}_{safe_title}"
    response = call_llm_api(prompt, config, cache_prefix=cache_prefix)

    if not response or not response.strip():
        logging.warning(f"No scratchpad updates generated for Chapter {chapter_num}.")
        return

    _apply_scratchpad_updates(scratchpad_dir, response, chapter_num)


def upsert_character_entity(
    scratchpad_dir: pathlib.Path,
    name: str,
    summary: str,
    notes_str: str,
    chapter_num: int,
) -> pathlib.Path:
    """
    Creates or updates a single character's markdown note and synchronizes
    ``character/summary.md``. Handles name deduplication against existing
    notes. Returns the path of the character note file.
    """
    char_dir = get_character_dir(scratchpad_dir)

    char_file = find_existing_character_file(char_dir, name)
    if not char_file:
        safe_name = sanitize_filename(name, max_length=50)
        char_file = char_dir / f"{safe_name}.md"

    if char_file.exists():
        existing = char_file.read_text(encoding="utf-8")
        # Update summary if present
        if "## Short Summary" in existing:
            existing = re.sub(
                r"## Short Summary\n.*?(?=\n##|\Z)",
                f"## Short Summary\n{summary}\n",
                existing,
                flags=re.DOTALL,
            )
        # Append chapter note to developments
        new_note = f"\n  - **Chapter {chapter_num}:** {notes_str}"
        if "## Story Developments" in existing:
            existing = existing.replace(
                "## Story Developments", f"## Story Developments{new_note}"
            )
        else:
            existing += f"\n\n## Story Developments\n{new_note}\n"
        char_file.write_text(existing, encoding="utf-8")
        logging.info(f"Updated scratchpad character note: {char_file.name}")
    else:
        new_content = f"""# {name}

## Short Summary
{summary}

## Character Notes & Development
- **Role & Significance:** {summary}
- **Status:** Active
- **Story Developments:**
  - **Chapter {chapter_num}:** {notes_str}
"""
        char_file.write_text(new_content, encoding="utf-8")
        logging.info(f"Added new character to scratchpad: {char_file.name}")

    _sync_summary_file(
        char_dir,
        "Characters Summary",
        [{"name": name, "summary": summary}],
        is_location=False,
    )
    return char_file


def upsert_location_entity(
    scratchpad_dir: pathlib.Path,
    name: str,
    summary: str,
    notes_str: str,
    chapter_num: int,
) -> pathlib.Path:
    """
    Creates or updates a single location's markdown note and synchronizes
    ``location/summary.md``. Handles name canonicalization and deduplication
    against existing notes (collapsing variants like 'The X' / 'x').
    Returns the path of the location note file.
    """
    loc_dir = get_location_dir(scratchpad_dir)

    loc_file = find_existing_location_file(loc_dir, name)
    canon_name = title_case_location_name(name)

    if loc_file and loc_file.exists():
        existing = loc_file.read_text(encoding="utf-8")
        if "## Short Summary" in existing:
            existing = re.sub(
                r"## Short Summary\n.*?(?=\n##|\Z)",
                f"## Short Summary\n{summary}\n",
                existing,
                flags=re.DOTALL,
            )
        new_note = f"\n  - **Chapter {chapter_num}:** {notes_str}"
        if "## Story Developments" in existing:
            existing = existing.replace(
                "## Story Developments", f"## Story Developments{new_note}"
            )
        else:
            existing += f"\n\n## Story Developments\n{new_note}\n"
        loc_file.write_text(existing, encoding="utf-8")
        logging.info(f"Updated scratchpad location note: {loc_file.name}")
    else:
        safe_name = sanitize_filename(canon_name, max_length=50)
        loc_file = loc_dir / f"{safe_name}.md"
        new_content = f"""# {canon_name}

## Short Summary
{summary}

## Location Details & Atmosphere
- **Significance:** {summary}
- **Story Developments:**
  - **Chapter {chapter_num}:** {notes_str}
"""
        loc_file.write_text(new_content, encoding="utf-8")
        logging.info(f"Added new location to scratchpad: {loc_file.name}")

    _sync_summary_file(
        loc_dir,
        "Locations Summary",
        [{"name": name, "summary": summary}],
        is_location=True,
    )
    return loc_file


def _parse_entity_items(text_block: str) -> list[dict[str, str]]:
    """Parses '* **Name**: summary' bullet items with nested notes from Markdown update text."""
    items = []
    current_item = None
    for line in text_block.splitlines():
        line_str = line.strip()
        # Match bullet item: * **Name**: Description
        m = re.match(r"^[\*\-]\s*\*\*(.*?)\*\*:\s*(.*)", line_str)
        if m:
            if current_item:
                items.append(current_item)
            current_item = {
                "name": m.group(1).strip(),
                "summary": m.group(2).strip(),
                "notes": [],
            }
        elif current_item and line_str.startswith(("-", "*", "•", "Notes:")):
            cleaned_note = re.sub(r"^[-*•\s]*(?:Notes:\s*)?", "", line_str).strip()
            if cleaned_note:
                current_item["notes"].append(cleaned_note)
        elif current_item and line_str:
            current_item["notes"].append(line_str)

    if current_item:
        items.append(current_item)
    return items


def _apply_scratchpad_updates(
    scratchpad_dir: pathlib.Path, update_text: str, chapter_num: int
):
    """Parses LLM update text and applies updates to character and location markdown files."""
    # Split into characters section and locations section
    char_part = ""
    loc_part = ""

    if "--- CHARACTERS UPDATE ---" in update_text:
        remainder = update_text.split("--- CHARACTERS UPDATE ---", 1)[1]
        if "--- LOCATIONS UPDATE ---" in remainder:
            char_part, loc_part = remainder.split("--- LOCATIONS UPDATE ---", 1)
        else:
            char_part = remainder
    elif "--- LOCATIONS UPDATE ---" in update_text:
        loc_part = update_text.split("--- LOCATIONS UPDATE ---", 1)[1]

    if "--- END UPDATE ---" in loc_part:
        loc_part = loc_part.split("--- END UPDATE ---", 1)[0]
    elif "--- END UPDATE ---" in char_part and not loc_part:
        char_part = char_part.split("--- END UPDATE ---", 1)[0]

    char_items = _parse_entity_items(char_part)
    loc_items = _parse_entity_items(loc_part)

    # Update characters
    for item in char_items:
        notes_str = "; ".join(item["notes"]) if item["notes"] else item["summary"]
        upsert_character_entity(
            scratchpad_dir, item["name"], item["summary"], notes_str, chapter_num
        )

    # Update locations
    for item in loc_items:
        notes_str = "; ".join(item["notes"]) if item["notes"] else item["summary"]
        upsert_location_entity(
            scratchpad_dir, item["name"], item["summary"], notes_str, chapter_num
        )


def _sync_summary_file(
    folder: pathlib.Path,
    heading: str,
    updated_items: list[dict[str, str]],
    is_location: bool = False,
):
    """Merges updated items into the folder's summary.md, collapsing variants."""
    summary_file = folder / "summary.md"
    entries: dict[str, tuple[str, str]] = {}

    if summary_file.exists():
        text = summary_file.read_text(encoding="utf-8")
        for line in text.splitlines():
            m = re.match(r"^[\*\-]\s*\*\*(.*?)\*\*:\s*(.*)", line.strip())
            if m:
                raw_name = m.group(1).strip()
                raw_desc = m.group(2).strip()
                if is_location:
                    k = normalize_location_key(raw_name)
                    base_raw = re.sub(r"\s*\([^)]*\)$", "", raw_name).strip()
                    base_k = normalize_location_key(base_raw)
                    if base_k and base_k in entries:
                        k = base_k
                else:
                    k = re.sub(r"[^\w]+", " ", raw_name).strip().lower()
                if k:
                    entries[k] = (raw_name, raw_desc)

    # Apply updates
    for item in updated_items:
        name = item["name"]
        summary = item["summary"]
        if is_location:
            k = normalize_location_key(name)
            base_k = normalize_location_key(re.sub(r"\s*\([^)]*\)$", "", name))
            if base_k and base_k in entries:
                k = base_k
            display_name = title_case_location_name(
                entries[k][0] if k in entries else name
            )
        else:
            k = re.sub(r"[^\w]+", " ", name).strip().lower()
            display_name = entries[k][0] if k in entries else name

        entries[k] = (display_name, summary)

    lines = [f"# {heading}\n"]
    for _k, (name, desc) in entries.items():
        lines.append(f"* **{name}**: {desc}")

    summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info(
        f"Synchronized scratchpad {summary_file.name} ({len(entries)} entries)"
    )
