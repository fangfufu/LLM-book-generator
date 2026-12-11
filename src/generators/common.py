"""Shared bootstrap metadata, prompt formatting, and prose utilities."""

from __future__ import annotations

import logging
import pathlib
import random
import re
import uuid
from collections.abc import Mapping
from typing import Any

from random_words import RandomWords

from src.llm.api import call_llm_api
from src.utils import sanitize_filename


class GenerationPausedError(Exception):
    """Raised cleanly when a cooperative stop/pause signal is triggered."""


def check_stop_requested(stop_event: Any) -> None:
    """Raises ``GenerationPausedError`` if ``stop_event`` is set."""
    if stop_event is not None and stop_event.is_set():
        raise GenerationPausedError("Cooperative stop requested by user.")


def get_language_directive(config: Mapping[str, Any]) -> str:
    """
    Returns the default language directive (British English unless overridden
    in ``generation_params.book_instructions``).
    """
    gen_params = config.get("generation_params", {})
    instructions = (
        str(gen_params.get("book_instructions") or "").strip()
        if isinstance(gen_params, Mapping)
        else ""
    )
    if instructions:
        return (
            "Write in British English unless `book_instructions` explicitly "
            "specifies a different language or spelling standard."
        )
    return "Write in British English."


def strip_leading_heading(markdown_text: str, expected_title: str = "") -> str:
    """
    Strips an accidental leading Markdown heading (``# Title`` or ``## Title``)
    when it duplicates the chapter or section title.
    """
    if not markdown_text:
        return ""
    lines = markdown_text.strip().splitlines()
    if not lines:
        return ""
    first_line = lines[0].strip()
    heading_match = re.match(r"^(#{1,3})\s+(.+)$", first_line)
    if heading_match:
        heading_text = heading_match.group(2).strip().strip("*_`")
        cleaned_expected = expected_title.strip().lower()
        cleaned_heading = re.sub(
            r"^(?:chapter|section|ch\.?|sec\.?)\s*\d+\s*[:.\-—]*\s*",
            "",
            heading_text,
            flags=re.IGNORECASE,
        ).strip()
        if (
            not cleaned_expected
            or heading_text.lower() == cleaned_expected
            or cleaned_heading.lower() == cleaned_expected
            or (
                heading_match.group(1) == "#"
                and cleaned_expected
                and cleaned_expected in heading_text.lower()
            )
        ):
            rest = lines[1:]
            while rest and not rest[0].strip():
                rest = rest[1:]
            return "\n".join(rest).strip()
    return markdown_text.strip()


def generate_random_gender(_config: Mapping[str, Any] | None = None) -> str:
    """Randomly returns either ``'male'`` or ``'female'``."""
    return random.choice(["male", "female"])


def determine_gender_from_name(config: dict[str, Any], author_name: str) -> str | None:
    """Determines likely author gender from full name via LLM."""
    logging.info(
        "Attempting to determine gender for author name: '%s'...",
        author_name,
    )
    if (
        not author_name
        or not isinstance(author_name, str)
        or " " not in author_name.strip()
    ):
        logging.error("Invalid or incomplete name provided ('%s').", author_name)
        return None

    prompt = (
        f"Based *only* on the full name '{author_name}', what is the most "
        "likely gender associated with the first name?\n\n"
        "Output *only* one of the following words:\n"
        "- male\n- female\n- other\n\n"
        "Do not add introductory text, explanations, or quotation marks."
    )
    gender_text = call_llm_api(
        prompt,
        config,
        cache_prefix=f"determine_gender_{sanitize_filename(author_name, 30)}",
        stage="bootstrap",
    )
    if not gender_text:
        return None
    cleaned = gender_text.strip().lower()
    if cleaned in ("male", "female", "other"):
        return cleaned
    logging.error("Unexpected gender response '%s'.", gender_text)
    return None


def generate_random_name(config: dict[str, Any], gender: str) -> str | None:
    """Generates a plausible author name matching ``gender``."""
    logging.info("Auto-generating random author name for gender: %s...", gender)
    gen_params = config.get("generation_params", {})
    main_topic = str(gen_params.get("main_topic") or "a book")
    instructions = str(gen_params.get("book_instructions") or "").strip()
    inst_line = f" Additional guidance: {instructions}." if instructions else ""
    prompt = (
        "Generate a single, plausible full name (first and last name) for an "
        f"author whose gender is {gender}. The book's topic is "
        f"'{main_topic}'.{inst_line} Output *only* the full name with no "
        "introductory text or quotation marks."
    )
    name_text = call_llm_api(
        prompt, config, cache_prefix="random_name", stage="bootstrap"
    )
    if not name_text:
        return None
    cleaned = name_text.strip().strip("\"'").strip()
    return cleaned or None


def generate_random_topic(
    config: dict[str, Any],
    *,
    universe_context: str = "",
) -> str | None:
    """
    Generates a book topic via LLM, optionally anchored to an existing shared
    universe vault when ``universe_context`` is supplied.
    """
    gen_params = config.setdefault("generation_params", {})
    provided_seed = str(gen_params.get("random_topic_seed") or "").strip()
    if provided_seed:
        random_seed = provided_seed
    else:
        try:
            random_seed = " ".join(RandomWords().random_words(count=15))
        except Exception:
            random_seed = f"fallback_seed_{uuid.uuid4().hex[:8]}"
        gen_params["random_topic_seed"] = random_seed

    instructions = str(gen_params.get("book_instructions") or "").strip()
    inst_block = (
        f"\nAuthor guidance (`book_instructions`): {instructions}"
        if instructions
        else ""
    )
    uni_block = ""
    if universe_context.strip():
        uni_block = (
            "\nExisting shared universe context (ensure the new topic fits "
            "this universe naturally as a sequel, companion, or prequel):\n"
            f"{universe_context.strip()}\n"
        )

    prompt = (
        f"Generate a compelling topic or premise for a book.\n"
        f"Random seed: {random_seed}{inst_block}{uni_block}\n"
        "Output *only* the topic text itself without introductory text or "
        "quotation marks.\n"
        f"{get_language_directive(config)}"
    )
    topic_text = call_llm_api(
        prompt, config, cache_prefix="random_topic", stage="bootstrap"
    )
    if not topic_text:
        return None
    cleaned = topic_text.strip().strip("\"'").rstrip(".").strip()
    return cleaned or None


def save_summary_to_markdown(
    book_title: str, overall_summary: str, output_dir: pathlib.Path
) -> pathlib.Path | None:
    """Saves the overall book summary to ``<Book_Title>_Summary.md``."""
    if not overall_summary:
        logging.error("No overall summary provided to save.")
        return None

    filename_stem = sanitize_filename(book_title)
    if not filename_stem or filename_stem.startswith("sanitized_empty"):
        logging.error("Could not create a valid filename from title '%s'.", book_title)
        return None

    output_filename = pathlib.Path(output_dir) / f"{filename_stem}_Summary.md"
    markdown_content = f"# {book_title}\n\n{overall_summary.strip()}\n"
    try:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(output_filename, "w", encoding="utf-8") as handle:
            handle.write(markdown_content)
        logging.info("Overall summary saved to Markdown: '%s'", output_filename)
        return output_filename
    except Exception as exc:
        logging.error("Error saving overall summary to '%s': %s", output_filename, exc)
        return None
