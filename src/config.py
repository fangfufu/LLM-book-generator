"""Configuration loading, normalisation, and validation."""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from typing import Any

import yaml

from src.constants import (
    BACK_MATTER_KEYS,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_ENABLE_GLOBAL_REVIEW,
    DEFAULT_MAX_CHAPTERS,
    DEFAULT_MAX_GLOBAL_REVIEW_CHAPTERS,
    DEFAULT_MAX_MINOR_ISSUES,
    DEFAULT_MAX_REVISION_ROUNDS,
    DEFAULT_MAX_TURNS,
    DEFAULT_TARGET_CHAPTERS,
    DEFAULT_TARGET_WORDS_PER_CHAPTER,
    FRONT_MATTER_KEYS,
)
from src.models import MatterToggle

CONFIG_FILE_PATH = "config.yaml"

DEPRECATED_GENERATION_KEYS: tuple[str, ...] = (
    "is_fiction",
    "fiction_chapter_count",
    "generate_character_list",
    "length_modifier",
    "num_chapter_fallback",
    "num_chapters_fallback",
    "num_sections_per_chapter_fallback",
    "generate_foreword",
    "generate_acknowledgements",
    "generate_appendix",
    "include_about_author_in_main_book",
)

DEPRECATED_API_KEYS: tuple[str, ...] = (
    "enable_memory_tools",
    "enable_scratchpad_tools",
    "base_scratchpad_dir",
    "llama_cpp",
    "llama.cpp",
)


def get_config_path() -> str:
    """Returns the path to the configuration file."""
    return CONFIG_FILE_PATH


def normalise_matter_toggle(value: Any, *, key_name: str = "") -> MatterToggle:
    """
    Normalises a tri-state matter option into ``'auto'``, ``True``, or
    ``False``.
    """
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("", "auto"):
            return "auto"
        if cleaned in ("true", "include", "yes", "on", "1"):
            return True
        if cleaned in ("false", "exclude", "no", "off", "0"):
            return False
    label = f" for '{key_name}'" if key_name else ""
    raise ValueError(
        f"Invalid tri-state matter value {value!r}{label}; "
        "expected 'auto', true/'include', or false/'exclude'."
    )


def _require_non_negative_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Config '{name}' must be an integer, got boolean.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Config '{name}' must be an integer, got {value!r}.") from exc
    if parsed < minimum:
        raise ValueError(f"Config '{name}' must be >= {minimum}, got {parsed}.")
    return parsed


def _warn_deprecated_keys(
    section: Mapping[str, Any],
    keys: tuple[str, ...],
    prefix: str,
) -> None:
    for key in keys:
        if key in section:
            logging.warning(
                "Deprecated config key '%s.%s' is no longer used by the "
                "unified pipeline and will be ignored.",
                prefix,
                key,
            )


def normalise_and_validate_config(
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """
    Normalises defaults, tri-state matter settings, numeric bounds, and
    emits deprecation warnings for legacy keys.
    """
    if config is None:
        normalised: dict[str, Any] = {}
    elif not isinstance(config, Mapping):
        raise ValueError("Configuration root must be a YAML mapping.")
    else:
        normalised = dict(config)

    gen_raw = normalised.get("generation_params")
    gen_params = dict(gen_raw) if isinstance(gen_raw, Mapping) else {}
    _warn_deprecated_keys(gen_params, DEPRECATED_GENERATION_KEYS, "generation_params")

    gen_params.setdefault("author_name", "")
    gen_params.setdefault("author_gender", "")
    gen_params.setdefault("main_topic", "")
    gen_params.setdefault("book_instructions", "")
    gen_params.setdefault("book_title", "")
    gen_params.setdefault("book_subtitle", "")
    gen_params.setdefault("setting", "")
    gen_params.setdefault("writing_tone", "")
    gen_params.setdefault("random_topic_seed", "")

    target_chapters = _require_non_negative_int(
        gen_params.get("target_chapters", DEFAULT_TARGET_CHAPTERS),
        name="generation_params.target_chapters",
        minimum=0,
    )
    max_chapters = _require_non_negative_int(
        gen_params.get("max_chapters", DEFAULT_MAX_CHAPTERS),
        name="generation_params.max_chapters",
        minimum=1,
    )
    if target_chapters > 0 and target_chapters > max_chapters:
        logging.warning(
            "generation_params.target_chapters (%d) exceeds max_chapters (%d); "
            "using effective_max_chapters=%d.",
            target_chapters,
            max_chapters,
            target_chapters,
        )
        effective_max_chapters = target_chapters
    else:
        effective_max_chapters = max_chapters

    target_words = _require_non_negative_int(
        gen_params.get("target_words_per_chapter", DEFAULT_TARGET_WORDS_PER_CHAPTER),
        name="generation_params.target_words_per_chapter",
        minimum=0,
    )
    max_revision_rounds = _require_non_negative_int(
        gen_params.get("max_revision_rounds", DEFAULT_MAX_REVISION_ROUNDS),
        name="generation_params.max_revision_rounds",
        minimum=0,
    )
    max_minor_issues = _require_non_negative_int(
        gen_params.get("max_minor_issues", DEFAULT_MAX_MINOR_ISSUES),
        name="generation_params.max_minor_issues",
        minimum=0,
    )
    raw_enable_global = gen_params.get(
        "enable_global_review", DEFAULT_ENABLE_GLOBAL_REVIEW
    )
    if not isinstance(raw_enable_global, bool):
        raise ValueError(
            "Invalid configuration value for "
            "'generation_params.enable_global_review': expected boolean."
        )
    max_global_review_chapters = _require_non_negative_int(
        gen_params.get(
            "max_global_review_chapters",
            DEFAULT_MAX_GLOBAL_REVIEW_CHAPTERS,
        ),
        name="generation_params.max_global_review_chapters",
        minimum=0,
    )

    gen_params["target_chapters"] = target_chapters
    gen_params["max_chapters"] = max_chapters
    gen_params["effective_max_chapters"] = effective_max_chapters
    gen_params["target_words_per_chapter"] = target_words
    gen_params["max_revision_rounds"] = max_revision_rounds
    gen_params["max_minor_issues"] = max_minor_issues
    gen_params["enable_global_review"] = raw_enable_global
    gen_params["max_global_review_chapters"] = max_global_review_chapters

    fm_raw = gen_params.get("front_matter")
    fm_in = dict(fm_raw) if isinstance(fm_raw, Mapping) else {}
    gen_params["front_matter"] = {
        key: normalise_matter_toggle(
            fm_in.get(key, "auto"),
            key_name=f"generation_params.front_matter.{key}",
        )
        for key in FRONT_MATTER_KEYS
    }

    bm_raw = gen_params.get("back_matter")
    bm_in = dict(bm_raw) if isinstance(bm_raw, Mapping) else {}
    gen_params["back_matter"] = {
        key: normalise_matter_toggle(
            bm_in.get(key, "auto"),
            key_name=f"generation_params.back_matter.{key}",
        )
        for key in BACK_MATTER_KEYS
    }
    normalised["generation_params"] = gen_params

    api_raw = normalised.get("api_settings")
    api_settings = dict(api_raw) if isinstance(api_raw, Mapping) else {}
    _warn_deprecated_keys(api_settings, DEPRECATED_API_KEYS, "api_settings")
    api_settings["max_turns"] = _require_non_negative_int(
        api_settings.get("max_turns", DEFAULT_MAX_TURNS),
        name="api_settings.max_turns",
        minimum=0,
    )
    api_settings["context_window"] = _require_non_negative_int(
        api_settings.get("context_window", DEFAULT_CONTEXT_WINDOW),
        name="api_settings.context_window",
        minimum=0,
    )
    api_settings["memory_consolidation_interval"] = _require_non_negative_int(
        api_settings.get("memory_consolidation_interval", 10),
        name="api_settings.memory_consolidation_interval",
        minimum=0,
    )
    normalised["api_settings"] = api_settings

    style_raw = normalised.get("style_params")
    normalised["style_params"] = (
        dict(style_raw) if isinstance(style_raw, Mapping) else {}
    )
    debug_raw = normalised.get("debug_options")
    normalised["debug_options"] = (
        dict(debug_raw) if isinstance(debug_raw, Mapping) else {}
    )
    normalised.setdefault("output_dir", "output/generated_books")
    return normalised


def load_config(config_path: str = CONFIG_FILE_PATH) -> dict[str, Any]:
    """Loads, normalises, and validates the YAML configuration file."""
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            raw_config = yaml.safe_load(handle)
        return normalise_and_validate_config(raw_config)
    except FileNotFoundError:
        print(
            f"Error: Configuration file not found at {config_path}",
            file=sys.stderr,
        )
        sys.exit(1)
    except (yaml.YAMLError, ValueError) as exc:
        print(
            f"Error parsing configuration file {config_path}: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
