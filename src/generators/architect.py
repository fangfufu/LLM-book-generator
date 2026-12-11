"""Phase 1: Book Architect Agent (taxonomy, T=0 seeds, and master blueprint)."""

from __future__ import annotations

import logging
from typing import Any

from src.generators.common import get_language_directive
from src.llm.api import call_llm_api
from src.llm.book_tools import create_architect_tools
from src.llm.memory_tools import (
    create_memory_read_tools,
    create_memory_write_tools,
)
from src.memory.book_memory import TAXONOMY_PATH, BookMemoryStore
from src.models import BookBlueprint, RunTelemetry


def run_book_architect(
    config: dict[str, Any],
    store: BookMemoryStore,
    *,
    telemetry: RunTelemetry | None = None,
) -> BookBlueprint:
    """
    Executes Phase 1 once per book: inspects any shared universe, defines or
    extends ``taxonomy.md``, seeds T=0 starting-state notes via ``bm_write``,
    and commits ``overview/blueprint.md`` + ``book.md``.
    """
    logging.info("Phase 1: Running Book Architect Agent...")
    gen_params = config.get("generation_params", {})
    main_topic = str(gen_params.get("main_topic") or "Untitled Book").strip()
    book_instructions = str(gen_params.get("book_instructions") or "").strip()
    cfg_title = str(gen_params.get("book_title") or "").strip()
    cfg_tone = str(gen_params.get("writing_tone") or "").strip()
    cfg_setting = str(gen_params.get("setting") or "").strip()
    target_chapters = int(gen_params.get("target_chapters") or 0)
    author_name = str(gen_params.get("author_name") or "").strip()

    has_universe = store.has_existing_universe()
    has_taxonomy_file = store._read_note_json(TAXONOMY_PATH) is not None
    universe_block = ""
    if has_universe:
        universe_ctx = store.build_universe_context()
        taxonomy_ctx = store.format_taxonomy_for_prompt() if has_taxonomy_file else ""
        universe_block = (
            "\n--- Existing Shared Universe Context ---\n"
            f"{universe_ctx}\n"
            + (f"\nExisting Taxonomy:\n{taxonomy_ctx}\n" if taxonomy_ctx else "")
            + "--- End Shared Universe Context ---\n\n"
            "SHARED-UNIVERSE INSTRUCTIONS:\n"
            "- Inspect prior books and existing dossiers using `bm_search` or "
            "`bm_read` before planning.\n"
            "- Call `define_taxonomy` to extend (never delete) existing "
            "categories if this book introduces a new domain.\n"
            "- Never overwrite existing dossiers; only create genuinely new "
            "T = 0 notes or add gentle pre-book notes via `bm_edit`.\n"
            "- Set `universe_relation` (`sequel`, `prequel`, `parallel`, or "
            "`companion`) and `timeline_position` accurately in "
            "`save_book_blueprint`. If this is a PREQUEL set earlier than "
            "existing book(s), list those later book slugs in "
            "`spoiler_books` so the Temporal Firewall hides future canon from "
            "the Writer.\n"
        )

    read_tools = create_memory_read_tools(store)
    write_tools, _ = create_memory_write_tools(store, chapter_num=0)
    arch_tools, arch_state = create_architect_tools(store, config)

    def _completion_check() -> str | None:
        tax_ready = arch_state["taxonomy_defined"] or (
            store._read_note_json(TAXONOMY_PATH) is not None
        )
        bp_ready = arch_state["blueprint"] is not None
        if not tax_ready and not bp_ready:
            return (
                "You have not yet called `define_taxonomy` or "
                "`save_book_blueprint`. Call `define_taxonomy`, optionally "
                "seed T = 0 notes with `bm_write`, and finish with "
                "`save_book_blueprint`."
            )
        if not tax_ready:
            return (
                "Please call `define_taxonomy` to register 2-7 domain "
                "categories in `taxonomy.md`."
            )
        if not bp_ready:
            return (
                "Please call `save_book_blueprint` now to commit the master "
                "blueprint and initialise `book.md`."
            )
        return None

    constraints_lines = [
        f"- Main Topic / Premise: {main_topic}",
        f"- Book Instructions: {book_instructions or '(None specified)'}",
        f"- Author: {author_name or '(Unspecified)'}",
        (
            f"- Title Constraint: MUST use '{cfg_title}'"
            if cfg_title
            else "- Title: Invent a compelling book title (no subtitle/colon)."
        ),
        (
            f"- Writing Tone Constraint: MUST use '{cfg_tone}'"
            if cfg_tone
            else "- Writing Tone: Choose a tone fitting the subject and form."
        ),
        (
            f"- Setting / Scope Constraint: '{cfg_setting}'"
            if cfg_setting
            else "- Setting / Scope: Define an appropriate setting or scope."
        ),
        (
            f"- Target Chapters Hint: ~{target_chapters} chapters"
            if target_chapters > 0
            else "- Target Chapters: Open-ended (propose an organic "
            "`estimated_chapter_range` and 3-6 `pacing_milestones`)."
        ),
    ]

    prompt = (
        "You are the **Book Architect Agent** initiating a new book project "
        "(book slug: `"
        f"{store.book_slug}"
        "`).\n\n"
        "--- User Guidance & Constraints ---\n"
        + "\n".join(constraints_lines)
        + f"\n{universe_block}\n"
        "YOUR TASKS (in order):\n"
        "1. Decide the ideal `book_form` (e.g. novel, technical textbook, "
        "narrative history, monograph, or in-universe treatise) and design a "
        "domain-appropriate knowledge graph taxonomy (2-7 categories) via "
        "`define_taxonomy`.\n"
        "2. Seed **ONLY T = 0 starting-state** knowledge graph notes via "
        "`bm_write` (entities, characters, core axioms, institutions, or "
        "settings that exist *before Chapter 1 begins*).\n"
        "   - PROGRESSIVE DISCLOSURE RULE: Do NOT seed late-book twists, "
        "unrevealed identities, future events, or advanced concepts not yet "
        "known at Chapter 1.\n"
        "3. Commit the Director-only master plan via `save_book_blueprint` "
        "(including `blueprint`, `initial_direction`, 3-6 `pacing_milestones`, "
        "`estimated_chapter_range`, and any hidden twists or deferred reveals "
        "in `director_secrets`).\n\n"
        f"{get_language_directive(config)}\n"
        "After committing the blueprint, summarise your setup briefly."
    )

    system_prompt = (
        "You are a master Book Architect designing a domain-agnostic "
        "knowledge graph and Director-only blueprint in Basic Memory. Enforce "
        "strict T = 0 progressive disclosure when seeding notes, and always "
        "commit via `define_taxonomy` and `save_book_blueprint`."
    )

    call_llm_api(
        prompt,
        config,
        system_prompt=system_prompt,
        tools=read_tools + write_tools + arch_tools,
        use_cache=False,
        completion_check=_completion_check,
        max_nudges=2,
        telemetry=telemetry,
        stage="architect",
    )

    blueprint = arch_state.get("blueprint") or store.load_book_blueprint()
    if blueprint is None:
        raise RuntimeError(
            "Book Architect Agent completed without calling `save_book_blueprint`."
        )
    logging.info(
        "Phase 1 complete: '%s' (form='%s', relation='%s').",
        blueprint.book_title,
        blueprint.book_form,
        blueprint.universe_relation,
    )
    return blueprint
