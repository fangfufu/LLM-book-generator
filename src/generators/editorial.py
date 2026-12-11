"""Phase 2A: Editorial Director Agent (dynamic chapter planning & completion)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from src.generators.common import get_language_directive
from src.llm.api import call_llm_api
from src.llm.book_tools import create_editorial_tools
from src.llm.memory_tools import create_memory_read_tools
from src.llm.provider import get_editorial_summary_window
from src.memory.book_memory import BookMemoryStore
from src.models import ChapterPlan, CompletedChapter, RunTelemetry


def _format_rolling_history(
    completed_chapters: Sequence[CompletedChapter],
    window_size: int,
) -> str:
    if not completed_chapters:
        return "(No chapters written yet — you are planning Chapter 1.)"

    lines: list[str] = []
    cutoff = max(0, len(completed_chapters) - window_size)
    if cutoff > 0:
        lines.append("### Earlier Chapters (Compact Digest)")
        for ch in completed_chapters[:cutoff]:
            digest = ch.summary.strip().replace("\n", " ")
            if len(digest) > 160:
                digest = digest[:157] + "..."
            lines.append(
                f"- Ch. {ch.chapter_num} ('{ch.title}'): {digest or ch.objective}"
            )
        lines.append("")

    lines.append("### Recent Chapters (Full Summaries)")
    for ch in completed_chapters[cutoff:]:
        lines.append(
            f"- **Chapter {ch.chapter_num}: {ch.title}** "
            f"[{ch.structure_mode}]\n  {ch.summary or ch.objective}"
        )
    return "\n".join(lines)


def decide_next_step(
    config: dict[str, Any],
    store: BookMemoryStore,
    completed_chapters: Sequence[CompletedChapter],
    *,
    telemetry: RunTelemetry | None = None,
) -> tuple[str, ChapterPlan | str]:
    """
    Runs Stage 2A Editorial Director Agent in a bounded context window to
    either plan the next chapter (``('plan', ChapterPlan)``) or finish the
    manuscript (``('finish', closing_rationale)``).
    """
    next_num = len(completed_chapters) + 1
    logging.info("Phase 2A: Editorial Director evaluating Chapter %d...", next_num)

    blueprint = store.load_book_blueprint()
    if blueprint is None:
        raise RuntimeError("Cannot run Editorial Director: book blueprint is missing.")
    editorial_notes = store.load_editorial_notes()
    taxonomy_text = store.format_taxonomy_for_prompt()
    vault_overview = store.build_vault_overview()
    prior_books = store.list_prior_books()
    prior_block = ""
    if prior_books:
        prior_lines = [
            f"- {b['book_title']} (`{b['book_slug']}`, {b['universe_relation']}): "
            f"{b['summary']}"
            for b in prior_books
        ]
        prior_block = (
            "\n--- Shared Universe Books (Director View) ---\n"
            + "\n".join(prior_lines)
            + "\n"
        )

    gen_params = config.get("generation_params", {})
    target_chapters = int(gen_params.get("target_chapters") or 0)
    effective_max = int(gen_params.get("effective_max_chapters") or 60)
    target_words = int(gen_params.get("target_words_per_chapter") or 2000)
    book_instructions = str(gen_params.get("book_instructions") or "").strip()

    window_size = get_editorial_summary_window(config)
    history_text = _format_rolling_history(completed_chapters, window_size)

    read_tools = create_memory_read_tools(store)
    ed_tools, ed_state = create_editorial_tools(
        store,
        config,
        completed_chapters=completed_chapters,
        next_chapter_num=next_num,
    )

    def _completion_check() -> str | None:
        if ed_state["decision"] is None:
            return (
                "You finished without calling `plan_next_chapter` or "
                "`finish_book`. Decide now and call one of those tools."
            )
        return None

    pacing_hint = (
        f"Soft target: ~{target_chapters} chapters (hard ceiling: {effective_max})."
        if target_chapters > 0
        else f"Open-ended target (Architect range: "
        f"{blueprint.estimated_chapter_range or 'flexible'}, "
        f"hard ceiling: {effective_max})."
    )
    milestones_str = (
        "\n".join(f"- {m}" for m in blueprint.pacing_milestones) or "- (None listed)"
    )

    prompt = (
        f"You are the **Editorial Director Agent** steering the "
        f"{blueprint.book_form} titled '{blueprint.book_title}' "
        f"(book slug: `{store.book_slug}`).\n\n"
        "--- Book Parameters ---\n"
        f"- Writing Tone: {blueprint.writing_tone}\n"
        f"- Setting / Scope: {blueprint.setting}\n"
        f"- {pacing_hint}\n"
        f"- Default Target Words / Chapter: {target_words}\n"
        f"- Book Instructions: {book_instructions or '(None)'}\n\n"
        "--- Director-Only Master Blueprint ---\n"
        f"{blueprint.blueprint}\n\n"
        f"Initial Direction:\n{blueprint.initial_direction}\n\n"
        f"Pacing Milestones:\n{milestones_str}\n\n"
        f"Director Secrets:\n{blueprint.director_secrets or '(None)'}\n\n"
        "--- Living Editorial Notes ---\n"
        f"{editorial_notes or '(None yet)'}\n"
        f"{prior_block}\n"
        f"--- Completed Chapters ({len(completed_chapters)}) ---\n"
        f"{history_text}\n\n"
        "--- Current Knowledge Graph Overview ---\n"
        f"{vault_overview or '(Empty)'}\n\n"
        f"--- Taxonomy ---\n{taxonomy_text}\n\n"
        "DECISION TASK:\n"
        "Use `bm_*` read tools if you need to inspect specific canon notes "
        "or prior chapter summaries.\n"
        "- If more chapters are needed, call `plan_next_chapter` for "
        f"Chapter {next_num}:\n"
        "  - Choose `structure_mode`: `'continuous'` for seamless prose or "
        "`'sectioned'` with named `sections` for structured exposition.\n"
        "  - Provide clear `scope_boundaries` stating what must NOT be "
        "revealed, resolved, or introduced prematurely in this chapter.\n"
        "  - List `relevant_memory_hints` so the Writer queries the right notes.\n"
        "  - Record progress in `editorial_notes_update`.\n"
        "- If all blueprint goals and pacing milestones are genuinely "
        "fulfilled (and at least 1 chapter is complete), call `finish_book`.\n\n"
        f"{get_language_directive(config)}"
    )

    system_prompt = (
        "You are an experienced Editorial Director managing pacing, "
        "structure, and progressive disclosure across a complete book. "
        "Always conclude by calling `plan_next_chapter` or `finish_book`."
    )

    call_llm_api(
        prompt,
        config,
        system_prompt=system_prompt,
        tools=read_tools + ed_tools,
        use_cache=False,
        completion_check=_completion_check,
        max_nudges=2,
        telemetry=telemetry,
        stage="editorial",
    )

    decision = ed_state.get("decision")
    if decision == "plan" and ed_state.get("chapter_plan") is not None:
        return "plan", ed_state["chapter_plan"]
    if decision == "finish":
        return "finish", str(ed_state.get("closing_rationale") or "")
    raise RuntimeError(
        "Editorial Director failed to call `plan_next_chapter` or `finish_book`."
    )
