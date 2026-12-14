"""Phase 2C: Critic Agent with deterministic LaTeX self-healing checks."""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

from src.constants import DEFAULT_MAX_MINOR_ISSUES
from src.generators.common import get_language_directive
from src.llm.api import call_llm_api
from src.llm.book_tools import create_critic_tools
from src.llm.memory_tools import create_memory_read_tools
from src.llm.provider import get_section_chunking_char_limit
from src.memory.book_memory import BookMemoryStore
from src.models import (
    ChapterCritique,
    ChapterPlan,
    CompletedChapter,
    RunTelemetry,
)
from src.processor import process_markdown_to_html
from src.utils import (
    ensure_latex_renderer_configured,
    render_latex_to_image_with_error,
)


def run_pre_critique_latex_check(
    markdown_text: str,
    equation_image_dir: pathlib.Path,
    *,
    section_label: str = "",
) -> list[str]:
    """
    Parses drafted Markdown via ``process_markdown_to_html()`` and pre-renders
    every ``arithmatex`` math span/div to catch broken LaTeX syntax early.
    """
    if (
        not markdown_text
        or "$" not in markdown_text
        and r"\(" not in markdown_text
        and r"\[" not in markdown_text
    ):
        return []

    ensure_latex_renderer_configured()
    errors: list[str] = []
    _, _, tree = process_markdown_to_html(markdown_text)

    math_nodes: list[tuple[Any, bool]] = []
    for elem in tree.xpath(".//div[contains(@class, 'arithmatex')]"):
        math_nodes.append((elem, True))
    for elem in tree.xpath(".//span[contains(@class, 'arithmatex')]"):
        parent = elem.getparent()
        is_sole_disp = (
            parent is not None
            and parent.tag == "p"
            and not (parent.text or "").strip()
            and len(list(parent)) == 1
            and not (elem.tail or "").strip()
        )
        math_nodes.append((elem, is_sole_disp))

    prefix = f"[{section_label}] " if section_label else ""
    for node, is_display in math_nodes:
        expr = (node.text_content() or "").strip()
        if not expr:
            continue
        img_path, err = render_latex_to_image_with_error(
            expr, equation_image_dir, is_display_style=is_display
        )
        if img_path:
            try:
                pathlib.Path(img_path).unlink(missing_ok=True)
            except Exception:
                pass
        else:
            errors.append(f"{prefix}LaTeX render error for {expr!r}: {err or 'failed'}")
    return errors


def _format_prior_critique(prior: ChapterCritique | None) -> str:
    if prior is None:
        return ""
    issues_lines = [
        f"- [{iss.severity.upper()}] ({iss.category}) "
        f"{f'[{iss.section}] ' if iss.section else ''}{iss.description}"
        for iss in prior.issues
    ]
    return (
        f"\n--- Previous Critique (Round {prior.round_num}, "
        f"verdict={prior.verdict}) ---\n"
        f"Assessment: {prior.overall_assessment}\n"
        + "\n".join(issues_lines)
        + "\n---\n"
        "ROUND 2+ ANTI-NITPICK INSTRUCTION: Focus on verifying whether the "
        "prior MAJOR issues above were resolved and check for newly "
        "introduced regressions. Do NOT invent minor stylistic nitpicks.\n"
    )


def critique_chapter(
    config: dict[str, Any],
    store: BookMemoryStore,
    plan: ChapterPlan,
    sections_prose: Mapping[int, str],
    completed_chapters: Sequence[CompletedChapter],
    round_num: int,
    *,
    equation_image_dir: pathlib.Path,
    prior_critique: ChapterCritique | None = None,
    telemetry: RunTelemetry | None = None,
) -> ChapterCritique:
    """
    Executes Stage 2C: deterministic LaTeX pre-checks followed by the Critic
    Agent equipped with Temporal-Firewalled read-only ``bm_*`` tools.
    """
    logging.info(
        "Phase 2C: Critiquing Chapter %d ('%s'), Round %d...",
        plan.chapter_num,
        plan.title,
        round_num,
    )

    latex_errors: list[str] = []
    if plan.structure_mode == "sectioned" and plan.sections:
        for idx, sec in enumerate(plan.sections, start=1):
            latex_errors.extend(
                run_pre_critique_latex_check(
                    sections_prose.get(idx, ""),
                    equation_image_dir,
                    section_label=sec.title,
                )
            )
    else:
        latex_errors.extend(
            run_pre_critique_latex_check(sections_prose.get(1, ""), equation_image_dir)
        )

    meta = store.load_book_metadata()
    book_form = str(meta.get("book_form") or "book")
    writing_tone = str(meta.get("writing_tone") or "")
    future_slugs = store.get_future_book_slugs()
    read_tools = create_memory_read_tools(
        store,
        hide_director_notes=True,
        future_book_slugs=future_slugs,
    )
    gen_params = config.get("generation_params")
    raw_minor_limit = (
        gen_params.get("max_minor_issues", DEFAULT_MAX_MINOR_ISSUES)
        if isinstance(gen_params, Mapping)
        else DEFAULT_MAX_MINOR_ISSUES
    )
    max_minor_issues = max(0, int(raw_minor_limit))
    critic_tools, critic_state = create_critic_tools(
        store,
        chapter_num=plan.chapter_num,
        round_num=round_num,
        latex_errors=latex_errors,
        max_minor_issues=max_minor_issues,
    )

    prior_summaries = (
        "\n".join(
            f"- Ch. {c.chapter_num} ('{c.title}'): {c.summary or c.objective}"
            for c in completed_chapters[-10:]
        )
        or "(None — this is Chapter 1.)"
    )

    if plan.structure_mode == "sectioned" and plan.sections:
        draft_blocks = [
            f"### Section {idx}: {sec.title}\n"
            f"(Brief: {sec.brief})\n\n"
            f"{sections_prose.get(idx, '')}"
            for idx, sec in enumerate(plan.sections, start=1)
        ]
        draft_text = "\n\n".join(draft_blocks)
    else:
        draft_text = sections_prose.get(1, "")

    chunk_limit = get_section_chunking_char_limit(config)
    chunk_notes_text = ""
    if (
        len(draft_text) > chunk_limit
        and plan.structure_mode == "sectioned"
        and len(plan.sections) > 1
    ):
        logging.info(
            "Chapter %d exceeds context chunking threshold (%d > %d chars); "
            "running per-section pre-reviews.",
            plan.chapter_num,
            len(draft_text),
            chunk_limit,
        )
        per_sec_findings: list[str] = []
        for idx, sec in enumerate(plan.sections, start=1):
            sec_prose = sections_prose.get(idx, "")
            sec_prompt = (
                f"Review Section {idx} ('{sec.title}') of Chapter "
                f"{plan.chapter_num} ('{plan.title}') in '{store.book_title}'.\n"
                f"Section brief: {sec.brief}\n"
                f"Scope boundaries (DO NOT violate): "
                f"{plan.scope_boundaries or '(None)'}\n\n"
                f"--- Section Text ---\n{sec_prose}\n--- End ---\n\n"
                "Check canon consistency (via `bm_*` tools), temporal/scope "
                "boundaries, brief adherence, and Markdown/LaTeX syntax. List "
                "concise MAJOR or MINOR findings (or 'No issues found')."
            )
            sec_report = call_llm_api(
                sec_prompt,
                config,
                system_prompt=(
                    "You are a section-level editorial critic checking canon "
                    "and scope boundaries."
                ),
                tools=read_tools,
                use_cache=False,
                telemetry=telemetry,
                stage="critic",
            )
            per_sec_findings.append(
                f"#### Section {idx}: {sec.title}\n"
                f"{(sec_report or 'No issues reported.').strip()}"
            )
        chunk_notes_text = (
            "\n--- Per-Section Critic Reports ---\n"
            + "\n\n".join(per_sec_findings)
            + "\n--- End Per-Section Reports ---\n"
        )
        draft_display = (
            "(Full chapter prose exceeded single-pass limit; review the "
            "per-section critic reports above and inspect specific vault "
            "notes if needed.)"
        )
    else:
        draft_display = draft_text

    latex_block = ""
    if latex_errors:
        latex_block = (
            "\n--- AUTOMATIC LATEX RENDER FAILURES (MANDATORY MAJOR DEFECTS) ---\n"
            + "\n".join(f"- {err}" for err in latex_errors)
            + "\nYou MUST report these in your critique so the Reviser fixes "
            "them.\n"
        )

    def _completion_check() -> str | None:
        if critic_state["critique"] is None:
            return (
                "You have not called `submit_critique` yet. Call "
                "`submit_critique` now with your verdict and assessment."
            )
        return None

    prompt = (
        f"You are the **Critic Agent** reviewing Chapter {plan.chapter_num} "
        f"('{plan.title}', mode='{plan.structure_mode}') of the {book_form} "
        f"'{store.book_title}' (Round {round_num}).\n\n"
        f"--- Chapter Plan ---\n"
        f"- Objective: {plan.objective}\n"
        f"- Writing Tone: {writing_tone}\n"
        f"- Scope Boundaries (MUST NOT be violated): "
        f"{plan.scope_boundaries or '(None)'}\n"
        f"- Formatting Notes: {plan.formatting_notes or 'Standard Markdown'}\n\n"
        f"--- Prior Chapters ---\n{prior_summaries}\n"
        f"{_format_prior_critique(prior_critique)}"
        f"{latex_block}"
        f"{chunk_notes_text}\n"
        f"--- Draft to Review ---\n{draft_display}\n--- End Draft ---\n\n"
        "EVALUATION CRITERIA:\n"
        "1. **Temporal & Epistemic Consistency**: Verify NO violation of "
        "`scope_boundaries` and that characters/readers only know facts "
        "established up to Chapter "
        f"{plan.chapter_num - 1} (verify via `bm_search`/`bm_read`/`bm_context`).\n"
        "2. **Canon & Basic Memory Consistency**: Names, facts, terminology, "
        "notation, and timeline match the knowledge graph.\n"
        "3. **Brief Adherence**: Fulfils objective, section briefs, and "
        "formatting notes.\n"
        "4. **Pacing & Non-Repetition**: Avoids repeating earlier chapters or "
        "sibling sections.\n"
        "5. **Style & Syntax**: Matches writing tone, valid Markdown/LaTeX, "
        f"and {get_language_directive(config)}\n\n"
        "Set `verdict='revise'` if at least one genuine `major` defect "
        "requires rewriting, or if there are more than "
        f"{max_minor_issues} `minor` issue(s) (flagging only affected section "
        f"titles when sectioned). Up to {max_minor_issues} minor issue(s) "
        "alone may receive `verdict='approve'`. "
        "Submit your review by calling `submit_critique`."
    )

    system_prompt = (
        "You are a discerning editorial Critic verifying canon consistency, "
        "temporal scope boundaries, and technical formatting using read-only "
        "Basic Memory tools. Always submit via `submit_critique`."
    )

    call_llm_api(
        prompt,
        config,
        system_prompt=system_prompt,
        tools=read_tools + critic_tools,
        use_cache=False,
        completion_check=_completion_check,
        max_nudges=2,
        telemetry=telemetry,
        stage="critic",
    )

    critique = critic_state.get("critique")
    if critique is None:
        raise RuntimeError(
            f"Critic Agent failed to submit critique for Chapter "
            f"{plan.chapter_num} round {round_num}."
        )
    if telemetry is not None:
        telemetry.record_critique(
            critique.verdict,
            auto_approved=critique.auto_approved_minor_only,
        )
    logging.info(
        "Phase 2C Round %d verdict for Chapter %d: '%s' (%d issue(s)).",
        round_num,
        plan.chapter_num,
        critique.verdict,
        len(critique.issues),
    )
    return critique
