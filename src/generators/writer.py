"""Phase 2B/2C-revise/2D-summarise: Writer, Reviser, and Chapter Summariser."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.generators.common import (
    check_stop_requested,
    get_language_directive,
    strip_leading_heading,
)
from src.llm.api import call_llm_api
from src.llm.memory_tools import create_memory_read_tools
from src.llm.provider import get_editorial_summary_window
from src.memory.book_memory import BookMemoryStore
from src.models import (
    ChapterCritique,
    ChapterPlan,
    CompletedChapter,
    RunTelemetry,
)

_META_REPLY_HINTS: tuple[str, ...] = (
    "i have revised",
    "i have updated",
    "here is a summary of",
    "summary of changes",
    "changes made:",
)


def _brief_section_digest(prose: str, max_chars: int = 350) -> str:
    cleaned = re.sub(r"\s+", " ", (prose or "").strip())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _format_prior_chapters(
    completed_chapters: Sequence[CompletedChapter],
    window_size: int,
) -> str:
    if not completed_chapters:
        return "This is the first chapter of the book."
    cutoff = max(0, len(completed_chapters) - window_size)
    lines: list[str] = []
    for ch in completed_chapters[:cutoff]:
        lines.append(
            f"- Ch. {ch.chapter_num} ('{ch.title}'): "
            f"{_brief_section_digest(ch.summary or ch.objective, 140)}"
        )
    for ch in completed_chapters[cutoff:]:
        lines.append(
            f"- Chapter {ch.chapter_num} ('{ch.title}'): {ch.summary or ch.objective}"
        )
    return "\n".join(lines)


def _is_valid_revision(original: str, candidate: str | None) -> tuple[bool, str]:
    """Guards against overwriting a draft with an empty or meta-reply stub."""
    if not candidate or not candidate.strip():
        return False, "Revision response was empty."
    orig_clean = original.strip()
    cand_clean = candidate.strip()
    if len(orig_clean) >= 200 and len(cand_clean) < int(len(orig_clean) * 0.50):
        return (
            False,
            f"Revision suspiciously short ({len(cand_clean)} chars vs "
            f"original {len(orig_clean)} chars).",
        )
    lines = [ln.strip() for ln in cand_clean.splitlines() if ln.strip()]
    first_lower = lines[0].lower() if lines else ""
    if len(lines) <= 4 and any(h in first_lower for h in _META_REPLY_HINTS):
        return (
            False,
            "Revision appears to be a meta-summary rather than full prose.",
        )
    return True, ""


def _build_writer_context(
    config: dict[str, Any],
    store: BookMemoryStore,
    completed_chapters: Sequence[CompletedChapter],
) -> dict[str, Any]:
    meta = store.load_book_metadata()
    gen_params = config.get("generation_params", {})
    future_slugs = store.get_future_book_slugs()
    read_tools = create_memory_read_tools(
        store,
        hide_director_notes=True,
        future_book_slugs=future_slugs,
    )
    window_size = get_editorial_summary_window(config)
    return {
        "book_form": str(meta.get("book_form") or "book"),
        "writing_tone": str(
            meta.get("writing_tone")
            or gen_params.get("writing_tone")
            or "clear, engaging, and cohesive"
        ),
        "setting": str(meta.get("setting") or gen_params.get("setting") or ""),
        "instructions": str(gen_params.get("book_instructions") or "").strip(),
        "future_slugs": future_slugs,
        "read_tools": read_tools,
        "vault_overview": store.build_vault_overview(exclude_future_books=future_slugs),
        "taxonomy_text": store.format_taxonomy_for_prompt(),
        "prior_summary": _format_prior_chapters(completed_chapters, window_size),
    }


def write_chapter(
    config: dict[str, Any],
    store: BookMemoryStore,
    plan: ChapterPlan,
    completed_chapters: Sequence[CompletedChapter],
    *,
    telemetry: RunTelemetry | None = None,
    stop_event: Any = None,
) -> dict[int, str]:
    """
    Executes Stage 2B for ``plan`` using Temporal-Firewalled ``bm_*`` tools.

    Supports both ``continuous`` single-pass chapters and ``sectioned``
    chapters with per-section checkpoints and intra-chapter continuity.
    """
    ctx = _build_writer_context(config, store, completed_chapters)
    loaded = store.load_chapter_sections_prose(plan)
    hints_str = ", ".join(plan.relevant_memory_hints) or "(Use bm_search)"
    lang_dir = get_language_directive(config)

    system_prompt = (
        f"You are an accomplished author writing a {ctx['book_form']} titled "
        f"'{store.book_title}'. Before writing, use the Basic Memory read "
        "tools (`bm_search`, `bm_context`, `bm_read`, `bm_find`, `bm_list`) to "
        "verify established facts, voices, terminology, and prior chapters. "
        "Strictly respect all `scope_boundaries`. Output only polished prose "
        "without meta-commentary."
    )

    if plan.structure_mode == "continuous":
        check_stop_requested(stop_event)
        if 1 in loaded:
            logging.info(
                "Reusing checkpointed prose for Chapter %d ('%s').",
                plan.chapter_num,
                plan.title,
            )
            return {1: loaded[1]}

        logging.info(
            "Phase 2B: Writing continuous Chapter %d: '%s'...",
            plan.chapter_num,
            plan.title,
        )
        word_hint = (
            f"Write approximately {plan.target_words} words."
            if plan.target_words > 0
            else "Write at an appropriate, thorough length."
        )
        prompt = (
            f"Write Chapter {plan.chapter_num} of '{store.book_title}' "
            f"({ctx['book_form']}).\n\n"
            f"--- Book Context ---\n"
            f"- Writing Tone: {ctx['writing_tone']}\n"
            f"- Setting / Scope: {ctx['setting']}\n"
            f"- Guidance: {ctx['instructions'] or '(None)'}\n\n"
            f"--- Prior Chapters ---\n{ctx['prior_summary']}\n\n"
            f"--- Current Chapter Plan ---\n"
            f"- Chapter {plan.chapter_num}: {plan.title}\n"
            f"- Objective: {plan.objective}\n"
            f"- Scope Boundaries (DO NOT violate): "
            f"{plan.scope_boundaries or '(None)'}\n"
            f"- Formatting Notes: "
            f"{plan.formatting_notes or 'Standard Markdown'}\n"
            f"- Relevant Memory Hints: {hints_str}\n\n"
            f"--- Knowledge Graph Overview ---\n"
            f"{ctx['vault_overview'] or '(None)'}\n\n"
            f"--- Taxonomy ---\n{ctx['taxonomy_text']}\n\n"
            "INSTRUCTIONS:\n"
            "1. Query Basic Memory read tools first for relevant dossiers, "
            "concepts, and prior chapter summaries.\n"
            f"2. {word_hint}\n"
            "3. Do NOT repeat the chapter title heading at the top.\n"
            "4. Separate paragraphs with blank lines; precede lists with a "
            "blank line; use `$...$` / `$$...$$` for any LaTeX math.\n"
            f"5. {lang_dir}\n"
            "Output *only* the chapter prose."
        )
        raw = call_llm_api(
            prompt,
            config,
            system_prompt=system_prompt,
            tools=ctx["read_tools"],
            use_cache=False,
            telemetry=telemetry,
            stage="writer",
        )
        prose = (
            strip_leading_heading(raw, plan.title)
            if raw
            else f"**Content generation failed for Chapter '{plan.title}'.**"
        )
        store.save_chapter_prose(plan.chapter_num, plan.title, prose)
        return {1: prose}

    # --- Sectioned chapter loop ---
    sections_out: dict[int, str] = {}
    prior_digests: list[str] = []
    total_secs = len(plan.sections)
    sec_outline_lines = [
        f"{idx}. {sec.title}: {sec.brief}"
        for idx, sec in enumerate(plan.sections, start=1)
    ]
    sec_outline_text = "\n".join(sec_outline_lines)

    for idx, sec in enumerate(plan.sections, start=1):
        check_stop_requested(stop_event)
        if idx in loaded:
            logging.info(
                "Reusing checkpointed Chapter %d Section %d/%d ('%s').",
                plan.chapter_num,
                idx,
                total_secs,
                sec.title,
            )
            prose = loaded[idx]
        else:
            logging.info(
                "Phase 2B: Writing Chapter %d Section %d/%d: '%s'...",
                plan.chapter_num,
                idx,
                total_secs,
                sec.title,
            )
            sec_words = sec.target_words or (
                max(400, plan.target_words // max(1, total_secs))
                if plan.target_words > 0
                else 0
            )
            word_hint = (
                f"Write approximately {sec_words} words."
                if sec_words > 0
                else "Write thoroughly and cleanly."
            )
            intra_block = (
                "\n".join(prior_digests)
                if prior_digests
                else "(This is the opening section of the chapter.)"
            )
            prompt = (
                f"Write Section {idx} of {total_secs} in Chapter "
                f"{plan.chapter_num} ('{plan.title}') of '{store.book_title}' "
                f"({ctx['book_form']}).\n\n"
                f"--- Book Context ---\n"
                f"- Writing Tone: {ctx['writing_tone']}\n"
                f"- Setting / Scope: {ctx['setting']}\n"
                f"- Guidance: {ctx['instructions'] or '(None)'}\n\n"
                f"--- Prior Chapters ---\n{ctx['prior_summary']}\n\n"
                f"--- Chapter {plan.chapter_num} Plan ---\n"
                f"- Objective: {plan.objective}\n"
                f"- Full Section Plan:\n{sec_outline_text}\n"
                f"- Scope Boundaries (DO NOT violate): "
                f"{plan.scope_boundaries or '(None)'}\n"
                f"- Formatting Notes: "
                f"{plan.formatting_notes or 'Standard Markdown'}\n"
                f"- Relevant Memory Hints: {hints_str}\n\n"
                f"--- Earlier Sections in This Chapter ---\n{intra_block}\n\n"
                f"--- Current Section Task ---\n"
                f"- Section {idx}: {sec.title}\n"
                f"- Brief: {sec.brief}\n\n"
                f"--- Knowledge Graph Overview ---\n"
                f"{ctx['vault_overview'] or '(None)'}\n\n"
                "INSTRUCTIONS:\n"
                "1. Consult Basic Memory read tools for accurate facts, "
                "notation, and terminology.\n"
                f"2. {word_hint}\n"
                "3. Do NOT repeat the chapter or section title heading at the "
                "top.\n"
                "4. Maintain smooth continuity from earlier sections without "
                "repeating covered material.\n"
                "5. Separate paragraphs with blank lines, precede lists with a "
                "blank line, and use `$...$` / `$$...$$` for LaTeX math.\n"
                f"6. {lang_dir}\n"
                "Output *only* this section's prose."
            )
            raw = call_llm_api(
                prompt,
                config,
                system_prompt=system_prompt,
                tools=ctx["read_tools"],
                use_cache=False,
                telemetry=telemetry,
                stage="writer",
            )
            prose = (
                strip_leading_heading(raw, sec.title)
                if raw
                else f"**Content generation failed for Chapter "
                f"'{plan.title}', Section '{sec.title}'.**"
            )
            store.save_section_prose(
                plan.chapter_num,
                idx,
                sec.title,
                prose,
                chapter_title=plan.title,
            )

        sections_out[idx] = prose
        prior_digests.append(
            f"- Section {idx} ('{sec.title}'): {_brief_section_digest(prose)}"
        )

    return sections_out


def _perform_guarded_revision(
    prompt: str,
    original_prose: str,
    expected_title: str,
    config: dict[str, Any],
    read_tools: list[Any],
    system_prompt: str,
    telemetry: RunTelemetry | None,
) -> str:
    raw = call_llm_api(
        prompt,
        config,
        system_prompt=system_prompt,
        tools=read_tools,
        use_cache=False,
        telemetry=telemetry,
        stage="reviser",
    )
    candidate = strip_leading_heading(raw or "", expected_title) if raw else ""
    ok, reason = _is_valid_revision(original_prose, candidate)
    if ok:
        return candidate

    logging.warning(
        "Prose sanity guard rejected revision (%s); requesting full "
        "replacement text once.",
        reason,
    )
    nudge_prompt = (
        f"{prompt}\n\n"
        f"IMPORTANT CORRECTION: Your previous output was rejected ({reason}). "
        "Do NOT return a summary of edits or a partial snippet. Output the "
        "COMPLETE revised text in full."
    )
    retry_raw = call_llm_api(
        nudge_prompt,
        config,
        system_prompt=system_prompt,
        tools=read_tools,
        use_cache=False,
        telemetry=telemetry,
        stage="reviser",
    )
    retry_cand = (
        strip_leading_heading(retry_raw or "", expected_title) if retry_raw else ""
    )
    ok_retry, reason_retry = _is_valid_revision(original_prose, retry_cand)
    if ok_retry:
        return retry_cand

    logging.warning(
        "Prose sanity guard rejected retry (%s); preserving prior valid draft.",
        reason_retry,
    )
    return original_prose


def _resolve_affected_indices(
    plan: ChapterPlan, affected_sections: Sequence[str]
) -> list[int]:
    if not affected_sections:
        return list(range(1, len(plan.sections) + 1))
    matched: list[int] = []
    targets = [s.strip().lower() for s in affected_sections if s.strip()]
    for idx, sec in enumerate(plan.sections, start=1):
        sec_l = sec.title.strip().lower()
        if any(t == sec_l or t in sec_l or sec_l in t for t in targets):
            matched.append(idx)
    return matched if matched else list(range(1, len(plan.sections) + 1))


def revise_chapter(
    config: dict[str, Any],
    store: BookMemoryStore,
    plan: ChapterPlan,
    sections_prose: Mapping[int, str],
    critique: ChapterCritique,
    completed_chapters: Sequence[CompletedChapter],
    *,
    telemetry: RunTelemetry | None = None,
    stop_event: Any = None,
) -> dict[int, str]:
    """
    Rewrites the drafted chapter or ONLY the ``affected_sections`` flagged by
    the Critic Agent, guarded against empty or truncated meta-replies.
    """
    ctx = _build_writer_context(config, store, completed_chapters)
    lang_dir = get_language_directive(config)
    updated = dict(sections_prose)

    system_prompt = (
        f"You are a careful Revision Editor refining a {ctx['book_form']} "
        f"titled '{store.book_title}'. Fix every flagged defect while "
        "preserving strengths, canon consistency, and full length. Use "
        "Basic Memory read tools when verifying facts. Output ONLY the full "
        "revised prose without meta-commentary."
    )

    if plan.structure_mode == "continuous":
        check_stop_requested(stop_event)
        original = updated.get(1, "")
        issues_text = (
            "\n".join(
                f"- [{iss.severity.upper()}] ({iss.category}) {iss.description}"
                + (f" | Fix: {iss.suggestion}" if iss.suggestion else "")
                for iss in critique.issues
            )
            or f"- {critique.overall_assessment}"
        )

        prompt = (
            f"Revise Chapter {plan.chapter_num} ('{plan.title}') of "
            f"'{store.book_title}'.\n\n"
            f"--- Critic Assessment (Round {critique.round_num}) ---\n"
            f"{critique.overall_assessment}\n\n"
            f"--- Issues to Fix ---\n{issues_text}\n\n"
            f"--- Scope Boundaries (DO NOT violate) ---\n"
            f"{plan.scope_boundaries or '(None)'}\n\n"
            f"--- Formatting Notes ---\n"
            f"{plan.formatting_notes or 'Standard Markdown'}\n\n"
            f"--- Current Draft ---\n{original}\n--- End Draft ---\n\n"
            "Return the COMPLETE revised chapter prose (not a diff or "
            "summary). Do NOT include the chapter title heading. "
            f"{lang_dir}"
        )
        revised = _perform_guarded_revision(
            prompt,
            original,
            plan.title,
            config,
            ctx["read_tools"],
            system_prompt,
            telemetry,
        )
        if revised != original:
            store.save_chapter_prose(plan.chapter_num, plan.title, revised)
        updated[1] = revised
        return updated

    # --- Sectioned targeted revision ---
    affected_indices = _resolve_affected_indices(plan, critique.affected_sections)
    sibling_digests = {
        idx: _brief_section_digest(updated.get(idx, ""))
        for idx in range(1, len(plan.sections) + 1)
    }

    for idx in affected_indices:
        check_stop_requested(stop_event)
        sec = plan.sections[idx - 1]
        original = updated.get(idx, "")
        relevant_issues = [
            iss
            for iss in critique.issues
            if not iss.section
            or iss.section.strip().lower() in sec.title.strip().lower()
            or sec.title.strip().lower() in iss.section.strip().lower()
        ]
        issues_text = (
            "\n".join(
                f"- [{iss.severity.upper()}] ({iss.category}) {iss.description}"
                + (f" | Fix: {iss.suggestion}" if iss.suggestion else "")
                for iss in relevant_issues
            )
            or f"- {critique.overall_assessment}"
        )

        siblings_text = "\n".join(
            f"- Section {j} ('{plan.sections[j - 1].title}'): {sibling_digests[j]}"
            for j in range(1, len(plan.sections) + 1)
            if j != idx
        )
        prompt = (
            f"Revise ONLY Section {idx} ('{sec.title}') of Chapter "
            f"{plan.chapter_num} ('{plan.title}') in '{store.book_title}'.\n\n"
            f"--- Section Brief ---\n{sec.brief}\n\n"
            f"--- Sibling Sections Context (kept unchanged) ---\n"
            f"{siblings_text or '(None)'}\n\n"
            f"--- Issues Flagged for This Section ---\n{issues_text}\n\n"
            f"--- Scope Boundaries ---\n"
            f"{plan.scope_boundaries or '(None)'}\n\n"
            f"--- Formatting Notes ---\n"
            f"{plan.formatting_notes or 'Standard Markdown'}\n\n"
            f"--- Current Section Draft ---\n{original}\n--- End Draft ---\n\n"
            "Return the COMPLETE revised text for this section only (no "
            f"section heading at top). {lang_dir}"
        )
        revised = _perform_guarded_revision(
            prompt,
            original,
            sec.title,
            config,
            ctx["read_tools"],
            system_prompt,
            telemetry,
        )
        if revised != original:
            store.save_section_prose(
                plan.chapter_num,
                idx,
                sec.title,
                revised,
                chapter_title=plan.title,
            )
        updated[idx] = revised

    return updated


def summarise_chapter(
    config: dict[str, Any],
    store: BookMemoryStore,
    plan: ChapterPlan,
    sections_prose: Mapping[int, str],
    *,
    telemetry: RunTelemetry | None = None,
) -> str:
    """Summarises the final approved/revised prose of a chapter."""
    logging.info(
        "Phase 2D: Summarising Chapter %d ('%s')...",
        plan.chapter_num,
        plan.title,
    )
    meta = store.load_book_metadata()
    book_form = str(meta.get("book_form") or "book")
    writing_tone = str(meta.get("writing_tone") or "")

    if plan.structure_mode == "sectioned" and plan.sections:
        parts = [
            f"## {sec.title}\n\n{sections_prose.get(idx, '')}"
            for idx, sec in enumerate(plan.sections, start=1)
        ]
        full_text = "\n\n".join(parts)
    else:
        full_text = sections_prose.get(1, "")

    if not full_text.strip():
        return plan.objective

    prompt = (
        f"Summarise Chapter {plan.chapter_num} ('{plan.title}') of the "
        f"{book_form} '{store.book_title}' in one concise paragraph.\n"
        f"Writing tone: {writing_tone or 'neutral'}.\n\n"
        f"--- Chapter Content ---\n{full_text}\n--- End Chapter Content ---\n\n"
        "Capture the key developments, concepts established, or narrative "
        "turning points. Output *only* the summary paragraph.\n"
        f"{get_language_directive(config)}"
    )
    result = call_llm_api(
        prompt,
        config,
        use_cache=False,
        telemetry=telemetry,
        stage="summary",
    )
    cleaned = (result or "").strip()
    return cleaned if cleaned else plan.objective
