"""Phase 3A: Post-generation Global Manuscript Reviewer & targeted edits."""

from __future__ import annotations

import logging
import pathlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from src.constants import (
    DEFAULT_ENABLE_GLOBAL_REVIEW,
    DEFAULT_MAX_GLOBAL_REVIEW_CHAPTERS,
)
from src.generators.common import check_stop_requested, get_language_directive
from src.generators.critic import run_pre_critique_latex_check
from src.generators.writer import revise_chapter, summarise_chapter
from src.llm.api import call_llm_api
from src.llm.book_tools import create_global_review_tools
from src.llm.memory_tools import create_memory_read_tools
from src.memory.book_memory import BookMemoryStore, get_consolidation_interval
from src.models import (
    ChapterCritique,
    ChapterPlan,
    CompletedChapter,
    CritiqueIssue,
    GlobalReviewChangeRequest,
    GlobalReviewReport,
    RunTelemetry,
    SectionContent,
)


def _check_latex_errors(
    plan: ChapterPlan,
    sections_prose: Mapping[int, str],
    equation_image_dir: pathlib.Path,
) -> list[str]:
    errors: list[str] = []
    if plan.structure_mode == "sectioned" and plan.sections:
        for idx, sec in enumerate(plan.sections, start=1):
            errors.extend(
                run_pre_critique_latex_check(
                    sections_prose.get(idx, ""),
                    equation_image_dir,
                    section_label=sec.title,
                )
            )
    else:
        errors.extend(
            run_pre_critique_latex_check(sections_prose.get(1, ""), equation_image_dir)
        )
    return errors


def _restore_pre_edit_prose(
    store: BookMemoryStore,
    plan: ChapterPlan,
    original_prose: Mapping[int, str],
) -> None:
    if plan.structure_mode == "continuous":
        store.save_chapter_prose(
            plan.chapter_num, plan.title, original_prose.get(1, "")
        )
        return
    for idx, sec in enumerate(plan.sections, start=1):
        store.save_section_prose(
            plan.chapter_num,
            idx,
            sec.title,
            original_prose.get(idx, ""),
            chapter_title=plan.title,
        )


def _build_synthetic_critique(
    requests: Sequence[GlobalReviewChangeRequest],
    overall_assessment: str,
) -> ChapterCritique:
    issues: list[CritiqueIssue] = []
    affected: list[str] = []
    for req in requests:
        for sec in req.affected_sections:
            if sec and sec not in affected:
                affected.append(sec)
        sec_label = req.affected_sections[0] if req.affected_sections else ""
        issues.append(
            CritiqueIssue(
                severity="major",
                category=req.category or "coherence",
                section=sec_label,
                description=req.description,
                suggestion=req.suggestion,
            )
        )
    return ChapterCritique(
        round_num=1,
        verdict="revise",
        overall_assessment=overall_assessment,
        affected_sections=tuple(affected),
        issues=tuple(issues),
    )


def _build_sections_tuple(
    plan: ChapterPlan,
    sections_prose: Mapping[int, str],
) -> tuple[SectionContent, ...]:
    if plan.structure_mode == "sectioned" and plan.sections:
        return tuple(
            SectionContent(
                title=sec.title,
                content=sections_prose.get(idx, ""),
            )
            for idx, sec in enumerate(plan.sections, start=1)
        )
    return (
        SectionContent(
            title=plan.title,
            content=sections_prose.get(1, ""),
        ),
    )


def _run_global_reviewer_agent(
    config: dict[str, Any],
    store: BookMemoryStore,
    completed_chapters: Sequence[CompletedChapter],
    max_chapters_to_edit: int,
    *,
    telemetry: RunTelemetry | None = None,
) -> GlobalReviewReport:
    blueprint = store.load_book_blueprint()
    book_form = blueprint.book_form if blueprint else "book"
    writing_tone = blueprint.writing_tone if blueprint else ""
    bp_text = blueprint.blueprint if blueprint else ""
    vault_overview = store.build_vault_overview()
    chapter_nums = [c.chapter_num for c in completed_chapters]
    chapter_digest = "\n".join(
        f"- Chapter {c.chapter_num}: '{c.title}' [{c.structure_mode}] — "
        f"{c.summary or c.objective}"
        for c in completed_chapters
    )

    read_tools = create_memory_read_tools(store)
    review_tools, review_state = create_global_review_tools(
        chapter_nums=chapter_nums,
        max_chapters_to_edit=max_chapters_to_edit,
    )

    def _completion_check() -> str | None:
        if review_state.get("report") is None:
            return (
                "You have not called `submit_global_review` yet. Call "
                "`submit_global_review` now with your assessment and verdict."
            )
        return None

    edit_policy = (
        "Read-only review mode (`max_global_review_chapters=0`): set "
        "`verdict='approve'` and omit `change_requests`."
        if max_chapters_to_edit == 0
        else (
            f"If harmonising edits are genuinely needed, set "
            f"`verdict='revise'` and request targeted changes for at most "
            f"{max_chapters_to_edit} chapter(s). Focus ONLY on book-wide "
            "coherence (dropped threads, opening-to-ending alignment, "
            "terminology/notation drift, cross-chapter repetition); do NOT "
            "request structural plot rewrites that break neighbouring chapters."
        )
    )

    prompt = (
        f"You are the post-generation **Global Manuscript Reviewer** "
        f"performing a final publishing-editor review of '{store.book_title}' "
        f"({book_form}, tone: {writing_tone}).\n\n"
        f"--- Book Blueprint ---\n{bp_text or '(None)'}\n\n"
        f"--- Completed Chapters ({len(completed_chapters)}) ---\n"
        f"{chapter_digest or '(None)'}\n\n"
        f"--- Knowledge Graph Overview ---\n"
        f"{vault_overview or '(None)'}\n\n"
        "YOUR TASKS:\n"
        "1. Inspect the finished manuscript and canon via `bm_list`, "
        "`bm_search`, `bm_read`, and `bm_context`.\n"
        "2. Evaluate opening-to-ending alignment, dropped threads, "
        "terminology/notation consistency, and pacing across the whole book.\n"
        f"3. {edit_policy}\n"
        "4. Submit your report via `submit_global_review`.\n"
        f"{get_language_directive(config)}"
    )
    system_prompt = (
        "You are a publishing-house Global Manuscript Reviewer inspecting a "
        "completed book via read-only Basic Memory tools. Always submit your "
        "assessment via `submit_global_review`."
    )

    res = call_llm_api(
        prompt,
        config,
        system_prompt=system_prompt,
        tools=read_tools + review_tools,
        use_cache=False,
        completion_check=_completion_check,
        max_nudges=2,
        telemetry=telemetry,
        stage="global_reviewer",
    )

    report = review_state.get("report")
    if isinstance(report, GlobalReviewReport):
        return report

    fallback_text = (res or "").strip() or (
        f"Global review completed for '{store.book_title}' with no edits."
    )
    return GlobalReviewReport(
        verdict="approve",
        overall_assessment=fallback_text,
        status="complete",
    )


def _apply_chapter_revision(
    config: dict[str, Any],
    store: BookMemoryStore,
    plan: ChapterPlan,
    requests: Sequence[GlobalReviewChangeRequest],
    overall_assessment: str,
    completed_chapters: Sequence[CompletedChapter],
    equation_image_dir: pathlib.Path,
    *,
    telemetry: RunTelemetry | None = None,
    stop_event: Any = None,
) -> list[str]:
    original_prose = store.load_chapter_sections_prose(plan)
    prior_chapters = [c for c in completed_chapters if c.chapter_num < plan.chapter_num]
    critique = _build_synthetic_critique(requests, overall_assessment)
    updated_prose = revise_chapter(
        config,
        store,
        plan,
        original_prose,
        critique,
        prior_chapters,
        telemetry=telemetry,
        stop_event=stop_event,
    )

    latex_errors = _check_latex_errors(plan, updated_prose, equation_image_dir)
    if latex_errors:
        logging.warning(
            "Global review edit on Chapter %d introduced %d LaTeX error(s); "
            "attempting bounded repair.",
            plan.chapter_num,
            len(latex_errors),
        )
        latex_critique = ChapterCritique(
            round_num=2,
            verdict="revise",
            overall_assessment="Fix LaTeX rendering errors from global edit.",
            affected_sections=critique.affected_sections,
            issues=tuple(
                CritiqueIssue(
                    severity="major",
                    category="formatting",
                    description=err,
                    suggestion="Fix the LaTeX expression so it renders.",
                )
                for err in latex_errors
            ),
            latex_errors=tuple(latex_errors),
        )
        repaired_prose = revise_chapter(
            config,
            store,
            plan,
            updated_prose,
            latex_critique,
            prior_chapters,
            telemetry=telemetry,
            stop_event=stop_event,
        )
        if _check_latex_errors(plan, repaired_prose, equation_image_dir):
            logging.warning(
                "LaTeX repair failed for Chapter %d; reverting global edit.",
                plan.chapter_num,
            )
            _restore_pre_edit_prose(store, plan, original_prose)
            return []
        updated_prose = repaired_prose

    if updated_prose == original_prose:
        return []

    summary_text = summarise_chapter(
        config,
        store,
        plan,
        updated_prose,
        telemetry=telemetry,
    )
    store.save_chapter_summary(plan.chapter_num, plan.title, summary_text)
    sections_tuple = _build_sections_tuple(plan, updated_prose)
    full_prose = CompletedChapter(
        chapter_num=plan.chapter_num,
        title=plan.title,
        structure_mode=plan.structure_mode,
        sections=sections_tuple,
    ).full_prose
    upd_stats = store.update_book_memory_after_chapter(
        config,
        plan.title,
        full_prose,
        plan.chapter_num,
        sections=sections_tuple,
        telemetry=telemetry,
    )
    return list(upd_stats.get("paths", []))


def run_global_review_and_edits(
    config: dict[str, Any],
    store: BookMemoryStore,
    completed_chapters: Sequence[CompletedChapter],
    *,
    equation_image_dir: pathlib.Path,
    telemetry: RunTelemetry | None = None,
    stop_event: Any = None,
) -> GlobalReviewReport | None:
    """
    Runs Phase 3A: global manuscript review, targeted chapter revisions, and
    Basic Memory resynchronisation before Phase 3B summary and publishing.
    """
    gen_params = config.get("generation_params", {})
    enabled = bool(gen_params.get("enable_global_review", DEFAULT_ENABLE_GLOBAL_REVIEW))
    if not enabled:
        logging.info("Phase 3A: Global manuscript review disabled; skipping.")
        return None

    existing = store.load_global_review()
    if existing is not None and existing.status == "complete":
        logging.info("Phase 3A: Reusing completed global review from Basic Memory.")
        return existing

    max_chapters_to_edit = max(
        0,
        int(
            gen_params.get(
                "max_global_review_chapters",
                DEFAULT_MAX_GLOBAL_REVIEW_CHAPTERS,
            )
        ),
    )

    if existing is None:
        check_stop_requested(stop_event)
        logging.info("Phase 3A: Running Global Manuscript Reviewer...")
        report = _run_global_reviewer_agent(
            config,
            store,
            completed_chapters,
            max_chapters_to_edit,
            telemetry=telemetry,
        )
        store.save_global_review(report)
    else:
        logging.info(
            "Phase 3A: Resuming in-progress global review (applied chapters=%s).",
            list(existing.applied_chapters),
        )
        report = existing

    if report.verdict == "revise" and report.change_requests:
        grouped: dict[int, list[GlobalReviewChangeRequest]] = defaultdict(list)
        for req in report.change_requests:
            grouped[req.chapter_num].append(req)

        recently_touched: list[str] = []
        for ch_num in sorted(grouped):
            if ch_num in report.applied_chapters:
                continue
            check_stop_requested(stop_event)
            plan = store.load_chapter_plan(ch_num)
            if plan is None:
                logging.warning(
                    "Global review skipping Chapter %d: plan not found.",
                    ch_num,
                )
                report = store.mark_global_review_chapter_applied(ch_num)
                continue
            logging.info(
                "Phase 3A: Applying %d global review request(s) to Chapter %d.",
                len(grouped[ch_num]),
                ch_num,
            )
            touched = _apply_chapter_revision(
                config,
                store,
                plan,
                grouped[ch_num],
                report.overall_assessment,
                completed_chapters,
                equation_image_dir,
                telemetry=telemetry,
                stop_event=stop_event,
            )
            recently_touched.extend(touched)
            report = store.mark_global_review_chapter_applied(ch_num)

        consolidation_interval = get_consolidation_interval(config)
        if consolidation_interval > 0 and recently_touched:
            store.run_consolidation_pass(
                config,
                candidate_paths=recently_touched,
                telemetry=telemetry,
            )

    return store.mark_global_review_complete()
