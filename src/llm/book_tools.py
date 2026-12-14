"""Flat-schema Tau ``AgentTool`` factories for book pipeline stages."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from tau_agent.messages import TextContent
from tau_agent.tools import AgentTool, AgentToolResult
from tau_agent.types import JSONValue

from src.constants import DEFAULT_MAX_MINOR_ISSUES
from src.memory.book_memory import CategorySpec, slugify_category
from src.models import (
    BookBlueprint,
    BookStructure,
    ChapterCritique,
    ChapterPlan,
    CompletedChapter,
    CopyrightMode,
    CritiqueIssue,
    CritiqueSeverity,
    CritiqueVerdict,
    GlobalReviewChangeRequest,
    GlobalReviewReport,
    GlobalReviewStatus,
    PartPlan,
    PublishingPlan,
    SectionPlan,
    StructureMode,
    UniverseRelation,
)

if TYPE_CHECKING:
    from src.memory.book_memory import BookMemoryStore


def _tool_text(text: str) -> AgentToolResult:
    return AgentToolResult(content=[TextContent(text=text)])


def _tool_error(message: str) -> AgentToolResult:
    logging.warning("Book action tool error: %s", message)
    return _tool_text(f"Error: {message}")


def _strip_chapter_prefix(title: str) -> str:
    cleaned = re.sub(
        r"^(?:chapter|ch\.?)\s*\d+\s*[:.\-—]+\s*",
        "",
        str(title or "").strip(),
        flags=re.IGNORECASE,
    ).strip()
    return cleaned or str(title or "").strip()


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [p.strip() for p in value.split(",") if p.strip()]
    return []


# ---------------------------------------------------------------------------
# Phase 1: Book Architect Tools
# ---------------------------------------------------------------------------


def create_architect_tools(
    store: BookMemoryStore,
    config: Mapping[str, Any],
) -> tuple[list[AgentTool], dict[str, Any]]:
    """
    Creates ``define_taxonomy`` and ``save_book_blueprint`` tools for Phase 1.
    """
    state: dict[str, Any] = {
        "taxonomy_defined": False,
        "categories": [],
        "blueprint": None,
    }
    gen_params = config.get("generation_params", {})
    if not isinstance(gen_params, Mapping):
        gen_params = {}

    async def _define_taxonomy(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        raw_cats = arguments.get("categories")
        if not isinstance(raw_cats, list) or not raw_cats:
            return _tool_error(
                "define_taxonomy requires a non-empty 'categories' array."
            )

        specs: list[CategorySpec] = []
        seen: set[str] = set()
        for entry in raw_cats:
            if isinstance(entry, Mapping):
                folder = slugify_category(str(entry.get("folder") or ""))
                note_type = slugify_category(str(entry.get("note_type") or folder))
                desc = str(entry.get("description") or "").strip()
                ex_tags = tuple(_as_str_list(entry.get("example_tags")))
            elif isinstance(entry, str) and ":" in entry:
                left, desc = entry.split(":", 1)
                folder = slugify_category(left)
                note_type = slugify_category(folder.rstrip("s") or folder)
                desc = desc.strip()
                ex_tags = ()
            else:
                continue

            if not folder or folder == "books" or folder in seen:
                continue
            seen.add(folder)
            specs.append(
                CategorySpec(
                    folder=folder,
                    note_type=note_type or folder,
                    description=desc or f"Universe notes for {folder}.",
                    example_tags=ex_tags,
                )
            )

        if not specs:
            return _tool_error(
                "No valid categories were parsed. Provide 2-7 categories "
                "with 'folder' and 'description'."
            )
        if len(specs) > 7:
            specs = specs[:7]

        merged = store.discover_or_seed_taxonomy(proposed=specs)
        state["taxonomy_defined"] = True
        state["categories"] = merged
        folder_list = ", ".join(f"{c.folder}/" for c in merged)
        return _tool_text(
            f"Registered taxonomy with {len(merged)} categories: {folder_list}"
        )

    async def _save_book_blueprint(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        raw_title = str(arguments.get("book_title") or "").strip()
        raw_tone = str(arguments.get("writing_tone") or "").strip()
        raw_form = str(arguments.get("book_form") or "").strip()
        raw_bp = str(arguments.get("blueprint") or "").strip()
        raw_dir = str(arguments.get("initial_direction") or "").strip()

        if not raw_bp or not raw_dir or not raw_form:
            return _tool_error(
                "save_book_blueprint requires non-empty 'book_form', "
                "'blueprint', and 'initial_direction'."
            )

        cfg_title = str(gen_params.get("book_title") or "").strip()
        cfg_tone = str(gen_params.get("writing_tone") or "").strip()
        cfg_setting = str(gen_params.get("setting") or "").strip()

        final_title = cfg_title or raw_title or store.book_title
        final_tone = cfg_tone or raw_tone or "clear, engaging, and cohesive"
        final_setting = cfg_setting or str(arguments.get("setting") or "").strip()

        rel_raw = str(arguments.get("universe_relation") or "standalone").strip()
        valid_rels = {
            "standalone",
            "sequel",
            "prequel",
            "parallel",
            "companion",
        }
        relation = cast(
            UniverseRelation,
            rel_raw if rel_raw in valid_rels else "standalone",
        )

        bp = BookBlueprint(
            book_title=final_title,
            writing_tone=final_tone,
            book_form=raw_form,
            blueprint=raw_bp,
            initial_direction=raw_dir,
            pacing_milestones=tuple(_as_str_list(arguments.get("pacing_milestones"))),
            estimated_chapter_range=str(
                arguments.get("estimated_chapter_range") or ""
            ).strip(),
            director_secrets=str(arguments.get("director_secrets") or "").strip(),
            setting=final_setting,
            target_scope=str(arguments.get("target_scope") or "").strip(),
            universe_relation=relation,
            timeline_position=str(arguments.get("timeline_position") or "").strip(),
            spoiler_books=tuple(_as_str_list(arguments.get("spoiler_books"))),
        )
        store.save_book_blueprint(bp)
        state["blueprint"] = bp
        return _tool_text(
            f"Saved master blueprint for '{bp.book_title}' "
            f"(form='{bp.book_form}', relation='{bp.universe_relation}')."
        )

    define_taxonomy_tool = AgentTool(
        name="define_taxonomy",
        label="Define Knowledge Graph Taxonomy",
        description=(
            "Register 2-7 domain-appropriate categories in taxonomy.md for "
            "this book's knowledge graph (merges non-destructively in shared "
            "universes)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "categories": {
                    "type": "array",
                    "description": "List of 2-7 taxonomy category specs.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "folder": {
                                "type": "string",
                                "description": "Kebab-case folder slug.",
                            },
                            "note_type": {
                                "type": "string",
                                "description": "Singular entity/note type.",
                            },
                            "description": {
                                "type": "string",
                                "description": "What belongs in this category.",
                            },
                            "example_tags": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Representative tags.",
                            },
                        },
                        "required": ["folder", "description"],
                    },
                }
            },
            "required": ["categories"],
        },
        execute_fn=_define_taxonomy,
        execution_mode="sequential",
    )

    save_blueprint_tool = AgentTool(
        name="save_book_blueprint",
        label="Save Master Book Blueprint",
        description=(
            "Commit the Director-only master blueprint, pacing milestones, "
            "secrets, and book metadata (initialising book.md)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "book_title": {
                    "type": "string",
                    "description": "Book title (user config overrides if set).",
                },
                "writing_tone": {
                    "type": "string",
                    "description": "Writing tone (user config overrides if set).",
                },
                "book_form": {
                    "type": "string",
                    "description": (
                        "Form/genre (e.g. novel, textbook, narrative history, "
                        "in-universe treatise)."
                    ),
                },
                "blueprint": {
                    "type": "string",
                    "description": "High-level arc, thesis, or master plan.",
                },
                "initial_direction": {
                    "type": "string",
                    "description": "Opening direction for Chapter 1.",
                },
                "pacing_milestones": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "3-6 major act/phase pacing milestones.",
                },
                "estimated_chapter_range": {
                    "type": "string",
                    "description": "Organic target range, e.g. '12-18 chapters'.",
                },
                "director_secrets": {
                    "type": "string",
                    "description": "Hidden twists or deferred reveals.",
                },
                "setting": {
                    "type": "string",
                    "description": "Setting or scope context.",
                },
                "target_scope": {
                    "type": "string",
                    "description": "Intended audience and depth.",
                },
                "universe_relation": {
                    "type": "string",
                    "enum": [
                        "standalone",
                        "sequel",
                        "prequel",
                        "parallel",
                        "companion",
                    ],
                    "description": "Relation to other books in the vault.",
                },
                "timeline_position": {
                    "type": "string",
                    "description": "Chronological placement in shared universe.",
                },
                "spoiler_books": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Book slugs set AFTER this book whose canon must be "
                        "hidden from the Writer (for prequels)."
                    ),
                },
            },
            "required": [
                "book_title",
                "writing_tone",
                "book_form",
                "blueprint",
                "initial_direction",
            ],
        },
        execute_fn=_save_book_blueprint,
        execution_mode="sequential",
    )

    return [define_taxonomy_tool, save_blueprint_tool], state


# ---------------------------------------------------------------------------
# Phase 2A: Editorial Director Tools
# ---------------------------------------------------------------------------


def create_editorial_tools(
    store: BookMemoryStore,
    config: Mapping[str, Any],
    *,
    completed_chapters: Sequence[CompletedChapter],
    next_chapter_num: int,
) -> tuple[list[AgentTool], dict[str, Any]]:
    """
    Creates ``plan_next_chapter`` and ``finish_book`` tools for Stage 2A.
    """
    state: dict[str, Any] = {
        "decision": None,
        "chapter_plan": None,
        "closing_rationale": "",
    }
    gen_params = config.get("generation_params", {})
    if not isinstance(gen_params, Mapping):
        gen_params = {}
    default_target_words = int(gen_params.get("target_words_per_chapter") or 2000)
    target_chapters = int(gen_params.get("target_chapters") or 0)

    async def _plan_next_chapter(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        raw_title = str(arguments.get("title") or "").strip()
        title = _strip_chapter_prefix(raw_title)
        objective = str(arguments.get("objective") or "").strip()
        mode_raw = str(arguments.get("structure_mode") or "").strip().lower()
        if not title or not objective:
            return _tool_error(
                "plan_next_chapter requires non-empty 'title' and 'objective'."
            )
        if mode_raw not in ("continuous", "sectioned"):
            return _tool_error("structure_mode must be 'continuous' or 'sectioned'.")
        mode: StructureMode = cast(StructureMode, mode_raw)

        parsed_sections: list[SectionPlan] = []
        raw_sections = arguments.get("sections") or []
        if isinstance(raw_sections, list):
            for entry in raw_sections:
                if isinstance(entry, Mapping):
                    sec_title = str(entry.get("title") or "").strip()
                    sec_brief = str(entry.get("brief") or "").strip()
                    sec_words = int(entry.get("target_words") or 0)
                    if sec_title:
                        parsed_sections.append(
                            SectionPlan(
                                title=sec_title,
                                brief=sec_brief or sec_title,
                                target_words=sec_words,
                            )
                        )
                elif isinstance(entry, str) and entry.strip():
                    if ":" in entry:
                        sec_title, sec_brief = entry.split(":", 1)
                    else:
                        sec_title, sec_brief = entry, entry
                    parsed_sections.append(
                        SectionPlan(
                            title=sec_title.strip(),
                            brief=sec_brief.strip(),
                        )
                    )

        if mode == "sectioned" and not parsed_sections:
            return _tool_error(
                "structure_mode='sectioned' requires a non-empty 'sections' "
                "list. Provide named sections or choose 'continuous'."
            )
        if mode == "continuous":
            parsed_sections = []

        target_words = int(arguments.get("target_words") or default_target_words)
        plan = ChapterPlan(
            chapter_num=next_chapter_num,
            title=title,
            objective=objective,
            structure_mode=mode,
            sections=tuple(parsed_sections),
            target_words=target_words,
            formatting_notes=str(arguments.get("formatting_notes") or "").strip(),
            scope_boundaries=str(arguments.get("scope_boundaries") or "").strip(),
            relevant_memory_hints=tuple(
                _as_str_list(arguments.get("relevant_memory_hints"))
            ),
            stage="planned",
            revision_round=0,
        )
        store.save_chapter_plan(plan)

        notes_update = str(arguments.get("editorial_notes_update") or "").strip()
        if notes_update:
            store.append_editorial_notes(
                notes_update, chapter_num=next_chapter_num, config=config
            )

        state["decision"] = "plan"
        state["chapter_plan"] = plan
        return _tool_text(
            f"Planned Chapter {next_chapter_num}: '{plan.title}' "
            f"(mode='{plan.structure_mode}', "
            f"sections={len(plan.sections)})."
        )

    async def _finish_book(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        rationale = str(arguments.get("closing_rationale") or "").strip()
        confirm_early = bool(arguments.get("confirm_early_finish", False))

        if len(completed_chapters) == 0:
            return _tool_error(
                "Cannot finish_book with 0 completed chapters. Call "
                "plan_next_chapter to plan Chapter 1."
            )

        if (
            target_chapters > 0
            and len(completed_chapters) < int(target_chapters * 0.6)
            and not confirm_early
        ):
            return _tool_text(
                f"EARLY_FINISH_WARNING: Only {len(completed_chapters)} of "
                f"{target_chapters} target chapters have been written (below "
                "60%). Continue with plan_next_chapter if more chapters are "
                "needed, or re-call finish_book with confirm_early_finish=true "
                "if the manuscript is genuinely complete."
            )

        notes_update = str(arguments.get("editorial_notes_update") or "").strip()
        if notes_update:
            store.append_editorial_notes(notes_update, config=config)

        store.mark_manuscript_complete(rationale)
        state["decision"] = "finish"
        state["closing_rationale"] = rationale
        return _tool_text(
            f"Marked manuscript complete after {len(completed_chapters)} chapter(s)."
        )

    plan_tool = AgentTool(
        name="plan_next_chapter",
        label="Plan Next Chapter",
        description=(
            "Define the plan and structure ('continuous' or 'sectioned') for "
            f"Chapter {next_chapter_num}."
        ),
        parameters={
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": ("Display title without any 'Chapter N:' prefix."),
                },
                "objective": {
                    "type": "string",
                    "description": "What this chapter accomplishes.",
                },
                "structure_mode": {
                    "type": "string",
                    "enum": ["continuous", "sectioned"],
                    "description": (
                        "Choose 'continuous' for uninterrupted prose or "
                        "'sectioned' for named subsections."
                    ),
                },
                "sections": {
                    "type": "array",
                    "description": "Named sections when mode is 'sectioned'.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "brief": {"type": "string"},
                            "target_words": {"type": "integer"},
                        },
                        "required": ["title", "brief"],
                    },
                },
                "target_words": {
                    "type": "integer",
                    "description": "Soft word target for the chapter.",
                },
                "formatting_notes": {
                    "type": "string",
                    "description": "Formatting guidance (LaTeX, tables, etc.).",
                },
                "scope_boundaries": {
                    "type": "string",
                    "description": (
                        "Explicitly state what must NOT be revealed or "
                        "introduced yet in this chapter."
                    ),
                },
                "relevant_memory_hints": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Suggested vault notes or topics to query.",
                },
                "editorial_notes_update": {
                    "type": "string",
                    "description": "Living note update for Director records.",
                },
            },
            "required": ["title", "objective", "structure_mode"],
        },
        execute_fn=_plan_next_chapter,
        execution_mode="sequential",
    )

    finish_tool = AgentTool(
        name="finish_book",
        label="Finish Book Manuscript",
        description=(
            "Declare that all chapters of the manuscript are complete and "
            "ready for Phase 3 publishing."
        ),
        parameters={
            "type": "object",
            "properties": {
                "closing_rationale": {
                    "type": "string",
                    "description": "Why the manuscript is complete now.",
                },
                "confirm_early_finish": {
                    "type": "boolean",
                    "description": (
                        "Set true only if intentionally finishing below 60% of "
                        "target_chapters."
                    ),
                },
                "editorial_notes_update": {
                    "type": "string",
                    "description": "Final Director note.",
                },
            },
            "required": ["closing_rationale"],
        },
        execute_fn=_finish_book,
        execution_mode="sequential",
    )

    return [plan_tool, finish_tool], state


# ---------------------------------------------------------------------------
# Phase 2C: Critic Agent Tool
# ---------------------------------------------------------------------------


def create_critic_tools(
    store: BookMemoryStore,
    *,
    chapter_num: int,
    round_num: int,
    latex_errors: Sequence[str] = (),
    max_minor_issues: int = DEFAULT_MAX_MINOR_ISSUES,
) -> tuple[list[AgentTool], dict[str, Any]]:
    """Creates ``submit_critique`` with major and minor-threshold gating."""
    state: dict[str, Any] = {"critique": None}
    minor_limit = max(0, int(max_minor_issues))
    precheck_errors = tuple(str(e).strip() for e in latex_errors if str(e).strip())

    async def _submit_critique(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        raw_verdict = str(arguments.get("verdict") or "").strip().lower()
        if raw_verdict not in ("approve", "revise"):
            return _tool_error("verdict must be 'approve' or 'revise'.")
        assessment = str(arguments.get("overall_assessment") or "").strip()
        if not assessment:
            return _tool_error(
                "submit_critique requires non-empty 'overall_assessment'."
            )

        issues: list[CritiqueIssue] = []
        raw_issues = arguments.get("issues")
        if isinstance(raw_issues, list):
            for entry in raw_issues:
                if not isinstance(entry, Mapping):
                    continue
                sev_raw = str(entry.get("severity") or "minor").strip().lower()
                sev: CritiqueSeverity = "major" if sev_raw == "major" else "minor"
                desc = str(entry.get("description") or "").strip()
                if not desc:
                    continue
                issues.append(
                    CritiqueIssue(
                        severity=sev,
                        category=str(entry.get("category") or "general").strip(),
                        section=str(entry.get("section") or "").strip(),
                        description=desc,
                        suggestion=str(entry.get("suggestion") or "").strip(),
                    )
                )

        for tex_err in precheck_errors:
            issues.append(
                CritiqueIssue(
                    severity="major",
                    category="formatting",
                    description=tex_err,
                    suggestion=(
                        "Fix the LaTeX expression so it parses and renders cleanly."
                    ),
                )
            )

        affected = tuple(_as_str_list(arguments.get("affected_sections")))
        verdict: CritiqueVerdict = cast(CritiqueVerdict, raw_verdict)
        auto_approved = False
        escalated_minor = False
        has_major = any(iss.severity == "major" for iss in issues)
        minor_count = sum(1 for iss in issues if iss.severity == "minor")

        if precheck_errors and verdict == "approve":
            verdict = "revise"

        if not has_major and not precheck_errors:
            if minor_count > minor_limit:
                if verdict == "approve":
                    verdict = "revise"
                escalated_minor = True
                if not affected:
                    seen_secs: list[str] = []
                    for iss in issues:
                        if iss.section and iss.section not in seen_secs:
                            seen_secs.append(iss.section)
                    affected = tuple(seen_secs)
            elif verdict == "revise":
                verdict = "approve"
                affected = ()
                auto_approved = True

        critique = ChapterCritique(
            round_num=round_num,
            verdict=verdict,
            overall_assessment=assessment,
            affected_sections=affected,
            issues=tuple(issues),
            latex_errors=precheck_errors,
            auto_approved_minor_only=auto_approved,
        )
        store.save_chapter_critique(chapter_num, critique)
        state["critique"] = critique
        if auto_approved:
            note = " (minor-only issues auto-approved)"
        elif escalated_minor:
            note = (
                f" (minor issues {minor_count} > threshold {minor_limit}; "
                "revision required)"
            )
        else:
            note = ""
        return _tool_text(
            f"Recorded critique round {round_num} for Chapter {chapter_num}: "
            f"verdict='{verdict}'{note} with {len(issues)} issue(s)."
        )

    critique_tool = AgentTool(
        name="submit_critique",
        label="Submit Chapter Critique",
        description=(
            "Submit structured critique verdict ('approve' or 'revise') and "
            "actionable issues for the current chapter."
        ),
        parameters={
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["approve", "revise"],
                    "description": (
                        "Use 'revise' when at least one 'major' defect must "
                        "be fixed or when 'minor' issues exceed "
                        f"{minor_limit}; otherwise use 'approve'."
                    ),
                },
                "overall_assessment": {
                    "type": "string",
                    "description": "Concise evaluation of the chapter.",
                },
                "affected_sections": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Section titles needing revision (for sectioned chapters)."
                    ),
                },
                "issues": {
                    "type": "array",
                    "description": "List of concrete issues found.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "severity": {
                                "type": "string",
                                "enum": ["major", "minor"],
                            },
                            "category": {"type": "string"},
                            "section": {"type": "string"},
                            "description": {"type": "string"},
                            "suggestion": {"type": "string"},
                        },
                        "required": ["severity", "description"],
                    },
                },
            },
            "required": ["verdict", "overall_assessment"],
        },
        execute_fn=_submit_critique,
        execution_mode="sequential",
    )

    return [critique_tool], state


# ---------------------------------------------------------------------------
# Phase 3A: Structuring & Publishing Tools
# ---------------------------------------------------------------------------


def create_publishing_tools(
    store: BookMemoryStore,
    config: Mapping[str, Any],
    *,
    chapter_nums: Sequence[int],
    matter_overrides: Mapping[str, Any],
) -> tuple[list[AgentTool], dict[str, Any]]:
    """
    Creates ``set_book_structure`` and ``set_publishing_plan`` for Stage 3A.
    """
    state: dict[str, Any] = {
        "structure": None,
        "publishing_plan": None,
    }
    expected_chapters = sorted(set(chapter_nums))
    gen_params = config.get("generation_params", {})
    if not isinstance(gen_params, Mapping):
        gen_params = {}
    fm_overrides = matter_overrides.get("front_matter", {})
    bm_overrides = matter_overrides.get("back_matter", {})

    def _apply_override(
        overrides: Mapping[str, Any], key: str, agent_val: bool
    ) -> bool:
        val = overrides.get(key, "auto")
        if isinstance(val, bool):
            return val
        return bool(agent_val)

    async def _set_book_structure(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        use_parts = bool(arguments.get("use_parts", False))
        raw_parts = arguments.get("parts") or []
        parts: list[PartPlan] = []

        if use_parts:
            if not isinstance(raw_parts, list) or not raw_parts:
                return _tool_error(
                    "use_parts=true requires a non-empty 'parts' list covering "
                    f"chapters {expected_chapters[0]}..{expected_chapters[-1]}."
                )
            for entry in raw_parts:
                if not isinstance(entry, Mapping):
                    continue
                p_title = str(entry.get("title") or "").strip()
                if not p_title:
                    return _tool_error("Every Part must have a non-empty title.")
                try:
                    start_ch = int(entry.get("start_chapter") or 0)
                    end_ch = int(entry.get("end_chapter") or 0)
                except (TypeError, ValueError):
                    return _tool_error(
                        f"Part '{p_title}' has non-integer chapter bounds."
                    )
                if start_ch > end_ch:
                    return _tool_error(
                        f"Part '{p_title}' has start_chapter ({start_ch}) > "
                        f"end_chapter ({end_ch})."
                    )
                parts.append(
                    PartPlan(
                        title=p_title,
                        subtitle=str(entry.get("subtitle") or "").strip(),
                        epigraph=str(entry.get("epigraph") or "").strip(),
                        start_chapter=start_ch,
                        end_chapter=end_ch,
                    )
                )
            covered: list[int] = []
            for part in parts:
                covered.extend(range(part.start_chapter, part.end_chapter + 1))
            if covered != expected_chapters:
                return _tool_error(
                    f"Parts must cover chapters {expected_chapters} "
                    f"contiguously in order with zero gaps or overlaps; got "
                    f"chapter sequence {covered}."
                )

        overrides_list: list[tuple[int, str]] = []
        valid_ch_set = set(expected_chapters)
        raw_overrides = arguments.get("chapter_title_overrides")
        if isinstance(raw_overrides, list):
            for entry in raw_overrides:
                if not isinstance(entry, Mapping):
                    continue
                try:
                    ch_num = int(entry.get("chapter_num") or 0)
                except (TypeError, ValueError):
                    continue
                ch_title = _strip_chapter_prefix(str(entry.get("title") or ""))
                if ch_num not in valid_ch_set:
                    return _tool_error(
                        f"chapter_title_overrides references unknown chapter "
                        f"{ch_num}; valid chapters: {expected_chapters}."
                    )
                if ch_title:
                    overrides_list.append((ch_num, ch_title))

        structure = BookStructure(
            use_parts=use_parts,
            parts=tuple(parts) if use_parts else (),
            chapter_title_overrides=tuple(overrides_list),
        )
        store.save_book_structure(structure)
        state["structure"] = structure
        return _tool_text(
            f"Saved book structure (use_parts={structure.use_parts}, "
            f"parts={len(structure.parts)}, "
            f"title_overrides={len(structure.chapter_title_overrides)})."
        )

    async def _set_publishing_plan(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        cfg_subtitle = str(gen_params.get("book_subtitle") or "").strip()
        agent_subtitle = str(arguments.get("book_subtitle") or "").strip()
        final_subtitle = cfg_subtitle or agent_subtitle

        mode_raw = str(arguments.get("copyright_mode") or "non_fiction").strip()
        valid_modes = {"fiction", "non_fiction", "hybrid"}
        if mode_raw not in valid_modes:
            return _tool_error(
                "copyright_mode must be 'fiction', 'non_fiction', or 'hybrid'."
            )
        copyright_mode: CopyrightMode = cast(CopyrightMode, mode_raw)

        plan = PublishingPlan(
            book_subtitle=final_subtitle,
            copyright_mode=copyright_mode,
            include_table_of_contents=_apply_override(
                fm_overrides,
                "table_of_contents",
                bool(arguments.get("include_table_of_contents", True)),
            ),
            include_dedication=_apply_override(
                fm_overrides,
                "dedication",
                bool(arguments.get("include_dedication", True)),
            ),
            include_foreword=_apply_override(
                fm_overrides,
                "foreword",
                bool(arguments.get("include_foreword", True)),
            ),
            include_preface=_apply_override(
                fm_overrides,
                "preface",
                bool(arguments.get("include_preface", True)),
            ),
            include_acknowledgements=_apply_override(
                fm_overrides,
                "acknowledgements",
                bool(arguments.get("include_acknowledgements", True)),
            ),
            include_appendix=_apply_override(
                bm_overrides,
                "appendix",
                bool(arguments.get("include_appendix", False)),
            ),
            include_glossary=_apply_override(
                bm_overrides,
                "glossary",
                bool(arguments.get("include_glossary", False)),
            ),
            include_bibliography=_apply_override(
                bm_overrides,
                "bibliography",
                bool(arguments.get("include_bibliography", False)),
            ),
            include_about_the_author=_apply_override(
                bm_overrides,
                "about_the_author",
                bool(arguments.get("include_about_the_author", True)),
            ),
            appendix_subsections=tuple(
                _as_str_list(arguments.get("appendix_subsections"))
            ),
            matter_notes=str(arguments.get("matter_notes") or "").strip(),
        )
        store.save_publishing_plan(plan)
        state["publishing_plan"] = plan
        return _tool_text(
            f"Saved publishing plan (subtitle='{plan.book_subtitle}', "
            f"copyright_mode='{plan.copyright_mode}')."
        )

    structure_tool = AgentTool(
        name="set_book_structure",
        label="Set Book Structure & Parts",
        description=(
            "Group chapters contiguously into Parts/Acts (or leave ungrouped) "
            "and optionally harmonise chapter display titles."
        ),
        parameters={
            "type": "object",
            "properties": {
                "use_parts": {
                    "type": "boolean",
                    "description": ("True to group chapters into Part/Act dividers."),
                },
                "parts": {
                    "type": "array",
                    "description": (
                        "Ordered contiguous Part definitions covering all "
                        "chapters when use_parts is true."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "subtitle": {"type": "string"},
                            "epigraph": {"type": "string"},
                            "start_chapter": {"type": "integer"},
                            "end_chapter": {"type": "integer"},
                        },
                        "required": ["title", "start_chapter", "end_chapter"],
                    },
                },
                "chapter_title_overrides": {
                    "type": "array",
                    "description": "Optional polished chapter display titles.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "chapter_num": {"type": "integer"},
                            "title": {"type": "string"},
                        },
                        "required": ["chapter_num", "title"],
                    },
                },
            },
            "required": ["use_parts"],
        },
        execute_fn=_set_book_structure,
        execution_mode="sequential",
    )

    pub_tool = AgentTool(
        name="set_publishing_plan",
        label="Set Publishing Plan",
        description=(
            "Select book subtitle, copyright disclaimer mode, and front/back "
            "matter elements."
        ),
        parameters={
            "type": "object",
            "properties": {
                "book_subtitle": {"type": "string"},
                "copyright_mode": {
                    "type": "string",
                    "enum": ["fiction", "non_fiction", "hybrid"],
                },
                "include_table_of_contents": {"type": "boolean"},
                "include_dedication": {"type": "boolean"},
                "include_foreword": {"type": "boolean"},
                "include_preface": {"type": "boolean"},
                "include_acknowledgements": {"type": "boolean"},
                "include_appendix": {"type": "boolean"},
                "include_glossary": {"type": "boolean"},
                "include_bibliography": {"type": "boolean"},
                "include_about_the_author": {"type": "boolean"},
                "appendix_subsections": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "matter_notes": {"type": "string"},
            },
            "required": [
                "copyright_mode",
                "include_table_of_contents",
                "include_dedication",
                "include_foreword",
                "include_preface",
                "include_acknowledgements",
                "include_appendix",
                "include_glossary",
                "include_bibliography",
                "include_about_the_author",
            ],
        },
        execute_fn=_set_publishing_plan,
        execution_mode="sequential",
    )

    return [structure_tool, pub_tool], state


# ---------------------------------------------------------------------------
# Phase 3C: Post-Generation Overall Reviewer Tools
# ---------------------------------------------------------------------------


def create_overall_reviewer_tools() -> tuple[list[AgentTool], dict[str, Any]]:
    """Creates ``submit_marketing_blurb`` for the post-generation reviewer."""
    state: dict[str, Any] = {"overall_review": "", "blurb": None}

    async def _submit_marketing_blurb(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        blurb = str(arguments.get("blurb") or "").strip()
        if not blurb:
            return _tool_error("submit_marketing_blurb requires non-empty 'blurb'.")
        review = str(arguments.get("overall_review") or "").strip()
        state["overall_review"] = review
        state["blurb"] = blurb
        return _tool_text("Marketing blurb recorded.")

    blurb_tool = AgentTool(
        name="submit_marketing_blurb",
        label="Submit Marketing Blurb",
        description=(
            "Submit the post-generation overall review notes and polished "
            "marketing blurb for the completed book."
        ),
        parameters={
            "type": "object",
            "properties": {
                "overall_review": {
                    "type": "string",
                    "description": (
                        "Concise editorial review of the completed book: "
                        "central hook, core arc or argument, standout "
                        "strengths, and target readership."
                    ),
                },
                "blurb": {
                    "type": "string",
                    "description": (
                        "Compelling, spoiler-free marketing blurb / jacket "
                        "copy ready for the marketing pack."
                    ),
                },
            },
            "required": ["blurb"],
        },
        execute_fn=_submit_marketing_blurb,
        execution_mode="sequential",
    )

    return [blurb_tool], state


# ---------------------------------------------------------------------------
# Phase 3A: Global Manuscript Reviewer Tools
# ---------------------------------------------------------------------------


def create_global_review_tools(
    *,
    chapter_nums: Sequence[int],
    max_chapters_to_edit: int = 5,
) -> tuple[list[AgentTool], dict[str, Any]]:
    """Creates ``submit_global_review`` for Phase 3A global manuscript review."""
    state: dict[str, Any] = {"report": None}
    valid_chapters = {int(num) for num in chapter_nums}
    cap = max(0, int(max_chapters_to_edit))

    async def _submit_global_review(
        _call_id: str,
        arguments: Mapping[str, JSONValue],
        _signal: Any = None,
        _on_update: Any = None,
    ) -> AgentToolResult:
        raw_verdict = str(arguments.get("verdict") or "").strip().lower()
        if raw_verdict not in ("approve", "revise"):
            return _tool_error("verdict must be 'approve' or 'revise'.")
        assessment = str(arguments.get("overall_assessment") or "").strip()
        if not assessment:
            return _tool_error(
                "submit_global_review requires non-empty 'overall_assessment'."
            )

        strengths = tuple(_as_str_list(arguments.get("strengths")))
        requests: list[GlobalReviewChangeRequest] = []
        raw_reqs = arguments.get("change_requests")
        if isinstance(raw_reqs, list):
            for entry in raw_reqs:
                if not isinstance(entry, Mapping):
                    continue
                try:
                    ch_num = int(entry.get("chapter_num") or 0)
                except (TypeError, ValueError):
                    return _tool_error(
                        "Each change_request requires an integer 'chapter_num'."
                    )
                if ch_num not in valid_chapters:
                    return _tool_error(
                        f"change_request references unknown chapter_num={ch_num}."
                    )
                desc = str(entry.get("description") or "").strip()
                if not desc:
                    continue
                requests.append(
                    GlobalReviewChangeRequest(
                        chapter_num=ch_num,
                        affected_sections=tuple(
                            _as_str_list(entry.get("affected_sections"))
                        ),
                        category=str(entry.get("category") or "coherence").strip(),
                        description=desc,
                        suggestion=str(entry.get("suggestion") or "").strip(),
                    )
                )

        if cap == 0:
            requests = []
        elif requests:
            kept_chapters: list[int] = []
            trimmed: list[GlobalReviewChangeRequest] = []
            for req in requests:
                if req.chapter_num not in kept_chapters:
                    if len(kept_chapters) >= cap:
                        continue
                    kept_chapters.append(req.chapter_num)
                trimmed.append(req)
            requests = trimmed

        verdict: CritiqueVerdict = cast(CritiqueVerdict, raw_verdict)
        if verdict == "revise" and not requests:
            verdict = "approve"
        elif verdict == "approve" and requests:
            requests = []

        status: GlobalReviewStatus = (
            "in_progress" if verdict == "revise" else "complete"
        )
        report = GlobalReviewReport(
            verdict=verdict,
            overall_assessment=assessment,
            strengths=strengths,
            change_requests=tuple(requests),
            applied_chapters=(),
            status=status,
        )
        state["report"] = report
        distinct_chs = sorted({r.chapter_num for r in requests})
        return _tool_text(
            f"Global review recorded: verdict={verdict}, "
            f"requests={len(requests)}, chapters={distinct_chs}."
        )

    review_tool = AgentTool(
        name="submit_global_review",
        label="Submit Global Review",
        description=(
            "Submit the post-generation global manuscript review, strengths, "
            "and optional targeted change requests."
        ),
        parameters={
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["approve", "revise"],
                },
                "overall_assessment": {
                    "type": "string",
                    "description": (
                        "Book-wide editorial assessment covering narrative or "
                        "technical coherence, opening-to-ending alignment, "
                        "pacing, and terminology consistency."
                    ),
                },
                "strengths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Notable strengths of the finished book.",
                },
                "change_requests": {
                    "type": "array",
                    "description": (
                        "Targeted harmonising edit requests (omit or leave "
                        "empty when verdict='approve')."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "chapter_num": {"type": "integer"},
                            "affected_sections": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "category": {"type": "string"},
                            "description": {"type": "string"},
                            "suggestion": {"type": "string"},
                        },
                        "required": ["chapter_num", "description"],
                    },
                },
            },
            "required": ["verdict", "overall_assessment"],
        },
        execute_fn=_submit_global_review,
        execution_mode="sequential",
    )

    return [review_tool], state
