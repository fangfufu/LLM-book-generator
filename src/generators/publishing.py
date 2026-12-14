"""Phase 3: Structuring, Publishing Planning, Front/Back Matter, and Blurb."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from src.generators.common import (
    check_stop_requested,
    get_language_directive,
    strip_leading_heading,
)
from src.llm.api import call_llm_api
from src.llm.book_tools import (
    create_overall_reviewer_tools,
    create_publishing_tools,
)
from src.llm.memory_tools import create_memory_read_tools
from src.memory.book_memory import BookMemoryStore
from src.models import (
    BookStructure,
    CompletedChapter,
    CopyrightMode,
    GlobalReviewReport,
    PublishingPlan,
    RunTelemetry,
)


def _apply_config_overrides_to_plan(
    plan: PublishingPlan,
    config: dict[str, Any],
) -> PublishingPlan:
    gen_params = config.get("generation_params", {})
    fm_ovr = gen_params.get("front_matter", {})
    bm_ovr = gen_params.get("back_matter", {})
    cfg_sub = str(gen_params.get("book_subtitle") or "").strip()

    def _pick(ovr: dict[str, Any], key: str, current: bool) -> bool:
        val = ovr.get(key, "auto")
        return val if isinstance(val, bool) else current

    return PublishingPlan(
        book_subtitle=cfg_sub or plan.book_subtitle,
        copyright_mode=plan.copyright_mode,
        include_table_of_contents=_pick(
            fm_ovr, "table_of_contents", plan.include_table_of_contents
        ),
        include_dedication=_pick(fm_ovr, "dedication", plan.include_dedication),
        include_foreword=_pick(fm_ovr, "foreword", plan.include_foreword),
        include_preface=_pick(fm_ovr, "preface", plan.include_preface),
        include_acknowledgements=_pick(
            fm_ovr, "acknowledgements", plan.include_acknowledgements
        ),
        include_appendix=_pick(bm_ovr, "appendix", plan.include_appendix),
        include_glossary=_pick(bm_ovr, "glossary", plan.include_glossary),
        include_bibliography=_pick(bm_ovr, "bibliography", plan.include_bibliography),
        include_about_the_author=_pick(
            bm_ovr, "about_the_author", plan.include_about_the_author
        ),
        appendix_subsections=plan.appendix_subsections,
        matter_notes=plan.matter_notes,
    )


def plan_structure_and_publishing(
    config: dict[str, Any],
    store: BookMemoryStore,
    completed_chapters: Sequence[CompletedChapter],
    *,
    telemetry: RunTelemetry | None = None,
) -> tuple[BookStructure, PublishingPlan]:
    """
    Runs Stage 3A Structuring & Publishing Planner to decide optional Parts/Acts
    regrouping, title harmonisation, subtitle, copyright mode, and matter.
    """
    existing_struct = store.load_book_structure()
    existing_pub = store.load_publishing_plan()
    if existing_struct is not None and existing_pub is not None:
        logging.info(
            "Reusing saved book structure and publishing plan from Basic Memory."
        )
        updated_pub = _apply_config_overrides_to_plan(existing_pub, config)
        if updated_pub != existing_pub:
            store.save_publishing_plan(updated_pub)
        return existing_struct, updated_pub

    logging.info("Phase 3A: Planning book structure and publishing layout...")
    blueprint = store.load_book_blueprint()
    book_form = blueprint.book_form if blueprint else "book"
    writing_tone = blueprint.writing_tone if blueprint else ""
    gen_params = config.get("generation_params", {})
    cfg_subtitle = str(gen_params.get("book_subtitle") or "").strip()
    matter_overrides = {
        "front_matter": gen_params.get("front_matter", {}),
        "back_matter": gen_params.get("back_matter", {}),
    }

    chapter_nums = [c.chapter_num for c in completed_chapters]
    chapter_digest = "\n".join(
        f"- Chapter {c.chapter_num}: '{c.title}' [{c.structure_mode}] — "
        f"{c.summary or c.objective}"
        for c in completed_chapters
    )
    taxonomy_text = store.format_taxonomy_for_prompt()
    vault_overview = store.build_vault_overview()

    read_tools = create_memory_read_tools(store)
    pub_tools, pub_state = create_publishing_tools(
        store,
        config,
        chapter_nums=chapter_nums,
        matter_overrides=matter_overrides,
    )
    if existing_struct is not None:
        pub_state["structure"] = existing_struct
    if existing_pub is not None:
        pub_state["publishing_plan"] = existing_pub

    def _completion_check() -> str | None:
        need_struct = pub_state["structure"] is None
        need_pub = pub_state["publishing_plan"] is None
        if need_struct and need_pub:
            return (
                "Call both `set_book_structure` and `set_publishing_plan` "
                "before finishing."
            )
        if need_struct:
            return "Call `set_book_structure` to commit chapter organisation."
        if need_pub:
            return "Call `set_publishing_plan` to commit publishing choices."
        return None

    prompt = (
        f"You are the **Book Structuring & Publishing Agent** preparing the "
        f"final edition of '{store.book_title}' ({book_form}).\n\n"
        f"--- Completed Chapters ({len(completed_chapters)}) ---\n"
        f"{chapter_digest}\n\n"
        f"--- Knowledge Graph Overview ---\n"
        f"{vault_overview or '(None)'}\n\n"
        f"--- Taxonomy ---\n{taxonomy_text}\n\n"
        f"--- User Configuration Constraints ---\n"
        f"- Writing Tone: {writing_tone}\n"
        f"- Subtitle Override: {cfg_subtitle or '(Choose a fitting subtitle)'}\n"
        f"- Front Matter Overrides: {matter_overrides['front_matter']}\n"
        f"- Back Matter Overrides: {matter_overrides['back_matter']}\n\n"
        "YOUR TASKS:\n"
        "1. Call `set_book_structure`:\n"
        "   - Decide whether grouping chapters into **Parts / Acts** "
        "(`use_parts=true` with contiguous `start_chapter..end_chapter` "
        "ranges covering all chapters, optional subtitles & epigraphs) "
        "improves pacing and clarity, or leave `use_parts=false`.\n"
        "   - Optionally provide `chapter_title_overrides` to harmonise or "
        "polish display titles while keeping chapter order identical.\n"
        "2. Call `set_publishing_plan`:\n"
        "   - Choose `copyright_mode`: `'fiction'`, `'non_fiction'`, or "
        "`'hybrid'` (e.g. fictional-universe textbook).\n"
        "   - Select appropriate front/back matter (`auto` items are yours to "
        "enable or omit; explicit `true`/`false` overrides in config will be "
        "respected automatically). For `bibliography`, decide whether "
        "real-world further reading or in-universe archival/scholarly "
        "citations enhance the book.\n"
        "   - If enabling `appendix`, suggest 2-5 `appendix_subsections`.\n\n"
        f"{get_language_directive(config)}"
    )

    call_llm_api(
        prompt,
        config,
        system_prompt=(
            "You are a publishing architect designing cohesive Part/Act "
            "groupings, harmonised chapter titles, and tasteful front/back "
            "matter. Always call both `set_book_structure` and "
            "`set_publishing_plan`."
        ),
        tools=read_tools + pub_tools,
        use_cache=False,
        completion_check=_completion_check,
        max_nudges=2,
        telemetry=telemetry,
        stage="publishing",
    )

    structure = pub_state.get("structure") or store.load_book_structure()
    pub_plan = pub_state.get("publishing_plan") or store.load_publishing_plan()
    if structure is None:
        structure = BookStructure(use_parts=False)
        store.save_book_structure(structure)
    if pub_plan is None:
        pub_plan = _apply_config_overrides_to_plan(PublishingPlan(), config)
        store.save_publishing_plan(pub_plan)
    return structure, pub_plan


def generate_overall_summary(
    config: dict[str, Any],
    store: BookMemoryStore,
    book_title: str,
    completed_chapters: Sequence[CompletedChapter],
    *,
    telemetry: RunTelemetry | None = None,
) -> str:
    """Generates or loads the overall book abstract from chapter summaries."""
    cached = store.load_overall_summary_note()
    if cached:
        return cached

    summary_context = "\n\n".join(
        f"Chapter {c.chapter_num} ('{c.title}'): {c.summary or c.objective}"
        for c in completed_chapters
    )
    if not summary_context:
        return f"Summary for '{book_title}'."

    prompt = (
        f"Based *only* on the following chapter summaries for the book "
        f"titled '{book_title}', write an overall summary or abstract of the "
        "entire book.\n\n"
        f"Chapter Summaries:\n{summary_context}\n\n"
        "Output *only* the overall summary text with no introductory text.\n"
        f"{get_language_directive(config)}"
    )
    res = call_llm_api(
        prompt,
        config,
        use_cache=False,
        telemetry=telemetry,
        stage="publishing",
    )
    summary_text = (
        res.strip() if res and res.strip() else f"Summary for '{book_title}'."
    )
    store.save_overall_summary_note(summary_text)
    return summary_text


def _build_copyright_page(author_name: str, mode: CopyrightMode) -> str:
    year = time.strftime("%Y")
    base = (
        f"Copyright © {year} by {author_name}\n\n"
        "All rights reserved.\n\n"
        "No part of this publication may be reproduced, distributed, or "
        "transmitted in any form or by any means, including photocopying, "
        "recording, or other electronic or mechanical methods, without the "
        "prior written permission of the publisher, except in the case of "
        "brief quotations embodied in critical reviews and certain other "
        "non-commercial uses permitted by copyright law. For permission "
        f"requests, contact {author_name}."
    )
    fiction_clause = (
        "This is a work of fiction. Names, characters, organisations, "
        "places, events, and incidents are either the product of the "
        "author's imagination or are used fictitiously."
    )
    non_fiction_clause = (
        "This publication is designed to provide accurate and authoritative "
        "information regarding the subject matter covered. Neither the "
        "author nor the publisher is engaged in rendering professional legal, "
        "medical, financial, or other regulated advice, and both disclaim "
        "liability for any loss or damages arising from its use."
    )
    if mode == "fiction":
        return f"{base}\n\n{fiction_clause}"
    if mode == "hybrid":
        return (
            f"{base}\n\n{fiction_clause}\n\n"
            "Any technical, historical, or scholarly expositions presented "
            "within this fictional setting are intended for creative and "
            "educational exploration only."
        )
    return f"{base}\n\n{non_fiction_clause}"


def generate_front_matter(
    config: dict[str, Any],
    store: BookMemoryStore,
    pub_plan: PublishingPlan,
    book_title: str,
    author_name: str,
    writing_tone: str,
    summary_context: str,
    *,
    telemetry: RunTelemetry | None = None,
    stop_event: Any = None,
) -> dict[str, Any]:
    """Generates or loads checkpointed front matter items."""
    logging.info("Phase 3B: Generating Front Matter...")
    gen_params = config.get("generation_params", {})
    main_topic = str(gen_params.get("main_topic") or "")
    setting = str(gen_params.get("setting") or "")
    lang_dir = get_language_directive(config)

    front_matter: dict[str, Any] = {
        "title_page": {
            "title": book_title,
            "subtitle": pub_plan.book_subtitle,
            "author": author_name,
        },
        "copyright_page": _build_copyright_page(author_name, pub_plan.copyright_mode),
        "table_of_contents": pub_plan.include_table_of_contents,
    }

    prompts = {
        "dedication": (
            f"Write a concise, evocative dedication for '{book_title}' "
            f"(about {main_topic}; setting: {setting}; tone: {writing_tone}). "
            f"Author: {author_name}. Output *only* the dedication text. "
            f"{lang_dir}"
        ),
        "foreword": (
            f"Write a Foreword for '{book_title}' by a plausible expert or "
            f"commentator suited to its setting ({setting}) and topic "
            f"({main_topic}). Summary context:\n{summary_context}\n\n"
            f"Tone: {writing_tone}. Include the foreword author's name and "
            "credentials at the end. Output *only* the Foreword text without "
            f"a leading heading. {lang_dir}"
        ),
        "preface": (
            f"Write a Preface by {author_name} for '{book_title}' explaining "
            f"the motivation, scope, and approach ({main_topic}; {setting}). "
            f"Summary context:\n{summary_context}\n\nTone: {writing_tone}. "
            "Output *only* the Preface text without a leading heading. "
            f"{lang_dir}"
        ),
        "acknowledgements": (
            f"Write Acknowledgements by {author_name} for '{book_title}' "
            f"({main_topic}; {setting}). Tone: {writing_tone}. Output *only* "
            f"the Acknowledgements text without a leading heading. {lang_dir}"
        ),
    }

    for key, prompt in prompts.items():
        if not pub_plan.is_enabled(key):
            front_matter[key] = None
            continue
        check_stop_requested(stop_event)
        cached = store.load_matter_item("front_matter", key)
        if cached:
            front_matter[key] = cached
            continue
        logging.info("Generating Front Matter: %s...", key.title())
        res = call_llm_api(
            prompt,
            config,
            use_cache=False,
            telemetry=telemetry,
            stage="publishing",
        )
        if res and res.strip():
            cleaned = strip_leading_heading(res, key.replace("_", " "))
            store.save_matter_item("front_matter", key, cleaned)
            front_matter[key] = cleaned
        else:
            front_matter[key] = f"[{key.title()} content generation failed.]"

    return front_matter


def generate_back_matter(
    config: dict[str, Any],
    store: BookMemoryStore,
    pub_plan: PublishingPlan,
    book_title: str,
    author_name: str,
    author_gender: str,
    writing_tone: str,
    summary_context: str,
    *,
    telemetry: RunTelemetry | None = None,
    stop_event: Any = None,
) -> dict[str, Any]:
    """
    Generates or loads checkpointed back matter items. ``appendix``,
    ``glossary``, and ``bibliography`` run with read-only ``bm_*`` tools so
    they draw accurately from the Basic Memory knowledge graph.
    """
    logging.info("Phase 3B: Generating Back Matter...")
    gen_params = config.get("generation_params", {})
    main_topic = str(gen_params.get("main_topic") or "")
    setting = str(gen_params.get("setting") or "")
    blueprint = store.load_book_blueprint()
    book_form = blueprint.book_form if blueprint else "book"
    lang_dir = get_language_directive(config)

    read_tools = create_memory_read_tools(store)
    vault_overview = store.build_vault_overview()
    back_matter: dict[str, Any] = {}

    # 1. Appendix (with subsections)
    if pub_plan.include_appendix:
        check_stop_requested(stop_event)
        cached_app = store.load_matter_item("back_matter", "appendix")
        if cached_app is not None:
            back_matter["appendix"] = cached_app
        else:
            subsections = list(pub_plan.appendix_subsections)
            if not subsections:
                titles_prompt = (
                    f"List 2-4 useful Appendix subsection titles for "
                    f"'{book_title}' ({book_form}, topic: {main_topic}).\n"
                    f"Summary:\n{summary_context}\n\n"
                    "Output *only* a numbered list (`1. Title`). "
                    f"{lang_dir}"
                )
                raw_titles = call_llm_api(
                    titles_prompt,
                    config,
                    use_cache=False,
                    telemetry=telemetry,
                    stage="publishing",
                )
                for line in (raw_titles or "").splitlines():
                    m = re.match(r"^\d+\.\s*(.+)$", line.strip())
                    if m and m.group(1).strip():
                        subsections.append(m.group(1).strip())
            items: list[dict[str, str]] = []
            for sub_title in subsections:
                check_stop_requested(stop_event)
                sub_prompt = (
                    f"Write the Appendix subsection '{sub_title}' for "
                    f"'{book_title}' ({book_form}).\n"
                    f"All planned subsections: {', '.join(subsections)}\n"
                    f"Summary context:\n{summary_context}\n"
                    f"Knowledge graph:\n{vault_overview or '(None)'}\n\n"
                    "Use `bm_*` read tools to inspect exact facts, names, "
                    "equations, or records. Do NOT include the subsection "
                    "heading itself at the top. Separate paragraphs and "
                    f"precede lists with blank lines. {lang_dir}"
                )
                sub_res = call_llm_api(
                    sub_prompt,
                    config,
                    tools=read_tools,
                    use_cache=False,
                    telemetry=telemetry,
                    stage="publishing",
                )
                cleaned_sub = (
                    strip_leading_heading(sub_res, sub_title)
                    if sub_res and sub_res.strip()
                    else "[Content generation failed for this subsection.]"
                )
                items.append({"title": sub_title, "content": cleaned_sub})
            if items:
                store.save_matter_item("back_matter", "appendix", items)
                back_matter["appendix"] = items
            else:
                back_matter["appendix"] = None
    else:
        back_matter["appendix"] = None

    # 2. Glossary
    if pub_plan.include_glossary:
        check_stop_requested(stop_event)
        cached_gloss = store.load_matter_item("back_matter", "glossary")
        if cached_gloss is not None:
            back_matter["glossary"] = cached_gloss
        else:
            gloss_prompt = (
                f"Compile an alphabetically sorted **Glossary** for "
                f"'{book_title}' ({book_form}; tone: {writing_tone}).\n\n"
                f"--- Knowledge Graph Overview ---\n"
                f"{vault_overview or '(None)'}\n\n"
                f"--- Book Summary ---\n{summary_context}\n\n"
                "Use `bm_*` read tools to verify definitions, terms, people, "
                "or concepts from the vault. Format each entry cleanly in "
                "Markdown (e.g. `**Term**: Definition.`). Do NOT include a "
                f"leading `# Glossary` heading. {lang_dir}"
            )
            gloss_res = call_llm_api(
                gloss_prompt,
                config,
                tools=read_tools,
                use_cache=False,
                telemetry=telemetry,
                stage="publishing",
            )
            if gloss_res and gloss_res.strip():
                cleaned_g = strip_leading_heading(gloss_res, "Glossary")
                store.save_matter_item("back_matter", "glossary", cleaned_g)
                back_matter["glossary"] = cleaned_g
            else:
                back_matter["glossary"] = "[Glossary content generation failed.]"
    else:
        back_matter["glossary"] = None

    # 3. Bibliography
    if pub_plan.include_bibliography:
        check_stop_requested(stop_event)
        cached_bib = store.load_matter_item("back_matter", "bibliography")
        if cached_bib is not None:
            back_matter["bibliography"] = cached_bib
        else:
            bib_prompt = (
                f"Compile a curated **Bibliography / Further Reading** for "
                f"'{book_title}' ({book_form}; setting: {setting}).\n\n"
                f"--- Knowledge Graph Overview ---\n"
                f"{vault_overview or '(None)'}\n\n"
                f"--- Book Summary ---\n{summary_context}\n\n"
                "Use `bm_*` read tools to inspect cited sources, treatises, "
                "or key references in the vault:\n"
                "- For real-world subjects, cite established foundational "
                "works and scholarly literature accurately.\n"
                "- For fictional-universe treatises or world-building books, "
                "compile canon-consistent in-universe archival dossiers, "
                "monographs, and fictional scholars drawn from the universe.\n"
                "Do NOT include a leading `# Bibliography` heading. Precede "
                f"lists with a blank line. {lang_dir}"
            )
            bib_res = call_llm_api(
                bib_prompt,
                config,
                tools=read_tools,
                use_cache=False,
                telemetry=telemetry,
                stage="publishing",
            )
            if bib_res and bib_res.strip():
                cleaned_b = strip_leading_heading(bib_res, "Bibliography")
                store.save_matter_item("back_matter", "bibliography", cleaned_b)
                back_matter["bibliography"] = cleaned_b
            else:
                back_matter["bibliography"] = (
                    "[Bibliography content generation failed.]"
                )
    else:
        back_matter["bibliography"] = None

    # 4. About the Author
    check_stop_requested(stop_event)
    cached_about = store.load_matter_item("back_matter", "about_the_author")
    if cached_about is not None:
        back_matter["about_the_author"] = cached_about
    else:
        about_prompt = (
            f"Write an 'About the Author' biography for {author_gender} author "
            f"{author_name} of '{book_title}' ({book_form}; topic: "
            f"{main_topic}; setting: {setting}; tone: {writing_tone}).\n"
            f"Summary:\n{summary_context}\n\n"
            "Output *only* the biography without a leading heading. "
            f"{lang_dir}"
        )
        about_res = call_llm_api(
            about_prompt,
            config,
            use_cache=False,
            telemetry=telemetry,
            stage="publishing",
        )
        if about_res and about_res.strip():
            cleaned_a = strip_leading_heading(about_res, "About the Author")
            store.save_matter_item("back_matter", "about_the_author", cleaned_a)
            back_matter["about_the_author"] = cleaned_a
        else:
            back_matter["about_the_author"] = (
                "[About The Author content generation failed.]"
            )

    if not pub_plan.include_about_the_author:
        # Keep in marketing copy; mark excluded for main DOCX if disabled.
        back_matter["about_the_author_marketing"] = back_matter.get("about_the_author")
        back_matter["about_the_author"] = None

    return back_matter


def generate_book_blurb(
    config: dict[str, Any],
    store: BookMemoryStore,
    book_title: str,
    summary_context: str,
    writing_tone: str,
    *,
    overall_summary: str | None = None,
    pub_plan: PublishingPlan | None = None,
    structure: BookStructure | None = None,
    global_review: GlobalReviewReport | None = None,
    telemetry: RunTelemetry | None = None,
) -> str:
    """
    Runs the post-generation Overall Reviewer to inspect the completed book
    and write a checkpointed marketing blurb.
    """
    cached = store.load_matter_item("blurb", "blurb")
    if cached:
        return str(cached)

    logging.info(
        "Phase 3C: Running Overall Reviewer post-generation for marketing blurb..."
    )
    gen_params = config.get("generation_params", {})
    main_topic = str(gen_params.get("main_topic") or "")
    setting = str(gen_params.get("setting") or "")
    blueprint = store.load_book_blueprint()
    book_form = blueprint.book_form if blueprint else "book"
    effective_pub_plan = pub_plan or store.load_publishing_plan()
    subtitle = (effective_pub_plan.book_subtitle if effective_pub_plan else "") or str(
        gen_params.get("book_subtitle") or ""
    )
    effective_summary = (
        overall_summary or store.load_overall_summary_note() or ""
    ).strip()
    vault_overview = store.build_vault_overview()
    effective_structure = structure or store.load_book_structure()
    effective_review = global_review or store.load_global_review()

    read_tools = create_memory_read_tools(store)
    reviewer_tools, reviewer_state = create_overall_reviewer_tools()

    def _completion_check() -> str | None:
        if not reviewer_state.get("blurb"):
            return (
                "You have not called `submit_marketing_blurb` yet. Call "
                "`submit_marketing_blurb` with your overall review notes and "
                "final marketing blurb."
            )
        return None

    parts_info = ""
    if (
        effective_structure
        and effective_structure.use_parts
        and effective_structure.parts
    ):
        parts_info = "\nParts:\n" + "\n".join(
            f"- {p.title} (Chapters {p.start_chapter}-{p.end_chapter})"
            for p in effective_structure.parts
        )

    review_block = ""
    if effective_review is not None:
        strengths_lines = (
            "\n".join(f"- {s}" for s in effective_review.strengths)
            if effective_review.strengths
            else "(None listed)"
        )
        review_block = (
            f"\n--- Post-Edit Global Editorial Review ---\n"
            f"Assessment: {effective_review.overall_assessment}\n"
            f"Key Strengths:\n{strengths_lines}\n"
        )

    prompt = (
        f"You are the post-generation **Overall Reviewer** for the completed "
        f"{book_form} '{book_title}'"
        f"{f' ({subtitle})' if subtitle else ''}.\n"
        f"- Main Topic: {main_topic}\n"
        f"- Setting: {setting}\n"
        f"- Writing Tone: {writing_tone}\n"
        f"{parts_info}\n\n"
        f"--- Overall Summary ---\n"
        f"{effective_summary or '(Not provided)'}\n\n"
        f"{review_block}\n"
        f"--- Chapter Summaries ---\n"
        f"{summary_context or '(None)'}\n\n"
        f"--- Knowledge Graph Overview ---\n"
        f"{vault_overview or '(None)'}\n\n"
        "YOUR TASKS:\n"
        "1. Review the completed book as a whole. You may inspect chapters, "
        "characters, concepts, or the blueprint via `bm_list`, `bm_search`, "
        "`bm_read`, and `bm_context` to ground your review in accurate, "
        "concrete details.\n"
        "2. Synthesise a concise `overall_review` covering the central hook, "
        "thematic or technical arc, standout strengths, and target readership.\n"
        "3. Write a compelling, spoiler-free marketing `blurb` adapted for "
        f"engaging jacket copy in a {writing_tone} tone.\n"
        "4. Submit your work by calling `submit_marketing_blurb`.\n"
        f"{get_language_directive(config)}"
    )
    system_prompt = (
        "You are a discerning post-generation Overall Reviewer who reads the "
        "completed book via Basic Memory tools and crafts compelling, "
        "spoiler-free marketing blurbs. Always submit via "
        "`submit_marketing_blurb`."
    )

    res = call_llm_api(
        prompt,
        config,
        system_prompt=system_prompt,
        tools=read_tools + reviewer_tools,
        use_cache=False,
        completion_check=_completion_check,
        max_nudges=2,
        telemetry=telemetry,
        stage="overall_reviewer",
    )

    if reviewer_state.get("overall_review"):
        logging.info(
            "Overall Reviewer assessment: %s",
            reviewer_state["overall_review"],
        )

    blurb = (
        str(reviewer_state["blurb"]).strip()
        if reviewer_state.get("blurb")
        else (
            res.strip()
            if res and res.strip()
            else f"Placeholder blurb for book '{book_title}'."
        )
    )
    store.save_matter_item("blurb", "blurb", blurb)
    return blurb
