"""Unified agentic book generation orchestrator and zero-LLM vault assembler."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import pathlib
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from src.config import load_config, normalise_and_validate_config
from src.constants import DEFAULT_WRITING_TONE
from src.emitter import (
    assemble_docx,
    assemble_markdown,
    assemble_marketing_docx,
)
from src.generators import (
    GenerationPausedError,
    check_stop_requested,
    critique_chapter,
    decide_next_step,
    determine_gender_from_name,
    generate_back_matter,
    generate_book_blurb,
    generate_front_matter,
    generate_overall_summary,
    generate_random_gender,
    generate_random_name,
    generate_random_topic,
    plan_structure_and_publishing,
    revise_chapter,
    run_book_architect,
    run_global_review_and_edits,
    save_summary_to_markdown,
    summarise_chapter,
    write_chapter,
)
from src.generators.publishing import _build_copyright_page
from src.llm import (
    RunTelemetry,
    format_telemetry_summary,
    get_configured_model_name,
    verify_provider_connection,
)
from src.memory import (
    BookMemoryStore,
    compute_book_slug,
    find_single_in_progress_book_topic,
    get_consolidation_interval,
    resolve_memory_dir,
    split_frontmatter,
    verify_basic_memory,
)
from src.models import (
    BookStructure,
    ChapterPlan,
    GlobalReviewReport,
    CompletedChapter,
    PublishingPlan,
)
from src.utils import sanitize_filename


def _build_summary_context(
    completed_chapters: Sequence[CompletedChapter],
) -> str:
    parts = [
        f"Chapter {ch.chapter_num} ('{ch.title}'): "
        f"{(ch.summary or ch.objective).strip()}"
        for ch in completed_chapters
        if (ch.summary or ch.objective).strip()
    ]
    if parts:
        return "Chapter summaries:\n" + "\n\n".join(parts)
    return "[No chapter summaries available]"


def _build_body_matter_dict(
    completed_chapters: Sequence[CompletedChapter],
) -> dict[str, list[dict[str, str]]]:
    body: dict[str, list[dict[str, str]]] = {}
    for ch in completed_chapters:
        body[ch.title] = [
            {"title": sec.title, "content": sec.content} for sec in ch.sections
        ]
    return body


def _build_chapter_breakdown(
    completed_chapters: Sequence[CompletedChapter],
) -> list[dict[str, Any]]:
    return [
        {
            "chapter_num": ch.chapter_num,
            "title": ch.title,
            "sections": [s.title for s in ch.sections if s.title],
            "summary": ch.summary or ch.objective,
        }
        for ch in completed_chapters
    ]


def _find_any_single_book_topic(vault_dir: pathlib.Path) -> str | None:
    books_dir = vault_dir / "books"
    if not books_dir.is_dir():
        return None
    topics: list[str] = []
    for book_md in sorted(books_dir.glob("*/book.md")):
        try:
            fm, _ = split_frontmatter(book_md.read_text(encoding="utf-8"))
        except Exception:
            continue
        topic = str(fm.get("main_topic") or "").strip()
        if topic:
            topics.append(topic)
    return topics[0] if len(topics) == 1 else None


def _emit_outputs(
    config: dict[str, Any],
    store: BookMemoryStore,
    front_matter: dict[str, Any],
    completed_chapters: Sequence[CompletedChapter],
    back_matter: dict[str, Any],
    blurb_text: str,
    summary_context: str,
    book_title: str,
    equation_image_dir: pathlib.Path,
    output_base_dir: pathlib.Path,
    *,
    structure: BookStructure | None = None,
    global_review: GlobalReviewReport | None = None,
    telemetry: RunTelemetry | None = None,
) -> dict[str, pathlib.Path | None]:
    body_matter = _build_body_matter_dict(completed_chapters)
    blueprint = store.load_book_blueprint()
    blueprint_text = blueprint.blueprint if blueprint else None
    book_form = blueprint.book_form if blueprint else None
    vault_overview = store.build_vault_overview()
    breakdown = _build_chapter_breakdown(completed_chapters)

    stem = sanitize_filename(book_title)
    marketing_path: pathlib.Path | None = None
    if stem and not stem.startswith("sanitized_empty"):
        marketing_path = assemble_marketing_docx(
            config,
            back_matter,
            blurb_text,
            summary_context,
            stem,
            equation_image_dir,
            output_base_dir,
            blueprint_text=blueprint_text,
            book_form=book_form,
            vault_overview=vault_overview,
            chapter_breakdown=breakdown,
            book_structure=structure,
            global_review=global_review,
            telemetry=telemetry,
        )
    else:
        logging.error(
            "Could not derive valid filename stem from '%s'; skipping marketing DOCX.",
            book_title,
        )

    markdown_path = assemble_markdown(
        config,
        front_matter,
        body_matter,
        back_matter,
        book_title,
        output_base_dir,
        book_structure=structure,
    )
    docx_path = assemble_docx(
        config,
        front_matter,
        body_matter,
        back_matter,
        book_title,
        equation_image_dir,
        output_base_dir,
        book_structure=structure,
    )
    return {
        "docx_path": docx_path,
        "marketing_docx_path": marketing_path,
        "markdown_path": markdown_path,
    }


def assemble_from_vault(
    config: dict[str, Any],
    store: BookMemoryStore,
    output_base_dir: pathlib.Path,
    equation_image_dir: pathlib.Path,
    *,
    telemetry: RunTelemetry | None = None,
) -> dict[str, pathlib.Path | None]:
    """
    Zero-LLM re-assembly of ``.docx``, ``_Marketing.docx``, ``.md``, and
    ``_Summary.md`` directly from persisted Basic Memory checkpoints.
    """
    logging.info("Assembling outputs from Basic Memory vault (zero-LLM)...")
    meta = store.load_book_metadata()
    gen_params = config.setdefault("generation_params", {})
    book_title = str(
        meta.get("book_title") or gen_params.get("book_title") or store.book_title
    )
    gen_params["book_title"] = book_title
    if meta.get("writing_tone"):
        gen_params["writing_tone"] = str(meta["writing_tone"])
    if meta.get("setting"):
        gen_params["setting"] = str(meta["setting"])
    author_name = str(meta.get("author") or gen_params.get("author_name") or "Author")
    gen_params["author_name"] = author_name

    completed_chapters, _ = store.reconstruct_book_progress()
    structure = store.load_book_structure() or BookStructure(use_parts=False)
    pub_plan = store.load_publishing_plan() or PublishingPlan()

    cfg_subtitle = str(gen_params.get("book_subtitle") or "").strip()
    effective_subtitle = cfg_subtitle or pub_plan.book_subtitle
    gen_params["book_subtitle"] = effective_subtitle

    front_matter: dict[str, Any] = {
        "title_page": {
            "title": book_title,
            "subtitle": effective_subtitle,
            "author": author_name,
        },
        "copyright_page": _build_copyright_page(author_name, pub_plan.copyright_mode),
        "table_of_contents": pub_plan.include_table_of_contents,
    }
    for key in ("dedication", "foreword", "preface", "acknowledgements"):
        if pub_plan.is_enabled(key):
            front_matter[key] = store.load_matter_item("front_matter", key)
        else:
            front_matter[key] = None

    back_matter: dict[str, Any] = {}
    for key in ("appendix", "glossary", "bibliography"):
        if pub_plan.is_enabled(key):
            back_matter[key] = store.load_matter_item("back_matter", key)
        else:
            back_matter[key] = None

    saved_about = store.load_matter_item("back_matter", "about_the_author")
    if pub_plan.include_about_the_author:
        back_matter["about_the_author"] = saved_about
    else:
        back_matter["about_the_author_marketing"] = saved_about
        back_matter["about_the_author"] = None

    blurb = str(store.load_matter_item("blurb", "blurb") or "")
    global_review = store.load_global_review()
    overall_summary = store.load_overall_summary_note()
    summary_path: pathlib.Path | None = None
    if overall_summary:
        summary_path = save_summary_to_markdown(
            book_title, overall_summary, output_base_dir
        )

    summary_context = _build_summary_context(completed_chapters)
    emitted = _emit_outputs(
        config,
        store,
        front_matter,
        completed_chapters,
        back_matter,
        blurb,
        summary_context,
        book_title,
        equation_image_dir,
        output_base_dir,
        structure=structure,
        global_review=global_review,
        telemetry=telemetry,
    )
    emitted["summary_path"] = summary_path
    return emitted


def _bootstrap_author(config: dict[str, Any]) -> tuple[str, str]:
    gen_params = config.setdefault("generation_params", {})
    author_name = str(gen_params.get("author_name") or "").strip()
    author_gender = str(gen_params.get("author_gender") or "").strip().lower()
    valid_genders = ("male", "female", "other")

    if not author_name and not author_gender:
        author_gender = generate_random_gender(config)
        generated_name = generate_random_name(config, author_gender)
        if not generated_name:
            logging.critical("Fatal: Failed to generate author name.")
            sys.exit(1)
        author_name = generated_name
    elif not author_name:
        generated_name = generate_random_name(config, author_gender)
        if not generated_name:
            logging.critical(
                "Fatal: Failed to generate author name for gender '%s'.",
                author_gender,
            )
            sys.exit(1)
        author_name = generated_name
    elif not author_gender:
        determined = determine_gender_from_name(config, author_name)
        author_gender = determined if determined else "other"

    if author_gender not in valid_genders:
        logging.warning(
            "Author gender '%s' is non-standard (%s); using it anyway.",
            author_gender,
            valid_genders,
        )

    gen_params["author_name"] = author_name
    gen_params["author_gender"] = author_gender
    logging.info("Author resolved: Name='%s', Gender='%s'.", author_name, author_gender)
    return author_name, author_gender


def _build_prior_books_brief(vault_dir: pathlib.Path) -> str:
    books_dir = vault_dir / "books"
    if not books_dir.is_dir():
        return ""
    lines: list[str] = []
    for book_md in sorted(books_dir.glob("*/book.md")):
        try:
            fm, body = split_frontmatter(book_md.read_text(encoding="utf-8"))
        except Exception:
            continue
        title = str(fm.get("book_title") or fm.get("title") or book_md.parent.name)
        form = str(fm.get("book_form") or "book")
        summary = str(fm.get("summary") or "").strip()
        if not summary:
            summary = body.strip()[:240]
        lines.append(f"- {title} ({form}): {summary}")
    return "\n".join(lines)


def run_generation_process(
    config_path: str | None = None,
    *,
    config_override: dict[str, Any] | None = None,
    memory_dir_override: str | pathlib.Path | None = None,
    memory_store: BookMemoryStore | None = None,
    assemble_only: bool = False,
    stop_event: threading.Event | None = None,
    topic_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Runs the unified domain-agnostic agentic book generation pipeline (or
    zero-LLM vault re-assembly when ``assemble_only=True``).
    """
    start_time = time.time()
    if config_override is not None:
        config = normalise_and_validate_config(config_override)
    elif config_path:
        config = load_config(config_path)
    else:
        config = load_config()

    api_settings = config.get("api_settings", {})
    gen_params = config.setdefault("generation_params", {})
    telemetry = RunTelemetry()
    config["_telemetry"] = telemetry

    if not assemble_only:
        try:
            verify_provider_connection(config)
        except (ValueError, RuntimeError) as exc:
            logging.error("Provider verification failed: %s", exc)
            sys.exit(1)

    if memory_store is None:
        try:
            verify_basic_memory(config)
        except RuntimeError as exc:
            logging.error("Basic Memory verification failed: %s", exc)
            sys.exit(1)

    output_base_dir = pathlib.Path(
        str(config.get("output_dir") or "output/generated_books")
    )
    output_base_dir.mkdir(parents=True, exist_ok=True)
    config["output_dir_resolved"] = output_base_dir

    base_cache_dir = str(api_settings.get("base_cache_dir") or "output/api_cache")
    pathlib.Path(base_cache_dir).mkdir(parents=True, exist_ok=True)

    explicit_vault_str = str(
        memory_dir_override or api_settings.get("memory_dir") or ""
    ).strip()
    explicit_vault_dir = (
        pathlib.Path(explicit_vault_str).expanduser().resolve()
        if explicit_vault_str
        else None
    )

    main_topic = str(gen_params.get("main_topic") or "").strip()
    if not main_topic and memory_store is not None:
        main_topic = memory_store.book_title
    if not main_topic and explicit_vault_dir is not None:
        resumed_topic = (
            _find_any_single_book_topic(explicit_vault_dir)
            if assemble_only
            else find_single_in_progress_book_topic(explicit_vault_dir)
        )
        if resumed_topic:
            main_topic = resumed_topic
            gen_params["main_topic"] = main_topic
            logging.info(
                "Resuming existing book from vault '%s': main_topic='%s'.",
                explicit_vault_dir,
                main_topic,
            )

    model_name = get_configured_model_name(config)
    sanitised_model = sanitize_filename(model_name, 30)

    if not main_topic:
        if assemble_only:
            logging.error(
                "Cannot run --assemble-only without main_topic or an "
                "identifiable book in the vault."
            )
            sys.exit(1)
        temp_cache = pathlib.Path(base_cache_dir) / sanitised_model / "bootstrap"
        temp_cache.mkdir(parents=True, exist_ok=True)
        config["cache_dir"] = str(temp_cache)
        universe_brief = (
            _build_prior_books_brief(explicit_vault_dir)
            if explicit_vault_dir is not None
            else ""
        )
        generated_topic = generate_random_topic(config, universe_context=universe_brief)
        if not generated_topic:
            logging.critical("Fatal: Failed to auto-generate main_topic.")
            sys.exit(1)
        main_topic = generated_topic
        gen_params["main_topic"] = main_topic
        logging.info("Auto-generated main_topic: '%s'", main_topic)

    if topic_callback is not None:
        try:
            topic_callback(main_topic)
        except Exception as exc:
            logging.debug("topic_callback raised: %s", exc)

    sanitised_topic = sanitize_filename(main_topic, 64)
    topic_hash = hashlib.sha1(main_topic.encode("utf-8")).hexdigest()[:8]
    topic_dir_name = f"{sanitised_topic}_{topic_hash}"
    topic_cache_dir = pathlib.Path(base_cache_dir) / sanitised_model / topic_dir_name
    topic_cache_dir.mkdir(parents=True, exist_ok=True)
    config["cache_dir"] = str(topic_cache_dir)

    equation_image_dir = topic_cache_dir / "equation_images"
    equation_image_dir.mkdir(parents=True, exist_ok=True)

    resolved_memory_dir = resolve_memory_dir(
        config, memory_dir_override=memory_dir_override
    )
    logging.info("Basic Memory vault directory: %s", resolved_memory_dir)

    book_slug = (
        memory_store.book_slug
        if memory_store is not None
        else compute_book_slug(main_topic)
    )
    initial_title = str(gen_params.get("book_title") or main_topic).strip()

    if memory_store is not None:
        store_ctx: Any = contextlib.nullcontext(memory_store)
    else:
        store_ctx = BookMemoryStore.open_mcp(
            config,
            book_slug=book_slug,
            book_title=initial_title,
            memory_dir_override=memory_dir_override,
        )

    if not assemble_only:
        author_name, author_gender = _bootstrap_author(config)
    else:
        author_name = str(gen_params.get("author_name") or "Author").strip()
        author_gender = str(gen_params.get("author_gender") or "other").strip().lower()

    with store_ctx as store:
        try:
            if assemble_only:
                if not store.has_initialised_book():
                    logging.error(
                        "No initialised book found for '%s' in '%s'.",
                        book_slug,
                        resolved_memory_dir,
                    )
                    sys.exit(1)
                emitted = assemble_from_vault(
                    config,
                    store,
                    output_base_dir,
                    equation_image_dir,
                    telemetry=telemetry,
                )
                return {
                    "status": "assembled",
                    "main_topic": main_topic,
                    "book_title": store.book_title,
                    "memory_dir": resolved_memory_dir,
                    **emitted,
                }

            # --- Phase 1: Book Architect ---
            check_stop_requested(stop_event)
            if not store.has_initialised_book():
                run_book_architect(config, store, telemetry=telemetry)

            meta = store.load_book_metadata()
            book_title = str(
                meta.get("book_title")
                or gen_params.get("book_title")
                or store.book_title
            )
            store.book_title = book_title
            gen_params["book_title"] = book_title
            writing_tone = str(
                meta.get("writing_tone")
                or gen_params.get("writing_tone")
                or DEFAULT_WRITING_TONE
            )
            gen_params["writing_tone"] = writing_tone
            if meta.get("setting"):
                gen_params["setting"] = str(meta["setting"])

            # Completed-book re-run guard
            if store.is_book_complete():
                logging.info(
                    "Book '%s' is already marked complete in Basic Memory; "
                    "skipping Phases 1-2 and refreshing Phase 3 assembly.",
                    book_title,
                )
                emitted = assemble_from_vault(
                    config,
                    store,
                    output_base_dir,
                    equation_image_dir,
                    telemetry=telemetry,
                )
                return {
                    "status": "complete",
                    "main_topic": main_topic,
                    "book_title": book_title,
                    "memory_dir": resolved_memory_dir,
                    "telemetry": telemetry,
                    **emitted,
                }

            # --- Phase 2: Editorial, Writing, Critique & Memory Loop ---
            if not store.is_manuscript_complete():
                completed_chapters, active_plan = store.reconstruct_book_progress()
                effective_max = int(gen_params.get("effective_max_chapters") or 60)
                max_rev = int(gen_params.get("max_revision_rounds") or 0)
                consolidation_interval = get_consolidation_interval(config)
                recently_touched: list[str] = []

                while True:
                    check_stop_requested(stop_event)
                    if active_plan is None:
                        if len(completed_chapters) >= effective_max:
                            logging.warning(
                                "Reached effective_max_chapters (%d); "
                                "completing manuscript.",
                                effective_max,
                            )
                            store.mark_manuscript_complete(
                                "Maximum chapter ceiling reached."
                            )
                            break

                        decision, payload = decide_next_step(
                            config,
                            store,
                            completed_chapters,
                            telemetry=telemetry,
                        )
                        if decision == "finish":
                            break
                        if not isinstance(payload, ChapterPlan):
                            raise RuntimeError(
                                "Editorial Director returned invalid plan."
                            )
                        active_plan = payload

                    if active_plan.stage == "planned":
                        check_stop_requested(stop_event)
                        write_chapter(
                            config,
                            store,
                            active_plan,
                            completed_chapters,
                            telemetry=telemetry,
                            stop_event=stop_event,
                        )
                        active_plan = store.update_chapter_plan_stage(
                            active_plan.chapter_num, "drafted"
                        )

                    if active_plan.stage in ("drafted", "revising"):
                        sections_prose = store.load_chapter_sections_prose(active_plan)
                        if max_rev > 0:
                            prior_crit = store.load_latest_critique(
                                active_plan.chapter_num
                            )
                            if (
                                active_plan.stage == "revising"
                                and prior_crit is not None
                                and prior_crit.verdict == "revise"
                            ):
                                check_stop_requested(stop_event)
                                sections_prose = revise_chapter(
                                    config,
                                    store,
                                    active_plan,
                                    sections_prose,
                                    prior_crit,
                                    completed_chapters,
                                    telemetry=telemetry,
                                    stop_event=stop_event,
                                )
                                active_plan = store.update_chapter_plan_stage(
                                    active_plan.chapter_num,
                                    "drafted",
                                    revision_round=prior_crit.round_num,
                                )

                            round_num = active_plan.revision_round + 1
                            while round_num <= max_rev + 1:
                                check_stop_requested(stop_event)
                                critique = critique_chapter(
                                    config,
                                    store,
                                    active_plan,
                                    sections_prose,
                                    completed_chapters,
                                    round_num,
                                    equation_image_dir=equation_image_dir,
                                    prior_critique=prior_crit,
                                    telemetry=telemetry,
                                )
                                prior_crit = critique
                                if critique.verdict == "approve" or round_num > max_rev:
                                    break
                                active_plan = store.update_chapter_plan_stage(
                                    active_plan.chapter_num,
                                    "revising",
                                    revision_round=round_num,
                                )
                                check_stop_requested(stop_event)
                                sections_prose = revise_chapter(
                                    config,
                                    store,
                                    active_plan,
                                    sections_prose,
                                    critique,
                                    completed_chapters,
                                    telemetry=telemetry,
                                    stop_event=stop_event,
                                )
                                active_plan = store.update_chapter_plan_stage(
                                    active_plan.chapter_num,
                                    "drafted",
                                    revision_round=round_num,
                                )
                                round_num += 1

                        active_plan = store.update_chapter_plan_stage(
                            active_plan.chapter_num, "reviewed"
                        )

                    if active_plan.stage == "reviewed":
                        check_stop_requested(stop_event)
                        sections_prose = store.load_chapter_sections_prose(active_plan)
                        summary_text = summarise_chapter(
                            config,
                            store,
                            active_plan,
                            sections_prose,
                            telemetry=telemetry,
                        )
                        store.save_chapter_summary(
                            active_plan.chapter_num,
                            active_plan.title,
                            summary_text,
                        )
                        active_plan = store.update_chapter_plan_stage(
                            active_plan.chapter_num, "complete"
                        )
                        reconstructed, _ = store.reconstruct_book_progress()
                        completed_chapters = reconstructed
                        latest = completed_chapters[-1]
                        upd_stats = store.update_book_memory_after_chapter(
                            config,
                            latest.title,
                            latest.full_prose,
                            latest.chapter_num,
                            sections=latest.sections,
                            telemetry=telemetry,
                        )
                        recently_touched.extend(upd_stats.get("paths", []))

                        if (
                            consolidation_interval > 0
                            and latest.chapter_num % consolidation_interval == 0
                            and recently_touched
                        ):
                            store.run_consolidation_pass(
                                config,
                                candidate_paths=recently_touched,
                                telemetry=telemetry,
                            )
                            recently_touched.clear()

                        active_plan = None

                if consolidation_interval > 0 and recently_touched:
                    store.run_consolidation_pass(
                        config,
                        candidate_paths=recently_touched,
                        telemetry=telemetry,
                    )

            # --- Phase 3: Global Review, Structure, Publishing & Assembly ---
            completed_chapters, _ = store.reconstruct_book_progress()
            check_stop_requested(stop_event)
            global_review = run_global_review_and_edits(
                config,
                store,
                completed_chapters,
                equation_image_dir=equation_image_dir,
                telemetry=telemetry,
                stop_event=stop_event,
            )
            completed_chapters, _ = store.reconstruct_book_progress()
            check_stop_requested(stop_event)
            overall_summary = generate_overall_summary(
                config, store, book_title, completed_chapters, telemetry=telemetry
            )
            summary_path = save_summary_to_markdown(
                book_title, overall_summary, output_base_dir
            )

            check_stop_requested(stop_event)
            structure, pub_plan = plan_structure_and_publishing(
                config, store, completed_chapters, telemetry=telemetry
            )
            gen_params["book_subtitle"] = pub_plan.book_subtitle
            summary_context = _build_summary_context(completed_chapters)

            front_matter = generate_front_matter(
                config,
                store,
                pub_plan,
                book_title,
                author_name,
                writing_tone,
                summary_context,
                telemetry=telemetry,
                stop_event=stop_event,
            )
            back_matter = generate_back_matter(
                config,
                store,
                pub_plan,
                book_title,
                author_name,
                author_gender,
                writing_tone,
                summary_context,
                telemetry=telemetry,
                stop_event=stop_event,
            )
            blurb_text = generate_book_blurb(
                config,
                store,
                book_title,
                summary_context,
                writing_tone,
                overall_summary=overall_summary,
                pub_plan=pub_plan,
                structure=structure,
                global_review=global_review,
                telemetry=telemetry,
            )

            emitted = _emit_outputs(
                config,
                store,
                front_matter,
                completed_chapters,
                back_matter,
                blurb_text,
                summary_context,
                book_title,
                equation_image_dir,
                output_base_dir,
                structure=structure,
                global_review=global_review,
                telemetry=telemetry,
            )
            store.mark_book_complete(overall_summary, telemetry=telemetry)

            elapsed = time.time() - start_time
            logging.info(
                "Book generation finished in %.2f seconds.\n%s",
                elapsed,
                format_telemetry_summary(telemetry),
            )
            return {
                "status": "complete",
                "main_topic": main_topic,
                "book_title": book_title,
                "memory_dir": resolved_memory_dir,
                "summary_path": summary_path,
                "telemetry": telemetry,
                **emitted,
            }

        except GenerationPausedError:
            logging.warning(
                "Generation paused cleanly at checkpoint (topic='%s', "
                "vault='%s'). Re-run the same command to resume.",
                main_topic,
                resolved_memory_dir,
            )
            return {
                "status": "paused",
                "main_topic": main_topic,
                "book_title": store.book_title,
                "memory_dir": resolved_memory_dir,
                "telemetry": telemetry,
            }
