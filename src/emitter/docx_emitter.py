"""Main book DOCX, assembled Markdown, and Marketing DOCX emitters."""

from __future__ import annotations

import logging
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import Pt

from src.constants import DEFAULT_WRITING_TONE
from src.emitter.html_to_docx import markdown_to_docx
from src.emitter.styles import (
    add_odd_page_section,
    add_table_of_contents,
    configure_document_styles,
    configure_section_layout,
    set_page_numbering,
)
from src.llm.provider import get_configured_model_name
from src.llm.telemetry import format_telemetry_summary
from src.models import (
    BookManuscript,
    BookStructure,
    GlobalReviewReport,
    ManuscriptChapter,
    ManuscriptPart,
    ManuscriptSection,
    RunTelemetry,
)
from src.utils import sanitize_filename

_FRONT_MATTER_ORDER: tuple[str, ...] = (
    "dedication",
    "foreword",
    "preface",
    "acknowledgements",
)
_BACK_MATTER_ORDER: tuple[str, ...] = (
    "appendix",
    "glossary",
    "bibliography",
    "about_the_author",
)


def _to_roman(num: int) -> str:
    val_map = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ]
    out: list[str] = []
    remaining = max(1, num)
    for val, sym in val_map:
        while remaining >= val:
            out.append(sym)
            remaining -= val
    return "".join(out)


def _build_manuscript(
    front_matter: dict[str, Any],
    body_matter: BookManuscript | Mapping[str, Sequence[Mapping[str, Any]]],
    back_matter: dict[str, Any],
    book_title: str,
    *,
    book_structure: BookStructure | None = None,
) -> BookManuscript:
    if isinstance(body_matter, BookManuscript):
        return body_matter

    tp = front_matter.get("title_page") or {}
    chapters: list[ManuscriptChapter] = []
    for ch_num, (raw_title, raw_secs) in enumerate(body_matter.items(), start=1):
        display_title = (
            book_structure.get_chapter_title(ch_num, str(raw_title))
            if book_structure is not None
            else str(raw_title)
        )
        secs = tuple(
            ManuscriptSection(
                title=str(s.get("title") or "").strip(),
                content=str(s.get("content") or ""),
            )
            for s in raw_secs
        )
        chapters.append(
            ManuscriptChapter(
                chapter_num=ch_num,
                title=display_title,
                sections=secs,
            )
        )

    parts_list: list[ManuscriptPart] = []
    use_parts = bool(
        book_structure and book_structure.use_parts and book_structure.parts
    )
    if use_parts and book_structure is not None:
        by_num = {c.chapter_num: c for c in chapters}
        for part in book_structure.parts:
            part_chs = tuple(
                by_num[n]
                for n in range(part.start_chapter, part.end_chapter + 1)
                if n in by_num
            )
            parts_list.append(
                ManuscriptPart(
                    title=part.title,
                    subtitle=part.subtitle,
                    epigraph=part.epigraph,
                    chapters=part_chs,
                )
            )

    return BookManuscript(
        book_title=str(tp.get("title") or book_title),
        book_subtitle=str(tp.get("subtitle") or ""),
        author_name=str(tp.get("author") or ""),
        front_matter=dict(front_matter),
        parts=tuple(parts_list),
        chapters=tuple(chapters),
        back_matter=dict(back_matter),
        use_parts=use_parts,
        include_table_of_contents=bool(front_matter.get("table_of_contents", False)),
    )


def _valid_front_items(front_matter: Mapping[str, Any]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for key in _FRONT_MATTER_ORDER:
        content = front_matter.get(key)
        if (
            isinstance(content, str)
            and content.strip()
            and not content.startswith(
                f"[{key.replace('_', ' ').title()} content generation failed.]"
            )
            and not content.startswith(f"[{key.title()} content generation failed.]")
        ):
            items.append((key, content))
    return items


def _valid_back_items(
    config: Mapping[str, Any], back_matter: Mapping[str, Any]
) -> list[tuple[str, Any]]:
    gen_params = config.get("generation_params", {})
    legacy_about = (
        gen_params.get("include_about_author_in_main_book", True)
        if isinstance(gen_params, Mapping)
        else True
    )
    items: list[tuple[str, Any]] = []
    for key in _BACK_MATTER_ORDER:
        if key == "about_the_author" and not legacy_about:
            continue
        val = back_matter.get(key)
        if not val:
            continue
        if key == "appendix" and isinstance(val, list):
            items.append((key, val))
        elif isinstance(val, str) and not val.startswith(
            f"[{key.replace('_', ' ').title()} content generation failed.]"
        ):
            items.append((key, val))
    return items


def _emit_chapter(
    doc: Any,
    chapter: ManuscriptChapter,
    config: dict[str, Any],
    usable_width_inches: float | None,
    equation_image_dir: pathlib.Path,
    *,
    chapter_style: str,
    section_style: str,
    inline_offset_continuous: int,
    inline_offset_sectioned: int,
) -> None:
    doc.add_paragraph(chapter.title, style=chapter_style)
    for sec_idx, sec in enumerate(chapter.sections, start=1):
        if sec.title:
            doc.add_paragraph(sec.title, style=section_style)
            offset = inline_offset_sectioned
        else:
            offset = inline_offset_continuous
        safe_ch = sanitize_filename(chapter.title, 30)
        safe_sec = sanitize_filename(sec.title or "body", 30)
        ctx_label = f"Chap{chapter.chapter_num}_{safe_ch}_Sec{sec_idx}_{safe_sec}"
        markdown_to_docx(
            sec.content,
            doc,
            doc,
            config,
            usable_width_inches,
            equation_image_dir,
            context_label=ctx_label,
            heading_offset=offset,
        )


def assemble_docx(
    config: dict[str, Any],
    front_matter: dict[str, Any],
    body_matter: BookManuscript | Mapping[str, Sequence[Mapping[str, Any]]],
    back_matter: dict[str, Any],
    book_title: str,
    equation_image_dir: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    book_structure: BookStructure | None = None,
) -> pathlib.Path | None:
    """
    Assembles the main print-ready DOCX manuscript with mirrored margins,
    odd-page section breaks, optional Word TOC, optional Part divider pages,
    adaptive heading offsets, and rendered LaTeX equations.
    """
    logging.info("Assembling main DOCX file...")
    manuscript = _build_manuscript(
        front_matter,
        body_matter,
        back_matter,
        book_title,
        book_structure=book_structure,
    )

    filename_stem = sanitize_filename(manuscript.book_title)
    output_filename = pathlib.Path(output_dir) / f"{filename_stem}.docx"
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    logging.info("Main book filename set to: '%s'", output_filename)

    style_config = config.get("style_params", {})
    font_size = float(style_config.get("font_size", 12))
    page_preset = str(style_config.get("page_size_preset", "6x9"))
    margin_cfg = style_config.get("margins_mm", {})

    style_docx_path = style_config.get("style_docx")
    doc = None
    template_used = False
    if style_docx_path:
        try:
            style_path = pathlib.Path(style_docx_path)
            if style_path.is_file():
                doc = Document(str(style_path))
                template_used = True
        except Exception as exc:
            logging.error("Error loading template '%s': %s", style_docx_path, exc)

    if doc is None:
        doc = Document()
    if not template_used:
        configure_document_styles(doc, style_config)

    section0 = doc.sections[0]
    usable_width_inches = configure_section_layout(
        section0,
        page_preset=page_preset,
        top_mm=float(margin_cfg.get("top", 19)),
        bottom_mm=float(margin_cfg.get("bottom", 19)),
        outside_mm=float(margin_cfg.get("left", 13)),
        inside_mm=float(margin_cfg.get("right", 19)),
        gutter_mm=float(margin_cfg.get("gutter", 0)),
    )

    # --- Section 0: Title Page ---
    doc.add_paragraph().paragraph_format.space_before = Pt(72)
    title_p = doc.add_paragraph(manuscript.book_title, style="Title")
    if manuscript.book_subtitle:
        doc.add_paragraph(manuscript.book_subtitle, style="Subtitle")
    else:
        title_p.paragraph_format.space_after = Pt(24)

    if manuscript.author_name:
        author_p = doc.add_paragraph()
        author_p.paragraph_format.space_before = Pt(36)
        author_p.add_run(f"By {manuscript.author_name}")
        author_p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

    # --- Section 1: Copyright Page ---
    add_odd_page_section(doc, section0)
    cp_text = str(manuscript.front_matter.get("copyright_page") or "").strip()
    if cp_text:
        cp_paras = re.split(r"\n\s*\n", cp_text)
        first_cp = doc.add_paragraph()
        first_cp.paragraph_format.space_before = Pt(60)
        first_cp.add_run(re.sub(r"\s*\n\s*", " ", cp_paras[0].strip()))
        first_cp.alignment = WD_PARAGRAPH_ALIGNMENT.LEFT
        for run in first_cp.runs:
            run.font.size = Pt(max(7.0, font_size - 2))
        for cp_para in cp_paras[1:]:
            para_text = re.sub(r"\s*\n\s*", " ", cp_para.strip())
            p = doc.add_paragraph(para_text)
            p.alignment = WD_PARAGRAPH_ALIGNMENT.LEFT
            for run in p.runs:
                run.font.size = Pt(max(7.0, font_size - 2))

    # --- Section 2: Rest of Front Matter ---
    section2 = add_odd_page_section(doc, section0)
    has_fm = False
    if manuscript.include_table_of_contents:
        add_table_of_contents(doc)
        has_fm = True

    for key, content in _valid_front_items(manuscript.front_matter):
        if has_fm:
            doc.add_page_break()
        doc.add_paragraph(key.replace("_", " ").title(), style="Heading 1")
        markdown_to_docx(
            content,
            doc,
            doc,
            config,
            usable_width_inches,
            equation_image_dir,
            context_label=f"FrontMatter_{key}",
            heading_offset=1,
        )
        has_fm = True

    set_page_numbering(section2, format_code="lowerRoman", start_number=3)

    # --- Section 3: Body Matter ---
    section3 = add_odd_page_section(doc, section0)
    if manuscript.use_parts and manuscript.parts:
        for p_idx, part in enumerate(manuscript.parts, start=1):
            if p_idx > 1:
                doc.add_page_break()
            label_style = (
                doc.styles["Part Label"]
                if "Part Label" in doc.styles
                else doc.styles["Subtitle"]
            )
            doc.add_paragraph(f"Part {_to_roman(p_idx)}", style=label_style)
            part_h1 = doc.add_paragraph(part.title, style="Heading 1")
            part_h1.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            if part.subtitle:
                sub_style = (
                    doc.styles["Part Subtitle"]
                    if "Part Subtitle" in doc.styles
                    else doc.styles["Subtitle"]
                )
                doc.add_paragraph(part.subtitle, style=sub_style)
            if part.epigraph:
                ep_style = (
                    doc.styles["Part Epigraph"]
                    if "Part Epigraph" in doc.styles
                    else doc.styles["Quote"]
                    if "Quote" in doc.styles
                    else doc.styles["Normal"]
                )
                doc.add_paragraph(part.epigraph, style=ep_style)
            doc.add_page_break()

            for c_idx, chapter in enumerate(part.chapters):
                _emit_chapter(
                    doc,
                    chapter,
                    config,
                    usable_width_inches,
                    equation_image_dir,
                    chapter_style="Heading 2",
                    section_style="Heading 3",
                    inline_offset_continuous=2,
                    inline_offset_sectioned=2,
                )
                if c_idx < len(part.chapters) - 1:
                    doc.add_page_break()
    else:
        for c_idx, chapter in enumerate(manuscript.chapters):
            _emit_chapter(
                doc,
                chapter,
                config,
                usable_width_inches,
                equation_image_dir,
                chapter_style="Heading 1",
                section_style="Heading 2",
                inline_offset_continuous=1,
                inline_offset_sectioned=2,
            )
            if c_idx < len(manuscript.chapters) - 1:
                doc.add_page_break()

    set_page_numbering(section3, format_code="decimal", start_number=1)

    # --- Section 4: Back Matter ---
    section4 = add_odd_page_section(doc, section0)
    has_bm = False
    for key, content in _valid_back_items(config, manuscript.back_matter):
        if has_bm:
            doc.add_page_break()
        doc.add_paragraph(key.replace("_", " ").title(), style="Heading 1")
        if key == "appendix" and isinstance(content, list):
            for idx, sub in enumerate(content):
                sub_title = str(sub.get("title") or "Untitled Subsection")
                sub_md = str(sub.get("content") or "[Content missing]")
                doc.add_paragraph(sub_title, style="Heading 2")
                markdown_to_docx(
                    sub_md,
                    doc,
                    doc,
                    config,
                    usable_width_inches,
                    equation_image_dir,
                    context_label=(
                        f"BackMatter_Appendix_{sanitize_filename(sub_title, 30)}"
                    ),
                    heading_offset=2,
                )
                if idx < len(content) - 1:
                    doc.add_page_break()
        else:
            markdown_to_docx(
                str(content),
                doc,
                doc,
                config,
                usable_width_inches,
                equation_image_dir,
                context_label=f"BackMatter_{key}",
                heading_offset=1,
            )
        has_bm = True

    set_page_numbering(section4, format_code="decimal", start_number=None)

    try:
        doc.save(str(output_filename))
        logging.info("Main DOCX assembly complete: '%s'", output_filename)
        return output_filename
    except Exception as exc:
        logging.error("Error saving main DOCX '%s': %s", output_filename, exc)
        return None


def assemble_markdown(
    config: dict[str, Any],
    front_matter: dict[str, Any],
    body_matter: BookManuscript | Mapping[str, Sequence[Mapping[str, Any]]],
    back_matter: dict[str, Any],
    book_title: str,
    output_dir: pathlib.Path,
    *,
    book_structure: BookStructure | None = None,
) -> pathlib.Path | None:
    """Emits an assembled Markdown manuscript ``<Book_Title>.md``."""
    manuscript = _build_manuscript(
        front_matter,
        body_matter,
        back_matter,
        book_title,
        book_structure=book_structure,
    )
    filename_stem = sanitize_filename(manuscript.book_title)
    output_filename = pathlib.Path(output_dir) / f"{filename_stem}.md"
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    lines: list[str] = [f"# {manuscript.book_title}", ""]
    if manuscript.book_subtitle:
        lines.extend([f"*{manuscript.book_subtitle}*", ""])
    if manuscript.author_name:
        lines.extend([f"By {manuscript.author_name}", ""])

    cp_text = str(manuscript.front_matter.get("copyright_page") or "").strip()
    if cp_text:
        lines.extend(["---", "", cp_text, "", "---", ""])

    for key, content in _valid_front_items(manuscript.front_matter):
        lines.extend([f"# {key.replace('_', ' ').title()}", "", content.strip(), ""])

    if manuscript.use_parts and manuscript.parts:
        for p_idx, part in enumerate(manuscript.parts, start=1):
            lines.append(f"# Part {_to_roman(p_idx)}: {part.title}")
            lines.append("")
            if part.subtitle:
                lines.extend([f"*{part.subtitle}*", ""])
            if part.epigraph:
                lines.extend([f"> {part.epigraph}", ""])
            for chapter in part.chapters:
                lines.extend([f"## {chapter.title}", ""])
                for sec in chapter.sections:
                    if sec.title:
                        lines.extend([f"### {sec.title}", ""])
                    lines.extend([sec.content.strip(), ""])
    else:
        for chapter in manuscript.chapters:
            lines.extend([f"# {chapter.title}", ""])
            for sec in chapter.sections:
                if sec.title:
                    lines.extend([f"## {sec.title}", ""])
                lines.extend([sec.content.strip(), ""])

    for key, content in _valid_back_items(config, manuscript.back_matter):
        lines.extend([f"# {key.replace('_', ' ').title()}", ""])
        if key == "appendix" and isinstance(content, list):
            for sub in content:
                lines.extend(
                    [
                        f"## {sub.get('title', 'Section')}",
                        "",
                        str(sub.get("content") or "").strip(),
                        "",
                    ]
                )
        else:
            lines.extend([str(content).strip(), ""])

    try:
        output_filename.write_text("\n".join(lines), encoding="utf-8")
        logging.info("Assembled Markdown saved: '%s'", output_filename)
        return output_filename
    except Exception as exc:
        logging.error("Error saving assembled Markdown '%s': %s", output_filename, exc)
        return None


def assemble_marketing_docx(
    config: dict[str, Any],
    back_matter_content: dict[str, Any],
    blurb_content: str,
    summary_context: str,
    main_book_filename_stem: str,
    equation_image_dir: pathlib.Path,
    output_dir: pathlib.Path,
    overall_story: str | None = None,
    chapter_breakdown: Sequence[Mapping[str, Any]] | None = None,
    *,
    blueprint_text: str | None = None,
    book_form: str | None = None,
    vault_overview: str | None = None,
    book_structure: BookStructure | None = None,
    global_review: GlobalReviewReport | None = None,
    telemetry: RunTelemetry | None = None,
) -> pathlib.Path | None:
    """Assembles the domain-neutral ``<Book_Title>_Marketing.docx`` pack."""
    if not main_book_filename_stem:
        logging.error("Cannot create marketing DOCX without main book filename stem.")
        return None

    output_filename = (
        pathlib.Path(output_dir) / f"{main_book_filename_stem}_Marketing.docx"
    )
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    logging.info("Assembling marketing DOCX file: '%s'", output_filename)

    doc = Document()
    style_config = config.get("style_params", {})
    configure_document_styles(doc, style_config)
    gen_params = config.get("generation_params", {})

    # 1. Book Details
    doc.add_paragraph("Book Details", style="Heading 1")
    doc.add_paragraph("Book Title:", style="Heading 2")
    doc.add_paragraph(str(gen_params.get("book_title") or "[Not Specified]"))

    doc.add_paragraph("Book Subtitle:", style="Heading 2")
    doc.add_paragraph(str(gen_params.get("book_subtitle") or "[Not Specified]"))

    if gen_params.get("random_topic_seed"):
        doc.add_paragraph("Random Topic Seed:", style="Heading 2")
        doc.add_paragraph(str(gen_params["random_topic_seed"]))

    doc.add_paragraph("LLM Model Used:", style="Heading 2")
    doc.add_paragraph(get_configured_model_name(config))

    if book_form:
        doc.add_paragraph("Book Form:", style="Heading 2")
        doc.add_paragraph(book_form)

    doc.add_paragraph("Main Topic:", style="Heading 2")
    doc.add_paragraph(str(gen_params.get("main_topic") or "[Not Specified]"))

    doc.add_paragraph("Writing Tone:", style="Heading 2")
    doc.add_paragraph(str(gen_params.get("writing_tone") or DEFAULT_WRITING_TONE))

    doc.add_paragraph("Setting:", style="Heading 2")
    doc.add_paragraph(str(gen_params.get("setting") or "[Not Specified]"))

    doc.add_paragraph("Author Details:", style="Heading 2")
    doc.add_paragraph(f"Name: {gen_params.get('author_name', '[Not Specified]')}")
    doc.add_paragraph(f"Gender: {gen_params.get('author_gender', '[Not Specified]')}")

    if telemetry is not None and telemetry.total_calls > 0:
        doc.add_paragraph("Generation Telemetry:", style="Heading 2")
        doc.add_paragraph(format_telemetry_summary(telemetry))

    doc.add_page_break()

    # 2. Book Blurb
    doc.add_paragraph("Book Blurb", style="Heading 1")
    markdown_to_docx(
        blurb_content or "[Blurb generation failed]",
        doc,
        doc,
        config,
        None,
        equation_image_dir,
        context_label="Marketing_Blurb",
        heading_offset=1,
    )
    doc.add_page_break()

    # 3. Editorial Review (when global review was run)
    if global_review is not None:
        doc.add_paragraph("Editorial Review", style="Heading 1")
        doc.add_paragraph(f"Verdict: {global_review.verdict}")
        if global_review.applied_chapters:
            ch_list = ", ".join(str(c) for c in global_review.applied_chapters)
            doc.add_paragraph(f"Chapters Revised: {ch_list}")
        if global_review.overall_assessment:
            markdown_to_docx(
                global_review.overall_assessment,
                doc,
                doc,
                config,
                None,
                equation_image_dir,
                context_label="Marketing_EditorialReview",
                heading_offset=1,
            )
        if global_review.strengths:
            doc.add_paragraph("Key Strengths", style="Heading 2")
            for item in global_review.strengths:
                doc.add_paragraph(f"• {item}")
        doc.add_page_break()

    # 4. Book Blueprint
    effective_bp = blueprint_text or overall_story
    if effective_bp:
        doc.add_paragraph("Book Blueprint", style="Heading 1")
        markdown_to_docx(
            effective_bp,
            doc,
            doc,
            config,
            None,
            equation_image_dir,
            context_label="Marketing_Blueprint",
            heading_offset=1,
        )
        doc.add_page_break()

    # 4. Knowledge Graph Overview
    if vault_overview:
        doc.add_paragraph("Knowledge Graph Overview", style="Heading 1")
        markdown_to_docx(
            vault_overview,
            doc,
            doc,
            config,
            None,
            equation_image_dir,
            context_label="Marketing_VaultOverview",
            heading_offset=1,
        )
        doc.add_page_break()

    # 5. Book Structure & Chapter Breakdown
    if chapter_breakdown:
        doc.add_paragraph("Book Structure & Chapter Breakdown", style="Heading 1")
        if book_structure and book_structure.use_parts and book_structure.parts:
            for p_idx, part in enumerate(book_structure.parts, start=1):
                doc.add_paragraph(
                    f"Part {_to_roman(p_idx)}: {part.title} "
                    f"(Chapters {part.start_chapter}-{part.end_chapter})",
                    style="Heading 2",
                )
        for idx, chapter in enumerate(chapter_breakdown, start=1):
            ch_num = int(chapter.get("chapter_num") or idx)
            raw_title = str(chapter.get("title") or f"Chapter {ch_num}")
            title = (
                book_structure.get_chapter_title(ch_num, raw_title)
                if book_structure is not None
                else raw_title
            )
            doc.add_paragraph(f"Chapter {ch_num}: {title}", style="Heading 2")
            sec_titles = chapter.get("sections") or []
            if sec_titles:
                doc.add_paragraph("Sections: " + ", ".join(str(s) for s in sec_titles))
            ch_sum = str(chapter.get("summary") or "[No summary provided]")
            markdown_to_docx(
                ch_sum,
                doc,
                doc,
                config,
                None,
                equation_image_dir,
                context_label=f"Marketing_Chapter_{ch_num}",
                heading_offset=2,
            )
        doc.add_page_break()

    # 6. Book Summary
    doc.add_paragraph("Book Summary", style="Heading 1")
    cleaned_summary = (summary_context or "").strip()
    if cleaned_summary and cleaned_summary != "[No chapter summaries available]":
        cleaned_summary = re.sub(
            r"^\s*Chapter summaries:\s*",
            "",
            cleaned_summary,
            flags=re.IGNORECASE,
        ).strip()
        markdown_to_docx(
            cleaned_summary,
            doc,
            doc,
            config,
            None,
            equation_image_dir,
            context_label="Marketing_Summary",
            heading_offset=1,
        )
    else:
        doc.add_paragraph("[No summary points available]")
    doc.add_page_break()

    # 7. About the Author
    doc.add_paragraph("About the Author", style="Heading 1")
    about_author = (
        back_matter_content.get("about_the_author_marketing")
        or back_matter_content.get("about_the_author")
        or "[About the Author generation failed]"
    )
    markdown_to_docx(
        str(about_author),
        doc,
        doc,
        config,
        None,
        equation_image_dir,
        context_label="Marketing_AboutAuthor",
        heading_offset=1,
    )

    try:
        doc.save(str(output_filename))
        logging.info("Marketing DOCX assembly complete: '%s'", output_filename)
        return output_filename
    except Exception as exc:
        logging.error("Error saving marketing DOCX '%s': %s", output_filename, exc)
        return None
