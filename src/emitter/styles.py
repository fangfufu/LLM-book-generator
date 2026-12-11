"""DOCX styling, section page geometry, TOC fields, and page numbering."""

from __future__ import annotations

import logging
from typing import Any

from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_LINE_SPACING, WD_PARAGRAPH_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt


def delete_paragraph(paragraph: Any) -> None:
    """Removes a paragraph element cleanly from its parent XML tree."""
    p = paragraph._element
    if p is not None and p.getparent() is not None:
        p.getparent().remove(p)
        paragraph._p = paragraph._element = None


def _ensure_paragraph_style(
    doc: Any,
    name: str,
    *,
    base_name: str = "Normal",
    font_name: str,
    size_pt: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    alignment: Any = None,
    space_before_pt: float | None = None,
    space_after_pt: float | None = None,
) -> Any:
    if name not in doc.styles:
        style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        base = (
            doc.styles[base_name] if base_name in doc.styles else doc.styles["Normal"]
        )
        style.base_style = base
    else:
        style = doc.styles[name]

    style.font.name = font_name
    if size_pt is not None:
        style.font.size = Pt(size_pt)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if alignment is not None:
        style.paragraph_format.alignment = alignment
    if space_before_pt is not None:
        style.paragraph_format.space_before = Pt(space_before_pt)
    if space_after_pt is not None:
        style.paragraph_format.space_after = Pt(space_after_pt)
    return style


def configure_document_styles(doc: Any, style_config: dict[str, Any]) -> None:
    """Applies programmatic typography, Part divider, list, and code styles."""
    font_name = str(style_config.get("font_name") or "Times New Roman")
    font_size = float(style_config.get("font_size") or 12)

    try:
        normal = doc.styles["Normal"]
        normal.font.name = font_name
        normal.font.size = Pt(font_size)
        normal.paragraph_format.space_after = Pt(0)
        normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

        for i in range(1, 7):
            h_name = f"Heading {i}"
            if h_name in doc.styles:
                h_style = doc.styles[h_name]
                h_style.font.name = font_name
                if i == 1:
                    h_style.paragraph_format.space_before = Pt(18)
                    h_style.paragraph_format.space_after = Pt(6)
                elif i == 2:
                    h_style.paragraph_format.space_before = Pt(12)
                    h_style.paragraph_format.space_after = Pt(4)
                else:
                    h_style.paragraph_format.space_before = Pt(6)
                    h_style.paragraph_format.space_after = Pt(2)

        _ensure_paragraph_style(
            doc,
            "Title",
            font_name=font_name,
            size_pt=28,
            bold=True,
            alignment=WD_PARAGRAPH_ALIGNMENT.CENTER,
            space_after_pt=6,
        )
        _ensure_paragraph_style(
            doc,
            "Subtitle",
            font_name=font_name,
            size_pt=16,
            italic=True,
            alignment=WD_PARAGRAPH_ALIGNMENT.CENTER,
            space_after_pt=18,
        )
        _ensure_paragraph_style(
            doc,
            "Part Label",
            font_name=font_name,
            size_pt=max(12.0, font_size + 2),
            bold=True,
            alignment=WD_PARAGRAPH_ALIGNMENT.CENTER,
            space_before_pt=108,
            space_after_pt=8,
        )
        _ensure_paragraph_style(
            doc,
            "Part Title",
            base_name="Heading 1",
            font_name=font_name,
            size_pt=22,
            bold=True,
            alignment=WD_PARAGRAPH_ALIGNMENT.CENTER,
            space_before_pt=12,
            space_after_pt=10,
        )
        _ensure_paragraph_style(
            doc,
            "Part Subtitle",
            font_name=font_name,
            size_pt=14,
            italic=True,
            alignment=WD_PARAGRAPH_ALIGNMENT.CENTER,
            space_after_pt=18,
        )
        _ensure_paragraph_style(
            doc,
            "Part Epigraph",
            font_name=font_name,
            size_pt=font_size,
            italic=True,
            alignment=WD_PARAGRAPH_ALIGNMENT.CENTER,
            space_before_pt=24,
            space_after_pt=12,
        )
        _ensure_paragraph_style(
            doc,
            "TOC Heading",
            font_name=font_name,
            size_pt=18,
            bold=True,
            alignment=WD_PARAGRAPH_ALIGNMENT.LEFT,
            space_before_pt=12,
            space_after_pt=12,
        )

        if "List Bullet" not in doc.styles:
            lb_style = doc.styles.add_style("List Bullet", WD_STYLE_TYPE.PARAGRAPH)
            lb_style.base_style = doc.styles["Normal"]
            lb_style.paragraph_format.left_indent = Inches(0.25)
            lb_style.paragraph_format.first_line_indent = Inches(-0.25)
        else:
            lb_style = doc.styles["List Bullet"]
            if lb_style.paragraph_format.left_indent is None:
                lb_style.paragraph_format.left_indent = Inches(0.25)
            if lb_style.paragraph_format.first_line_indent is None:
                lb_style.paragraph_format.first_line_indent = Inches(-0.25)

        for i in range(2, 5):
            style_name = f"List Bullet {i}"
            base_name = f"List Bullet {i - 1}" if i > 2 else "List Bullet"
            indent_inches = (i - 1) * 0.35
            if style_name not in doc.styles:
                lb_nested = doc.styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
                lb_nested.base_style = (
                    doc.styles[base_name]
                    if base_name in doc.styles
                    else doc.styles["Normal"]
                )
                lb_nested.paragraph_format.left_indent = Inches(indent_inches)
                lb_nested.paragraph_format.first_line_indent = Inches(-0.25)
            else:
                lb_nested = doc.styles[style_name]
                if lb_nested.paragraph_format.left_indent != Inches(indent_inches):
                    lb_nested.paragraph_format.left_indent = Inches(indent_inches)
                    lb_nested.paragraph_format.first_line_indent = Inches(-0.25)

        code_base = "No Spacing" if "No Spacing" in doc.styles else "Normal"
        _ensure_paragraph_style(
            doc,
            "CodeBlock",
            base_name=code_base,
            font_name="Courier New",
            size_pt=10,
        )
        logging.info("DOCX styles configured.")
    except Exception as exc:
        logging.error("Error setting up DOCX styles: %s", exc)


def configure_section_layout(
    section: Any,
    *,
    page_preset: str = "6x9",
    top_mm: float = 19,
    bottom_mm: float = 19,
    outside_mm: float = 13,
    inside_mm: float = 19,
    gutter_mm: float = 0,
) -> float | None:
    """Sets page size, mirrored margins, and returns usable width in inches."""
    if page_preset == "6x9":
        section.page_width = Inches(6)
        section.page_height = Inches(9)
    elif page_preset == "A4":
        section.page_width = Mm(210)
        section.page_height = Mm(297)
    else:
        logging.error(
            "Unsupported page_size_preset '%s'. Using Word default size.",
            page_preset,
        )

    try:
        section.top_margin = Mm(top_mm)
        section.bottom_margin = Mm(bottom_mm)
        section.left_margin = Mm(outside_mm)
        section.right_margin = Mm(inside_mm)
        section.gutter = Mm(gutter_mm)
        pg_mar = section._sectPr.find(qn("w:pgMar"))
        if pg_mar is not None:
            pg_mar.set(qn("w:mirrorMargins"), "true")
    except Exception as exc:
        logging.error("Error setting section margins: %s", exc)

    if section.page_width is not None:
        page_width_mm = section.page_width / Mm(1)
        usable_mm = page_width_mm - outside_mm - inside_mm - gutter_mm
        return usable_mm / 25.4
    return None


def add_odd_page_section(doc: Any, template_section: Any) -> Any:
    """
    Appends an ``ODD_PAGE`` section break and copies geometry & mirrored
    margins from ``template_section``.
    """
    new_sec = doc.add_section(WD_SECTION.ODD_PAGE)
    new_sec.page_height = template_section.page_height
    new_sec.page_width = template_section.page_width
    new_sec.left_margin = template_section.left_margin
    new_sec.right_margin = template_section.right_margin
    new_sec.top_margin = template_section.top_margin
    new_sec.bottom_margin = template_section.bottom_margin
    new_sec.gutter = template_section.gutter
    pg_mar = new_sec._sectPr.find(qn("w:pgMar"))
    if pg_mar is not None:
        pg_mar.set(qn("w:mirrorMargins"), "true")
    return new_sec


def set_page_numbering(
    section: Any, format_code: str, start_number: int | None = None
) -> None:
    """Adds a centred ``PAGE`` field to ``section.footer``."""
    footer = section.footer
    if footer.is_linked_to_previous and start_number is not None:
        footer.is_linked_to_previous = False

    if footer.paragraphs:
        pf = footer.paragraphs[0]
        pf.clear()
        for extra in footer.paragraphs[1:]:
            delete_paragraph(extra)
    else:
        pf = footer.add_paragraph()

    pf.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

    run_begin = pf.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = pf.add_run()
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    run_instr._r.append(instr_text)

    run_sep = pf.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_end = pf.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)

    sect_pr = section._sectPr
    pg_num_type = sect_pr.find(qn("w:pgNumType"))
    if pg_num_type is not None:
        sect_pr.remove(pg_num_type)

    pg_num_type = OxmlElement("w:pgNumType")
    sect_pr.append(pg_num_type)
    pg_num_type.set(qn("w:fmt"), format_code)
    if start_number is not None:
        pg_num_type.set(qn("w:start"), str(start_number))


def enable_update_fields_on_open(doc: Any) -> None:
    """Sets ``<w:updateFields w:val="true"/>`` in ``settings.xml``."""
    settings_el = doc.settings.element
    existing = settings_el.find(qn("w:updateFields"))
    if existing is None:
        existing = OxmlElement("w:updateFields")
        settings_el.append(existing)
    existing.set(qn("w:val"), "true")


def add_table_of_contents(
    doc: Any,
    *,
    title: str = "Contents",
    max_level: int = 3,
) -> None:
    """
    Emits a Word Table of Contents field (``TOC \\o "1-3" \\h \\z \\u``) and
    marks ``settings.xml`` to auto-populate page numbers on open.
    """
    heading_style = (
        doc.styles["TOC Heading"]
        if "TOC Heading" in doc.styles
        else doc.styles["Title"]
        if "Title" in doc.styles
        else doc.styles["Heading 1"]
    )
    doc.add_paragraph(title, style=heading_style)

    toc_p = doc.add_paragraph()
    run_begin = toc_p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    fld_begin.set(qn("w:dirty"), "true")
    run_begin._r.append(fld_begin)

    run_instr = toc_p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f' TOC \\o "1-{max_level}" \\h \\z \\u '
    run_instr._r.append(instr)

    run_sep = toc_p.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    toc_p.add_run("Update field in Word or LibreOffice to populate page numbers.")

    run_end = toc_p.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)

    enable_update_fields_on_open(doc)
