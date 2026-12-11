"""HTML-AST-to-DOCX conversion with adaptive heading offsets and math."""

from __future__ import annotations

import logging
import pathlib
from typing import Any

from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image

from src.constants import (
    DEFAULT_DISPLAY_MATH_HEIGHT_INCHES,
    DEFAULT_INLINE_MATH_HEIGHT_MULTIPLIER,
)
from src.emitter.styles import delete_paragraph
from src.processor import clean_html_tree, process_markdown_to_html
from src.utils import render_latex_to_image

_BLOCK_TAGS = frozenset(
    {
        "p",
        "ul",
        "ol",
        "table",
        "blockquote",
        "pre",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "div",
    }
)

_KNOWN_TAGS = frozenset(
    {
        "strong",
        "b",
        "em",
        "i",
        "span",
        "br",
        "a",
        "code",
        "p",
        "ul",
        "ol",
        "li",
        "table",
        "tr",
        "td",
        "th",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "pre",
        "hr",
        "div",
    }
)


def apply_formatting(run: Any, bold: bool = False, italic: bool = False) -> None:
    """Applies bold and italic formatting flags to a python-docx run."""
    run.bold = bold
    run.italic = italic


def process_node_content(
    node: Any,
    paragraph: Any,
    container: Any,
    doc: Any,
    config: dict[str, Any],
    usable_width_inches: float | None,
    equation_image_dir: pathlib.Path,
    is_bold: bool = False,
    is_italic: bool = False,
) -> None:
    """
    Recursively converts an lxml node's inline text and children into runs.
    """
    if node.text:
        run = paragraph.add_run(node.text)
        apply_formatting(run, is_bold, is_italic)

    for child in node:
        node_class = child.get("class", "")
        child_tag = child.tag

        new_bold = is_bold or child_tag in ("strong", "b")
        new_italic = is_italic or child_tag in ("em", "i")

        is_block = child_tag in _BLOCK_TAGS and not (
            child_tag == "div" and "arithmatex" in node_class
        )

        if is_block:
            if child.tail:
                run = paragraph.add_run(child.tail)
                apply_formatting(run, is_bold, is_italic)
        elif child_tag == "br":
            run = paragraph.add_run()
            run.add_break()
            if child.tail:
                run = paragraph.add_run(child.tail)
                apply_formatting(run, is_bold, is_italic)
        elif child_tag == "span" and "arithmatex" in node_class:
            latex_code = child.text_content().strip()
            if latex_code:
                image_path = render_latex_to_image(
                    latex_code, equation_image_dir, is_display_style=False
                )
                if image_path:
                    try:
                        pic_run = paragraph.add_run()
                        font_size_pt = 12.0
                        if (
                            paragraph.style
                            and paragraph.style.font
                            and paragraph.style.font.size
                        ):
                            font_size_pt = paragraph.style.font.size.pt
                        elif paragraph.runs:
                            for prev_run in reversed(paragraph.runs[:-1]):
                                if prev_run.font and prev_run.font.size:
                                    font_size_pt = prev_run.font.size.pt
                                    break

                        inline_mult = config.get("style_params", {}).get(
                            "inline_math_height_multiplier",
                            DEFAULT_INLINE_MATH_HEIGHT_MULTIPLIER,
                        )
                        pic_run.add_picture(
                            image_path, height=Pt(font_size_pt * inline_mult)
                        )
                        rpr = pic_run._r.get_or_add_rPr()
                        pos_el = OxmlElement("w:position")
                        default_offset = -4
                        raw_offset = config.get("style_params", {}).get(
                            "inline_math_vertical_offset_half_points",
                            default_offset,
                        )
                        try:
                            v_offset = int(raw_offset)
                        except (ValueError, TypeError):
                            v_offset = default_offset
                        pos_el.set(qn("w:val"), str(v_offset))
                        rpr.append(pos_el)
                    except Exception as img_err:
                        logging.error(
                            "Error adding inline math picture %s: %s",
                            image_path,
                            img_err,
                        )
                        err_run = paragraph.add_run(
                            f"[Err: Inline Math '{latex_code[:20]}...']"
                        )
                        apply_formatting(err_run, is_bold, is_italic)
                else:
                    err_run = paragraph.add_run(f"[Render Err: {latex_code[:20]}...]")
                    apply_formatting(err_run, is_bold, is_italic)
            else:
                err_run = paragraph.add_run("[Err: Empty Math Span]")
                apply_formatting(err_run, is_bold, is_italic)

            if child.tail:
                run = paragraph.add_run(child.tail)
                apply_formatting(run, is_bold, is_italic)
        else:
            process_node_content(
                child,
                paragraph,
                container,
                doc,
                config,
                usable_width_inches,
                equation_image_dir,
                new_bold,
                new_italic,
            )
            if child.tail:
                run = paragraph.add_run(child.tail)
                apply_formatting(run, is_bold, is_italic)


def process_mixed_content(
    parent_node: Any,
    paragraph: Any,
    container: Any,
    doc: Any,
    config: dict[str, Any],
    usable_width_inches: float | None,
    equation_image_dir: pathlib.Path,
) -> None:
    """Processes mixed inline content inside a block HTML element."""
    process_node_content(
        parent_node,
        paragraph,
        container,
        doc,
        config,
        usable_width_inches,
        equation_image_dir,
        is_bold=False,
        is_italic=False,
    )


def add_html_content_to_cell(
    html_node: Any,
    cell: Any,
    doc: Any,
    config: dict[str, Any],
    usable_width_inches: float | None,
    equation_image_dir: pathlib.Path,
) -> None:
    """Populates a DOCX table cell from an HTML ``<td>`` or ``<th>`` node."""
    for p in list(cell.paragraphs):
        delete_paragraph(p)

    p = cell.add_paragraph()
    process_mixed_content(
        html_node,
        p,
        cell,
        doc,
        config,
        usable_width_inches,
        equation_image_dir,
    )
    if not cell.paragraphs:
        cell.add_paragraph()


def _add_display_math_image(
    container: Any,
    config: dict[str, Any],
    usable_width_inches: float | None,
    image_path: str,
    latex_for_log: str,
) -> None:
    p = container.add_paragraph()
    try:
        is_main_body = hasattr(container, "add_table")
        run = p.add_run()
        try:
            with Image.open(image_path) as img:
                width_px, height_px = img.size
                dpi = 300.0
                img_w = width_px / dpi
                img_h = height_px / dpi
        except Exception:
            display_h = config.get("style_params", {}).get(
                "display_math_height_inches",
                DEFAULT_DISPLAY_MATH_HEIGHT_INCHES,
            )
            run.add_picture(image_path, height=Inches(display_h))
            p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            return

        if (
            is_main_body
            and usable_width_inches is not None
            and img_w > usable_width_inches
        ):
            scale = usable_width_inches / img_w
            run.add_picture(
                image_path,
                width=Inches(usable_width_inches),
                height=Inches(img_h * scale),
            )
        else:
            run.add_picture(image_path, width=Inches(img_w), height=Inches(img_h))
        p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    except Exception as exc:
        logging.error("Error adding display math picture %s: %s", image_path, exc)
        p.add_run(f"[Error adding display math image: {latex_for_log[:30]}...]")
        p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER


def add_paragraph_from_html_node(
    node: Any,
    container: Any,
    doc: Any,
    config: dict[str, Any],
    usable_width_inches: float | None,
    equation_image_dir: pathlib.Path,
    list_level: int = 0,
    heading_offset: int = 0,
) -> None:
    """
    Converts a block HTML node to python-docx paragraphs, tables, or math.

    ``heading_offset`` shifts Markdown heading levels (e.g. ``+1`` or
    ``+2``) capped at ``Heading 6`` to preserve outline hierarchy beneath
    Part, Chapter, and Section headings.
    """
    text = (node.text or "").strip()
    is_handled = False
    node_class = node.get("class", "")

    if node.tag == "div" and "arithmatex" in node_class:
        latex_code = node.text_content().strip()
        if latex_code:
            image_path = render_latex_to_image(
                latex_code, equation_image_dir, is_display_style=True
            )
            if image_path:
                _add_display_math_image(
                    container,
                    config,
                    usable_width_inches,
                    image_path,
                    latex_code,
                )
            elif hasattr(container, "add_paragraph"):
                p = container.add_paragraph(
                    f"[Render Err: Display Math {latex_code[:30]}...]"
                )
                p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
        is_handled = True

    elif node.tag == "p":
        children = list(node)
        if (
            not text
            and len(children) == 1
            and children[0].tag == "span"
            and "arithmatex" in children[0].get("class", "")
            and not (children[0].tail or "").strip()
        ):
            latex_code = children[0].text_content().strip()
            if latex_code:
                image_path = render_latex_to_image(
                    latex_code, equation_image_dir, is_display_style=True
                )
                if image_path:
                    _add_display_math_image(
                        container,
                        config,
                        usable_width_inches,
                        image_path,
                        latex_code,
                    )
                elif hasattr(container, "add_paragraph"):
                    p = container.add_paragraph(
                        f"[Render Err: Display Math {latex_code[:30]}...]"
                    )
                    p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            is_handled = True

        if not is_handled:
            current_p = container.add_paragraph()
            process_mixed_content(
                node,
                current_p,
                container,
                doc,
                config,
                usable_width_inches,
                equation_image_dir,
            )
            if not current_p.text and not current_p.runs:
                delete_paragraph(current_p)
            is_handled = True

    elif node.tag == "table":
        html_rows = node.xpath(".//tr")
        if html_rows:
            first_cells = html_rows[0].xpath("./th|./td")
            num_cols = len(first_cells)
            if num_cols > 0:
                docx_table = container.add_table(rows=0, cols=num_cols)
                docx_table.style = "Table Grid"
                for html_row in html_rows:
                    docx_row = docx_table.add_row()
                    html_cells = html_row.xpath("./th|./td")
                    for idx, cell_node in enumerate(html_cells[:num_cols]):
                        add_html_content_to_cell(
                            cell_node,
                            docx_row.cells[idx],
                            doc,
                            config,
                            usable_width_inches,
                            equation_image_dir,
                        )
        is_handled = True

    elif node.tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        base_level = int(node.tag[1])
        effective_level = min(6, max(1, base_level + heading_offset))
        style_name = f"Heading {effective_level}"
        style = (
            doc.styles[style_name] if style_name in doc.styles else doc.styles["Normal"]
        )
        p = container.add_paragraph(style=style)
        process_mixed_content(
            node,
            p,
            container,
            doc,
            config,
            usable_width_inches,
            equation_image_dir,
        )
        is_handled = True

    elif node.tag in ("ul", "ol"):
        child_level = list_level + 1
        for child_node in node:
            if child_node.tag == "li":
                add_paragraph_from_html_node(
                    child_node,
                    container,
                    doc,
                    config,
                    usable_width_inches,
                    equation_image_dir,
                    list_level=list_level,
                    heading_offset=heading_offset,
                )
            elif child_node.tag in ("ul", "ol"):
                add_paragraph_from_html_node(
                    child_node,
                    container,
                    doc,
                    config,
                    usable_width_inches,
                    equation_image_dir,
                    list_level=child_level,
                    heading_offset=heading_offset,
                )
        is_handled = True

    elif node.tag == "li":
        idx_level = list_level + 1
        suffix = f" {idx_level}" if idx_level > 1 else ""
        style_name = f"List Bullet{suffix}"
        if style_name not in doc.styles:
            style_name = "List Bullet" if "List Bullet" in doc.styles else "Normal"
        style = doc.styles[style_name]

        direct_children = [ch for ch in node if isinstance(ch.tag, str)]
        if (
            direct_children
            and direct_children[0].tag == "p"
            and not (node.text or "").strip()
        ):
            p = container.add_paragraph(style=style)
            process_mixed_content(
                direct_children[0],
                p,
                container,
                doc,
                config,
                usable_width_inches,
                equation_image_dir,
            )
            children_to_process = direct_children[1:]
        else:
            p = container.add_paragraph(style=style)
            process_mixed_content(
                node,
                p,
                container,
                doc,
                config,
                usable_width_inches,
                equation_image_dir,
            )
            children_to_process = direct_children

        nested_list_found = False
        for child_node in children_to_process:
            if child_node.tag in ("ul", "ol"):
                nested_list_found = True
                add_paragraph_from_html_node(
                    child_node,
                    container,
                    doc,
                    config,
                    usable_width_inches,
                    equation_image_dir,
                    list_level=list_level + 1,
                    heading_offset=heading_offset,
                )

        if not p.text.strip() and not p.runs and not nested_list_found:
            delete_paragraph(p)
        is_handled = True

    elif node.tag == "blockquote":
        style = doc.styles["Quote"] if "Quote" in doc.styles else doc.styles["Normal"]
        for child_node in node:
            if child_node.tag == "p":
                p = container.add_paragraph(style=style)
                process_mixed_content(
                    child_node,
                    p,
                    container,
                    doc,
                    config,
                    usable_width_inches,
                    equation_image_dir,
                )
                if not p.text and not p.runs:
                    delete_paragraph(p)
            elif child_node.tag is not None:
                add_paragraph_from_html_node(
                    child_node,
                    container,
                    doc,
                    config,
                    usable_width_inches,
                    equation_image_dir,
                    heading_offset=heading_offset,
                )
            elif (child_node.text or "").strip():
                container.add_paragraph(child_node.text.strip(), style=style)
        is_handled = True

    elif node.tag == "div" and "highlight" in node_class.split():
        pre_node = node.find("pre")
        if pre_node is not None:
            code_node = pre_node.find("code")
            full_text = (
                "".join(pre_node.itertext())
                if code_node is None
                else "".join(code_node.itertext())
            )
            if full_text:
                code_style = (
                    doc.styles["CodeBlock"]
                    if "CodeBlock" in doc.styles
                    else doc.styles["Normal"]
                )
                p = container.add_paragraph(full_text.strip("\n"), style=code_style)
                for run in p.runs:
                    run.font.name = "Courier New"
                    run.font.size = Pt(10)
        is_handled = True

    elif node.tag == "pre":
        parent = node.getparent()
        if not (
            parent is not None
            and parent.tag == "div"
            and "highlight" in parent.get("class", "").split()
        ):
            code_node = node.find("code")
            full_text = (
                "".join(node.itertext())
                if code_node is None
                else "".join(code_node.itertext())
            )
            if full_text:
                code_style = (
                    doc.styles["CodeBlock"]
                    if "CodeBlock" in doc.styles
                    else doc.styles["Normal"]
                )
                p = container.add_paragraph(full_text.strip("\n"), style=code_style)
                for run in p.runs:
                    run.font.name = "Courier New"
                    run.font.size = Pt(10)
        is_handled = True

    elif node.tag == "hr":
        p = container.add_paragraph()
        p_pr = p._p.get_or_add_pPr()
        p_bdr = OxmlElement("w:pBdr")
        p_pr.insert_element_before(
            p_bdr,
            "w:shd",
            "w:tabs",
            "w:suppressAutoHyphens",
            "w:kinsoku",
            "w:wordWrap",
            "w:overflowPunct",
            "w:topLinePunct",
            "w:autoSpaceDE",
            "w:autoSpaceDN",
            "w:bidi",
            "w:adjustRightInd",
            "w:snapToGrid",
            "w:spacing",
            "w:ind",
            "w:contextualSpacing",
            "w:mirrorIndents",
            "w:suppressOverlap",
            "w:jc",
            "w:textDirection",
            "w:textAlignment",
            "w:textboxTightWrap",
            "w:outlineLvl",
            "w:divId",
            "w:cnfStyle",
            "w:rPr",
            "w:sectPr",
            "w:pPrChange",
        )
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), "auto")
        p_bdr.append(bottom)
        is_handled = True

    if not is_handled and node.tag is not None and node.tag not in _KNOWN_TAGS:
        plain_text = "".join(node.itertext()).strip()
        if plain_text:
            container.add_paragraph(plain_text)


def html_to_docx(
    html_tree_or_content: Any,
    container_obj: Any,
    doc: Any,
    config: dict[str, Any],
    usable_width_inches: float | None,
    equation_image_dir: pathlib.Path,
    *,
    heading_offset: int = 0,
) -> None:
    """Converts HTML elements into DOCX paragraphs inside ``container_obj``."""
    if isinstance(html_tree_or_content, str):
        html_tree_root = clean_html_tree(html_tree_or_content)
    else:
        html_tree_root = html_tree_or_content

    for element in html_tree_root:
        add_paragraph_from_html_node(
            element,
            container_obj,
            doc,
            config,
            usable_width_inches,
            equation_image_dir,
            heading_offset=heading_offset,
        )


def markdown_to_docx(
    markdown_text: str,
    container_obj: Any,
    doc: Any,
    config: dict[str, Any],
    usable_width_inches: float | None,
    equation_image_dir: pathlib.Path,
    context_label: str | None = None,
    *,
    heading_offset: int = 0,
) -> None:
    """Converts Markdown to DOCX elements via processor and HTML emitter."""
    if not markdown_text:
        return

    cleaned_markdown = markdown_text.strip()
    try:
        cleaned_markdown, _, html_tree_root = process_markdown_to_html(
            markdown_text, config=config, context_label=context_label
        )
        html_to_docx(
            html_tree_root,
            container_obj,
            doc,
            config,
            usable_width_inches,
            equation_image_dir,
            heading_offset=heading_offset,
        )
    except Exception as exc:
        logging.error("Error converting Markdown/HTML to DOCX: %s", exc, exc_info=True)
        container_obj.add_paragraph(f"[Error processing content: {exc}]")
        container_obj.add_paragraph(cleaned_markdown)
