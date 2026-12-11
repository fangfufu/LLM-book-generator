"""DOCX and assembled Markdown emitter package."""

from src.emitter.docx_emitter import (
    assemble_docx,
    assemble_markdown,
    assemble_marketing_docx,
)
from src.emitter.html_to_docx import (
    add_html_content_to_cell,
    add_paragraph_from_html_node,
    apply_formatting,
    html_to_docx,
    markdown_to_docx,
    process_mixed_content,
    process_node_content,
)
from src.emitter.styles import (
    add_odd_page_section,
    add_table_of_contents,
    configure_document_styles,
    configure_section_layout,
    delete_paragraph,
    enable_update_fields_on_open,
    set_page_numbering,
)

__all__ = [
    "add_html_content_to_cell",
    "add_odd_page_section",
    "add_paragraph_from_html_node",
    "add_table_of_contents",
    "apply_formatting",
    "assemble_docx",
    "assemble_markdown",
    "assemble_marketing_docx",
    "configure_document_styles",
    "configure_section_layout",
    "delete_paragraph",
    "enable_update_fields_on_open",
    "html_to_docx",
    "markdown_to_docx",
    "process_mixed_content",
    "process_node_content",
    "set_page_numbering",
]
