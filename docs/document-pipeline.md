# Document Processing & Emission Pipeline

The output pipeline transforms generated Markdown and vault metadata into
publishable `.docx`, `_Marketing.docx`, `.md`, and `_Summary.md` artefacts via
[src/processor/](../src/processor/__init__.py) and the modular
[src/emitter/](../src/emitter/__init__.py) package.

## Processing & Rendering Flow

```mermaid
flowchart LR
    MD["Chapter / Section / Matter Markdown"] --> Clean["clean_markdown_text()"]
    Clean --> RawHTML["Python-Markdown + arithmatex + tables"]
    RawHTML --> Tree["clean_html_tree() -> XHTML"]
    Tree --> Walker["html_to_docx.py -> python-docx nodes"]
    Tree -. "arithmatex span/div" .-> LaTeX["src/utils.py -> 300 DPI PNG"]
    LaTeX --> Walker
    Struct["BookStructure (Parts & Titles)"] --> Emitter["docx_emitter.py + styles.py"]
    Walker --> Emitter
    Emitter --> Out["DOCX, Marketing DOCX, Markdown"]
```

## 1. Markdown Preprocessing ([src/processor/html_processor.py](../src/processor/html_processor.py))

- `clean_markdown_text()` strips stray fences, repairs adjacent inline list
  markers onto separate blank-line-separated paragraphs, and normalises
  emphasis/spacing glitches so CommonMark/Python-Markdown parses cleanly.
- `convert_markdown_to_raw_html()` converts Markdown with `extra`, `mdx_math`
  (`pymdownx.arithmatex` with generic `$...$`/`$$...$$` output), and
  `sane_lists`.
- `clean_html_tree()` sanitises output through `lxml.html` into well-formed
  XHTML suitable for deterministic DOM traversal.

## 2. Modular DOCX & Markdown Emitter (`src/emitter/`)

- **[src/emitter/styles.py](../src/emitter/styles.py)**: Configures trim presets
  (`6x9`, `5.5x8.5`, `8.5x11`, `a4`), KDP gutter/outer/top/bottom margins,
  mirrored headers/footers, typography (`font_name`, `font_size`), bottom page
  numbering, and heading/quote/callout styles.
- **[src/emitter/html_to_docx.py](../src/emitter/html_to_docx.py)**: Walks the
  cleaned XHTML tree into `python-docx` paragraphs, bold/italic/code runs,
  bulleted/numbered lists, styled Markdown tables, fenced code blocks, and
  inline/display LaTeX equation ONGs rendered by [src/utils.py](../src/utils.py)
  with baseline vertical offsets.
- **[src/emitter/docx_emitter.py](../src/emitter/docx_emitter.py)**:
  - **`assemble_docx()`**: Emits Front Matter (Title Page with optional
    subtitle, Copyright Page matching `fiction`/`non_fiction`/`hybrid`, optional
    native Word Table of Contents with OpenXML `w:updateFields w:val="true"`,
    and enabled Front Matter sections), optional **Part Divider Pages** (from
    `BookStructure.parts` with optional subtitle and epigraph), harmonised
    chapter headings (`Chapter N: Title`), adaptive section heading offsets
    (`Heading 2` for sections inside an ungrouped chapter, shifted when grouped
    under a `Part` heading with TOC level range automatically synced), and
    enabled Back Matter (Appendix subsections, Glossary, Bibliography, optional
    About the Author).
  - **`assemble_marketing_docx()`**: Generates `<stem>_Marketing.docx`
    containing the marketing blurb, full synopsis, optional `About the Author`
    biography (preserved via `about_the_author_marketing` even when excluded
    from the main manuscript), and a Publishing Dossier covering book form,
    blueprint summary, Parts breakdown, vault overview, and stage telemetry.
  - **`assemble_markdown()`**: Writes a clean standalone `.md` edition matching
    the resolved Parts, harmonised chapter titles, and enabled front/back
    matter.
