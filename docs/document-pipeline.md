# Document Processing, LaTeX Math & DOCX Assembly

Once text has been generated as Markdown, LLM Book Generator transforms it into
print-ready Microsoft Word (`.docx`) files via a two-stage pipeline:
`src/processor/html_processor.py` converts Markdown to a cleaned `lxml` HTML
tree, and `src/emitter/docx_emitter.py` walks that tree to build styled
`python-docx` elements—invoking `src/utils.py` to render LaTeX equations into
high-resolution ONGs whenever math spans or blocks are encountered.

## 1. Markdown-to-DOCX Rendering Pipeline

```mermaid
flowchart LR
    md["Raw LLM Markdown\n(prose, tables, lists,\ncode, $...$, $$...$$)"] --> clean_md["clean_markdown_text()\nstrip & collapse 3+ newlines"]
    clean_md --> py_md["python-markdown + extensions\n(extra, sane_lists, fenced_code,\npymdownx.arithmatex [generic],\nsuperfences, details, mark)"]

    py_md -. "if save_intermediate_html" .-> dbg_html[("debug_html/\nmd_to_html_{ctx}_{ts}_{sha1}.html")]
    py_md --> lxml_clean["clean_html_tree()\nwrap in div, UTF-8/latin-1 parse,\nprune empty & br-only p tags\nwhile preserving .tail text"]

    lxml_clean --> walk["html_to_docx() ->\nadd_paragraph_from_html_node()\n& process_node_content()"]

    walk --> blocks["Block Elements\np, h1-h6, ul/ol/li,\ntable, blockquote,\ndiv.highlight/pre, hr"]
    walk --> math_chk{"Arithmatex node?\n(div.arithmatex or\nspan.arithmatex)"}

    math_chk -- "Yes" --> tex["render_latex_to_image()\nstrip delimiters -> Matplotlib\nAgg + TeX (amsmath, amssymb)\n-> 300 DPI transparent PNG"]
    tex --> eq_dir[("equation_images/\neq_{uuid}.png")]
    eq_dir --> embed{"Inline or\nDisplay math?"}

    embed -- "Inline span" --> in_pic["Embed in paragraph run\nheight = font_size * multiplier\n+ OXML w:position offset"]
    embed -- "Display div / sole span" --> disp_pic["Centred paragraph\nPIL size check -> clamp to\nusable_width_inches"]

    blocks --> docx_obj["python-docx Document"]
    in_pic --> docx_obj
    disp_pic --> docx_obj
```

### HTML-to-DOCX Element Mapping

`add_paragraph_from_html_node()` and `process_node_content()` map `lxml` nodes
to Word paragraphs and runs recursively, propagating inline bold/italic state:

| HTML Construct                      | Word / OXML Representation                                                                                                                             |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `<p>`                               | Paragraph via `process_mixed_content()`; deleted if empty after processing. A `<p>` containing *only* a `span.arithmatex` is promoted to display math. |
| `<h1>`..`<h6>`                      | Paragraph with `Heading 1`..`Heading 6` style (fallback `Normal`).                                                                                     |
| `<strong>`, `<b>`, `<em>`, `<i>`    | Nested inline runs inheriting cumulative `run.bold` / `run.italic`.                                                                                    |
| `<br>`                              | Line break via `run.add_break()`.                                                                                                                      |
| `<ul>`, `<ol>`, `<li>`              | Tracks `list_level` and applies `List Bullet`, `List Bullet 2`, `List Bullet 3`, `List Bullet 4` (nested lists increment `list_level`).                |
| `<table>`, `<tr>`, `<th>`, `<td>`   | Word table using `"Table Grid"` style; each cell populated via `add_html_content_to_cell()`.                                                           |
| `<blockquote>`                      | Paragraph(s) using `"Quote"` style (fallback `Normal`).                                                                                                |
| `<div class="highlight">` / `<pre>` | Paragraph using `"CodeBlock"` style with `Courier New` 10 pt fallback on runs.                                                                         |
| `<hr>`                              | Paragraph with OXML `<w:pBdr><w:bottom w:val="single" w:sz="6"/></w:pBdr>`.                                                                            |
| `<span class="arithmatex">`         | Inline PNG picture scaled to font size with OXML `<w:position>` baseline shift.                                                                        |
| `<div class="arithmatex">`          | Centred display PNG picture scaled to fit `usable_width_inches`.                                                                                       |
| Unhandled block tags                | Logs an error and inserts plain text via `node.itertext()`.                                                                                            |

If Markdown extension loading or HTML conversion raises an exception,
`markdown_to_docx()` catches it and inserts an explicit raw-Markdown fallback
block into the document rather than aborting the entire book assembly.

## 2. LaTeX Math Rendering & Scaling

Equations are rendered on demand by `src.utils.render_latex_to_image()`:

1. **Delimiter stripping**: Repeatedly strips outer `\(...\)`, `\[...\]`,
   `$$...$$`, and `$...$` pairs, then wraps the cleaned expression in `$...$`
   for Matplotlib's TeX renderer (`text.usetex = True` with `amsmath` and
   `amssymb`, configured in `main.py`).
2. **Tight bounding-box PNG export**: Renders at 12 pt (inline) or 14 pt
   (display), measures the renderer bounding box, adds padding for display
   equations (`0.1` in figure padding, `0.05` in save padding) or zero padding
   for inline equations, and writes a transparent 300 DPI PNG to
   `equation_images/eq_<uuid>.png`.
3. **Inline sizing & vertical alignment**:
   - Calculates height as `Pt(font_size_pt * inline_math_height_multiplier)`
     (default multiplier `1.05`, detecting font size from paragraph style or
     preceding runs, defaulting to 12 pt).
   - Appends an OXML `<w:position w:val="..."/>` element to the image run using
     `style_params.inline_math_vertical_offset_half_points` (default `-4`
     half-points) so inline equations sit cleanly on the text baseline.
4. **Display sizing & width clamping**:
   - Opens the rendered PNG with Pillow (`PIL.Image`) to compute physical size
     at 300 DPI.
   - If the equation is wider than `usable_width_inches`
     (`page_width - outside_margin - inside_margin - gutter`), scales both width
     and height proportionally to fit inside the margins; otherwise inserts at
     native size (falling back to `display_math_height_inches` if PIL cannot
     read dimensions).

## 3. Main Book DOCX Section & Page Numbering Layout

`assemble_docx()` constructs a print-oriented five-section Word document with
mirrored margins (`w:mirrorMargins="true"`) and odd-page section breaks
(`WD_SECTION.ODD_PAGE`) so each major part begins on a right-hand (recto) page.

```mermaid
flowchart LR
    s0["Section 0: Title Page\n• Title, optional Subtitle, Author\n• Page numbers: None"]
    b1(["ODD_PAGE break"])
    s1["Section 1: Copyright Page\n• Left-aligned legal notices\n• Font size: base - 2 pt\n• Page numbers: None"]
    b2(["ODD_PAGE break"])
    s2["Section 2: Front Matter\n• Dedication, Foreword,\n  Preface, Acknowledgements\n• Page break between items\n• Numbering: lowerRoman (iii)"]
    b3(["ODD_PAGE break"])
    s3["Section 3: Body Matter\n• Chapters (Heading 1)\n• Sections (Heading 2, if titled)\n• Page break between chapters\n• Numbering: decimal (start 1)"]
    b4(["ODD_PAGE break"])
    s4["Section 4: Back Matter\n• Appendix (Heading 2 subsections),\n  Glossary, Bibliography,\n  optional About the Author\n• Numbering: decimal (continues)"]

    s0 --> b1
    b1 --> s1
    s1 --> b2
    b2 --> s2
    s2 --> b3
    b3 --> s3
    s3 --> b4
    b4 --> s4
```

### Page Geometry, Styles & Numbering

- **Page presets**: `"6x9"` (6 × 9 inches) or `"A4"` (210 × 297 mm), with
  mirrored margins (`left` = outside, `right` = inside, plus `top`, `bottom`,
  and `gutter` in millimetres) copied identically across all five sections.
- **Template vs. programmatic styles**: If `style_params.style_docx` points to
  an existing `.docx` file, `assemble_docx()` loads it as the base document and
  skips programmatic style creation. Otherwise it configures `Normal`,
  `Heading 1`..`Heading 6`, `Title`, `Subtitle`, `List Bullet`..`List Bullet 4`,
  and `CodeBlock` (`Courier New`, 10 pt).
- **Footer `PAGE` fields**: `set_page_numbering()` unlinks the footer when a new
  `start_number` is set, inserts a centred Word `PAGE` field (`w:fldChar` begin
  / `w:instrText` / separate / end), and configures
  `<w:pgNumType w:fmt="..." w:start="..."/>` on the section's `sectPr`.
- **Conditional sections**: Failed front/back matter placeholders (matching
  `[<Name> content generation failed.]`) are automatically omitted.
  `About the Author` is excluded from the main book when
  `generation_params.include_about_author_in_main_book` is `false` (it still
  appears in the marketing document). Note that while `bm_order` includes
  `glossary` and `bibliography` slots for extensibility,
  `generate_back_matter()` currently populates `appendix` and
  `about_the_author`.

## 4. Auxiliary Output Artefacts

Alongside the main manuscript (`<Book_Title>.docx`), every run produces two
companion artefacts in `output_dir`:

1. **`<Book_Title>_Marketing.docx`** (`assemble_marketing_docx()`):
   - **Book Details**: Title, subtitle, optional random topic seed, LLM model
     metadata, main topic, writing tone, setting, optional character list, and
     author details.
   - **Book Blurb**: Marketing copy generated by `generate_book_blurb()`.
   - **Overall Story** *(fiction only)*: The master plot from
     `generate_overall_story()`.
   - **Chapter Breakdown** *(fiction only)*: Each chapter's title and final
     post-write summary.
   - **Book Summary**: Consolidated chapter summaries (`summary_context`).
   - **About the Author**: Author biography from `back_matter_content`.
2. **`<Book_Title>_Summary.md`** (`save_summary_to_markdown()`):
   - Standalone Markdown file containing `# <Book Title>` followed by the
     overall abstract from `generate_overall_summary()`.
