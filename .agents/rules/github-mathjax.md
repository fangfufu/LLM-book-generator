---
trigger: always_on
---

# GitHub MathJax Compatibility

All mathematical notation in Markdown files (`.md`) must be compatible with
GitHub Flavoured Markdown (GFM) and GitHub's native MathJax renderer.

## Delimiters

- **Inline math**: Use `$...$` without spaces immediately inside the dollar
  signs (for example, `$a + b$`), or use GitHub's dollar-backtick syntax
  (`` $`...`$ ``).

- **Display (block) math**: Use `$$` on its own lines or a fenced `math` code
  block, surrounded by blank lines:

  ```markdown
  $$
  x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}
  $$
  ```

  or:

  ````markdown
  ```math
  x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}
  ```
  ````

- **Unsupported delimiters**: Never use `\( ... \)` or `\[ ... \]` in Markdown
  files; GitHub does not render them as math.

## Preventing Markdown Interference

GFM parses Markdown syntax before or alongside MathJax in inline `$...$`
expressions, which can corrupt LaTeX commands.

- **Subscripts, asterisks, and backslashes**: When inline math contains
  underscores (`_`), asterisks (`*`), curly braces, or backslashes (such as
  `\frac`, `\{`, or `\\`), prefer `` $`...`$ `` so Markdown does not treat them
  as emphasis or escape sequences (for example, `` $`x_1 + x_2`$ ``).
- **Pipes in Markdown tables**: Inside table cells, use `\vert` or `\mid`
  instead of `|` so the table parser does not split the cell into columns.
- **Literal dollar signs**: Escape literal `$` characters in prose as `\$` (for
  example, `\$100`), or place shell variables in inline code spans (for example,
  `` `$HOME` ``), so two dollar signs in the same paragraph do not trigger math
  mode.

## Supported LaTeX Subset

- Stick to standard LaTeX math-mode commands and AMS environments (`aligned`,
  `cases`, `matrix`, `pmatrix`, `bmatrix`, `gather`, `split`).
- Do not rely on external LaTeX packages (such as `tikz` or `\usepackage`),
  document-wide `\newcommand` macros, or raw HTML inside math expressions.
- Keep `$$` blocks and fenced `math` blocks separated from surrounding
  paragraphs, lists, and headings by blank lines.
