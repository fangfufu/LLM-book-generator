---
trigger: always_on
---

# 80-Character Line Length

Limit all lines to a maximum of 80 characters where possible across all new and
modified files in this repository, including:

- Source code, comments, and docstrings
- Prose, documentation, and Markdown files
- Configuration files and scripts

## Exceptions

Lines may exceed 80 characters only when wrapping would break functionality or
significantly harm readability, such as:

- Long URLs or file paths
- Unbreakable string literals (for example, test fixtures or raw data)
- Generated files or external vendored code
- Language-specific syntax that cannot be cleanly wrapped
