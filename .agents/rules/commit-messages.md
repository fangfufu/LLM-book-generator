---
trigger: always_on
---

# Commit Message Standard

All Git commit messages in this repository must follow both the **Conventional
Commits** specification and the **50/72** formatting standard.

## Format

```text
<type>[optional scope][!]: <description>

[optional body]

[optional footer(s)]
```

## Conventional Commits

- **Header**: Must start with a recognised type, followed by an optional scope
  in parentheses, an optional `!` for breaking changes, a colon, a space, and a
  concise description.
- **Types**: Use one of the standard types:
  - `feat`: A new feature
  - `fix`: A bug fix
  - `docs`: Documentation changes only
  - `style`: Formatting or whitespace changes with no logic change
  - `refactor`: Code restructuring without changing external behaviour
  - `perf`: Performance improvements
  - `test`: Adding or updating tests
  - `build`: Build system or dependency changes
  - `ci`: Continuous integration configuration or scripts
  - `chore`: Maintenance tasks that do not modify source or test files
  - `revert`: Reverting a previous commit
- **Description**: Use the imperative mood in lowercase (for example,
  `add frame decoder`, not `added frame decoder`), with no trailing full stop.
- **Breaking Changes**: Indicate breaking changes by appending `!` before the
  colon (for example, `feat!: drop legacy header format`) and/or adding a
  `BREAKING CHANGE:` footer explaining the change.

## 50/72 Standard

- **Subject line (50 characters)**: Keep the entire header line
  (`<type>[scope][!]: <description>`) to a maximum of 50 characters.
- **Blank line**: Separate the header from the body, and the body from any
  footers, with a single blank line.
- **Body and footers (72 characters)**: Wrap all lines in the commit body and
  footers at a maximum of 72 characters.
- **Content**: Explain *what* changed and *why* rather than *how* the code was
  modified.

## Exceptions

Lines in the commit body or footers may exceed 72 characters only when wrapping
would break them, such as long URLs or structured git trailers (for example,
`Co-authored-by:`).
