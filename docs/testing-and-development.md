# Testing & Development

## Test Suites Overview

| Suite                                                                               | Scope                                                                                                                   | Key Techniques                               |
| ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| [tests/test_config.py](../tests/test_config.py)                                     | YAML loading, tri-state toggles, bounds, `effective_max_chapters`, deprecation warnings                                 | Pure offline unit tests                      |
| [tests/test_book_tools.py](../tests/test_book_tools.py)                             | Flat primitive schemas, Architect/Editorial/Critic/Publishing tools, LaTeX error gate                                   | `FakeMemoryBackend`                          |
| [tests/test_llm_api.py](../tests/test_llm_api.py)                                   | Providers, loopback proxy bypass, `/v1/models` probing, 3-tier compaction, nudges, loop guard, telemetry                | `ScriptedModel` (`FunctionModel`), mock HTTP |
| [tests/test_book_memory.py](../tests/test_book_memory.py)                           | Domain-neutral taxonomy, checkpoints, reconstruction, Temporal Firewall, Create Gate, archive-safe merge, consolidation | `FakeMemoryBackend`, `ScriptedModel`         |
| [tests/test_processor_and_emitter.py](../tests/test_processor_and_emitter.py)       | HTML/LaTeX cleanup, adaptive Part offsets, TOC XML, harmonised titles, `_Marketing.docx`, `.md`                         | `python-docx` inspection                     |
| [tests/test_unified_pipeline.py](../tests/test_unified_pipeline.py)                 | Novel, fictional textbook, mixed layout, crash resume, prequel firewall, guardrails, telemetry, `--assemble-only`       | `ScriptedModel`, `FakeMemoryBackend`         |
| [tests/test_basic_memory_integration.py](../tests/test_basic_memory_integration.py) | Real `basic-memory` MCP subprocess, taxonomy, Temporal Firewall, merge (`@pytest.mark.integration`)                     | Live `BasicMemoryMcpSession`                 |
| [tests/test_llm_live_integration.py](../tests/test_llm_live_integration.py)         | Live model streaming, `bm_*` continuity edits, action tool smoke tests (`@pytest.mark.integration`)                     | Local LLM endpoint + MCP                     |

## Running Tests

- **Offline suite** (fast, deterministic, default `-m "not integration"`):

  ```bash
  uv run pytest
  ```

- **Basic Memory MCP integration suite**:

  ```bash
  uv run pytest -m integration tests/test_basic_memory_integration.py
  ```

- **Full live integration suite** (requires local LLM endpoint &
  `basic-memory`):

  ```bash
  uv run pytest -m integration
  ```

## Pre-Commit Quality Gates

All static, formatting, spelling, typing, and test checks are configured in
[prek.toml](../prek.toml) and [pyproject.toml](../pyproject.toml):

```bash
uv run prek run --all-files
```

Hooks enforced: `ruff-check`, `ruff-format`, `typos`, `vulture`,
`mypy --strict`, `pyright`, `yamlfmt`, `yamllint` (80-char max line length),
`mdformat --wrap 80 --number`, and `pytest`.

## Repository Conventions

- **British English**: Use British English spellings across prose, comments,
  docstrings, logs, errors, and newly introduced symbols (matching exact
  external library names where external APIs require them).
- **80-Character Line Length**: Wrap Markdown, YAML, and source lines at 80
  characters where possible (`ruff` enforces 88 for Python code formatting).
- **GitHub MathJax**: Use `$...$` / `` $`...`$ `` and `$$...$$` in Markdown
  files; avoid `\(...\)` or `\[...\]`.
- **Commit Messages**: Follow Conventional Commits with 50/72 subject/body
  wrapping.
