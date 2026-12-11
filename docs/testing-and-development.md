# Testing & Development Guide

This guide explains how to set up a development environment, run the offline and
live test suites, and satisfy the repository's automated quality checks.

## 1. Local Development Setup

LLM Book Generator targets **Python 3.12+** and uses Hatchling
(`pyproject.toml`) for packaging.

```bash
# Install runtime and development dependencies (pytest, pyright, prek)
pip install -e ".[dev]"

# Or with uv
uv sync --extra dev
```

For full end-to-end runs involving mathematical equations, ensure a TeX
distribution (TeX Live, MacTeX, or MiKTeX) providing `amsmath` and `amssymb` is
available on `PATH`. Offline unit tests use `FakeMemoryBackend` and
`tau_ai.FakeProvider`, requiring neither `basic-memory` nor a running LLM
server. Live integration tests (`pytest -m integration`) require
`basic-memory >= 1.0` (on `PATH` or via `uvx basic-memory`) and a local
OpenAI-compatible server for `tests/test_tau_live_integration.py`.

## 2. Testing & Quality Gate Pipeline

```mermaid
flowchart LR
    edit["Code / Docs Edit"] --> hooks

    subgraph hooks["prek Pre-Commit Hooks (prek.toml)"]
        fmt["Formatting & Hygiene\nruff-format, mdformat (--wrap 80),\nyamlfmt, trailing-whitespace,\npretty-format-json"]
        lint["Linting & Spelling\nruff-check, yamllint,\ntypos, vulture"]
        types["Static Type Checks\nmypy (--strict), pyright (basic)"]
        unit["Offline Unit Tests\npytest (-m 'not integration')"]
    end

    unit --> fake["Deterministic Doubles\ntau_ai.FakeProvider +\nFakeMemoryBackend"]

    edit -. "Opt-in manual run" .-> live["Live Integration Suite\npytest -m integration"]
    live --> local_srv(("Local llama-server\nLLM_BOOK_TEST_BASE_URL\nLLM_BOOK_TEST_MODEL"))
```

## 3. Test Suite Overview

`pyproject.toml` configures `pytest` with `addopts = "-m 'not integration'"`, so
running `pytest` executes only fast, deterministic, offline tests by default.

| File                                     | Test Classes                                                                                                | What Is Verified                                                                                                                                                                                                                                                                         |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/test_llm_api.py`                  | `TestCleanResponseText`, `TestPromptCache`, `TestProviderHelpers`, `TestRunTauAgentAsync`, `TestCallLlmApi` | Leaked token/thinking cleanup, SHA-256 cache hit/miss, Tau catalogue & local provider resolution, URL normalisation, credentials store, streaming deltas, token usage, retries, and `terminate_on_api_failure`.                                                                          |
| `tests/test_book_memory.py`              | `TestBookMemory`                                                                                            | Per-book and shared-universe vault resolution, `VaultLock`, taxonomy bootstrap, 3-state fiction orchestration, checkpoints, 3-layer entity resolution (aliases, Create Gate, `merge_memory_notes`), MCP-to-Tau schema normalisation, `FakeProvider` agentic loops, and static fallbacks. |
| `tests/test_processor_and_emitter.py`    | `TestProcessor`, `TestEmitter`                                                                              | Markdown newline cleanup, HTML conversion, empty & `<br>`-only `<p>` pruning, `debug_html` output, and HTML/Markdown to `python-docx` conversion.                                                                                                                                        |
| `tests/test_basic_memory_integration.py` | `TestBasicMemoryMcpIntegration` *(marked `integration`)*                                                    | Live `basic-memory mcp` subprocess isolation (`~/.basic-memory/` untouched), two-book shared-universe persistence, `bm_*` round-trips, Create Gate candidate lookup, and `merge_memory_notes`.                                                                                           |
| `tests/test_tau_live_integration.py`     | `TestTauLiveIntegration` *(marked `integration`)*                                                           | Live reachability check, `qwen-chat-template` thinking + text delta streaming with native `Usage`, and multi-turn `AgentHarness` tool execution against a local server + Basic Memory MCP.                                                                                               |

### Deterministic Testing with `FakeProvider`

To test streaming events, thinking blocks, tool-call loops, and error handling
without network access, unit tests inject `tau_ai.FakeProvider` via:

- `_run_tau_agent_async(..., provider_override=fake_provider)` for direct async
  harness tests, or
- `unittest.mock.patch("src.llm.api.build_model_provider", ...)` for end-to-end
  calls through `call_llm_api()`, `generate_fiction_chapter()`, and
  `BookMemoryStore.update_book_memory_after_chapter()`.

Tests build canned event streams using `AssistantStartEvent`,
`ThinkingDeltaEvent`, `TextDeltaEvent`, `ToolCallStartEvent`,
`ToolCallEndEvent`, `AssistantDoneEvent`, and `AssistantErrorEvent`.

### Running Tests

```bash
# Default offline unit test suite
pytest

# Single test module
pytest tests/test_book_memory.py

# Opt-in live integration tests (Basic Memory MCP + local llama-server)
pytest -m integration

# Override the live server URL or model
LLM_BOOK_TEST_BASE_URL=http://localhost:11434/v1 \
LLM_BOOK_TEST_MODEL=qwen4:Q8 \
pytest -m integration
```

## 4. Automated Checks (`prek`)

Git hooks and CI checks are managed via `prek` (`prek.toml`):

```bash
# Run all configured hooks across the repository
prek run --all-files
```

Configured tools include:

1. **Python formatting & linting**: `ruff-format` and `ruff-check` (rules `E4`,
   `E7`, `E9`, `F`; target Python 3.12; 88-character Ruff limit).
2. **Type checking**: `mypy --strict` (with module overrides in
   `pyproject.toml`) and `pyright` (`basic` mode over `src/`, `gui.py`, and
   `main.py`).
3. **Dead code & spelling**: `vulture` (`min_confidence = 80` on `src/`) and
   `typos`.
4. **Markdown & YAML hygiene**: `mdformat --wrap 80 --number` (with GFM, alerts,
   footnote, Ruff, config, and frontmatter plugins), `yamlfmt`, `yamllint`
   (80-character line limit; ignores `config.yaml`), plus standard
   JSON/YAML/whitespace checks.
5. **Unit tests**: Local `pytest` hook (skipped in `pre-commit.ci` alongside
   `pyright`).

## 5. Contributor Conventions

When adding code or documentation to this repository, follow these project
conventions (defined under `.agents/rules/`):

- **British English**: Use British English spellings (`behaviour`, `initialise`,
  `normalise`, `serialise`, `catalogue`, `centre`, `colour`) in prose, comments,
  docstrings, logs, and new symbol names, while matching external API spellings
  verbatim.
- **Line length**: Wrap prose, comments, and code to 80 characters where
  practical (exempting long URLs, paths, Mermaid syntax, and unbreakable
  literals).
- **GitHub MathJax**: In Markdown files, use `$...$` / `` $`...`$ `` for inline
  math and `$$` or fenced `math` blocks for display math—never `\(...\)` or
  `\[...\]`.
- **Commit messages**: Follow **Conventional Commits** (`feat:`, `fix:`,
  `docs:`, `refactor:`, `test:`, etc.) and the **50/72** format (subject line at
  most 50 characters, imperative lowercase without a trailing full stop, blank
  line, body wrapped at 72 characters).
